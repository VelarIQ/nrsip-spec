"""NRS Metacognition — Bridge to existing NRS modules.

Wires the metacognition subsystem into the existing runtime:

- Replaces the in-memory ``_session_history`` in nrs-worker/main.py
  with the persistent MetacognitionMemory.
- Wraps the existing ``GenerativeEngine.chat()`` as the ``generate_fn``
  callback consumed by MetacognitionOrchestrator.
- Feeds outcome signals from the existing mode-policy / validation
  pipeline into the learning engine.
- Connects the governance audit spine to mode_policy decision traces.

Migration sequence
------------------
1. Instantiate MetacognitionBridge at worker startup (lifespan).
2. Replace ``_conversational_wrap()`` calls with
   ``bridge.metacognitive_wrap()``.
3. After each response, call ``bridge.post_response_learn()`` to
   extract lessons and adapt strategy.

The bridge is intentionally a thin adapter so that the existing
worker code changes are minimal — mostly swapping function calls.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from nrsip.metacognition_types import (
    ConversationEpisode,
    CritiqueVerdict,
    EpisodeOutcome,
    GoalState,
    LessonRecord,
    ProcessingMode,
    ReasoningPlan,
    SelfAssessment,
    StrategyPolicySnapshot,
    UserModel,
    _now_ms,
)
from nrsip.metacognition_memory import (
    InMemoryMetaStore,
    MetacognitionMemory,
    MetaStore,
    RedisMetaStore,
)
from nrsip.metacognition_engine import (
    MetacognitionOrchestrator,
    MetacognitiveResult,
)
from nrsip.metacognition_learning import (
    OutcomeLearningEngine,
    OutcomeSignal,
    SatisfactionDetector,
    StrategyAdapter,
)
from nrsip.metacognition_governance import (
    MetacognitionGovernance,
)

logger = logging.getLogger("nrs.metacognition.bridge")


# ── Active episode tracking ──────────────────────────────────────────────────

_active_episodes: Dict[str, str] = {}


# ── Bridge ───────────────────────────────────────────────────────────────────

class MetacognitionBridge:
    """Adapter between the metacognition subsystem and the existing NRS worker.

    Usage in nrs-worker lifespan::

        from nrsip.metacognition_bridge import MetacognitionBridge
        _meta_bridge: Optional[MetacognitionBridge] = None

        @asynccontextmanager
        async def lifespan(app):
            global _meta_bridge
            _meta_bridge = MetacognitionBridge.create(redis_pool=redis_pool)
            yield

    Usage in request handler::

        answer = await _meta_bridge.metacognitive_wrap(
            raw_answer=nrs_result.answer,
            query=query,
            session_id=req.session_id,
            user_id=req.source,
            domain=domain,
            generate_fn=lambda q, plan, sa: _nrs_pipeline.generative_engine.chat(
                message=q, conversation_history=..., ...),
        )
    """

    def __init__(
        self,
        memory: MetacognitionMemory,
        governance: MetacognitionGovernance,
        orchestrator: MetacognitionOrchestrator,
        learning: OutcomeLearningEngine,
        adapter: StrategyAdapter,
        satisfaction: SatisfactionDetector,
    ) -> None:
        self.memory = memory
        self.governance = governance
        self.orchestrator = orchestrator
        self.learning = learning
        self.adapter = adapter
        self.satisfaction = satisfaction
        self._last_result: Optional[MetacognitiveResult] = None

    @classmethod
    def create(cls, redis_pool=None) -> MetacognitionBridge:
        """Factory: build a fully-wired bridge from a Redis pool or in-memory."""
        if redis_pool is not None:
            store: MetaStore = RedisMetaStore(redis_pool)
        else:
            store = InMemoryMetaStore()

        memory = MetacognitionMemory(store)
        governance = MetacognitionGovernance()
        orchestrator = MetacognitionOrchestrator(memory=memory)
        learning = OutcomeLearningEngine(memory=memory)
        adapter = StrategyAdapter(memory=memory)
        satisfaction = SatisfactionDetector()

        return cls(
            memory=memory,
            governance=governance,
            orchestrator=orchestrator,
            learning=learning,
            adapter=adapter,
            satisfaction=satisfaction,
        )

    # -- Primary entry point -----------------------------------------------

    async def metacognitive_wrap(
        self,
        raw_answer: str,
        query: str,
        session_id: str,
        user_id: str,
        domain: str = "",
        generate_fn: Optional[Callable] = None,
    ) -> str:
        """Drop-in replacement for _conversational_wrap().

        Runs the full metacognitive loop: plan -> generate -> critique ->
        revise -> finalize, with memory, learning, and governance.
        """
        if generate_fn is not None:
            self.orchestrator.generate_fn = generate_fn

        episode_id = _active_episodes.get(session_id)

        result = await self.orchestrator.process(
            query=query,
            session_id=session_id,
            user_id=user_id,
            domain=domain,
            episode_id=episode_id,
        )

        _active_episodes[session_id] = result.episode.episode_id
        self._last_result = result

        self.governance.audit.record_plan(
            result.plan, user_id, result.episode.episode_id)
        for assessment in result.assessments:
            self.governance.audit.record_critique(
                assessment, user_id, session_id, result.episode.episode_id)

        if result.is_clarification:
            return result.clarification_question

        return result.final_answer

    # -- Post-response learning --------------------------------------------

    async def post_response_learn(
        self,
        session_id: str,
        user_id: str,
        next_user_message: Optional[str] = None,
    ) -> List[LessonRecord]:
        """Run after the response is delivered to extract lessons.

        If ``next_user_message`` is provided, it is used to detect
        satisfaction/correction signals.  Otherwise only implicit
        lessons (revision count, clarification patterns) are extracted.
        """
        result = self._last_result
        if result is None:
            return []

        signals: List[OutcomeSignal] = []

        if next_user_message:
            sig = self.satisfaction.detect(next_user_message)
            signals.append(sig)

        if result.processing_time_ms > self.orchestrator.MAX_LATENCY_MS:
            signals.append(OutcomeSignal(
                signal_type="timeout",
                description=f"Processing took {result.processing_time_ms:.0f}ms",
                confidence=0.8,
            ))

        lessons = await self.learning.process_outcome(
            episode=result.episode,
            user=result.user_model,
            plan=result.plan,
            assessments=result.assessments,
            signals=signals,
        )

        for lesson in lessons:
            self.governance.audit.record_lesson(lesson)

        strategy = await self.adapter.adapt(user_id, lessons)

        for delta in strategy.deltas[-len(lessons):]:
            self.governance.apply_delta_if_safe(delta, user_id, strategy)

        return lessons

    # -- Convenience -------------------------------------------------------

    async def rollback_user_strategy(self, user_id: str,
                                     target_version: int,
                                     reason: str) -> StrategyPolicySnapshot:
        strategy = await self.memory.get_or_create_strategy(user_id)
        return self.governance.rollback_strategy(
            strategy, target_version, reason)

    async def get_audit_log(self, user_id: str,
                            limit: int = 50) -> List[Dict[str, Any]]:
        records = self.governance.audit.query(user_id=user_id, limit=limit)
        return [r.to_dict() for r in records]

    async def get_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        model = await self.memory.store.load_user_model(user_id)
        if model:
            return model.to_dict()
        return None

    async def get_strategy(self, user_id: str) -> Optional[Dict[str, Any]]:
        snap = await self.memory.store.load_latest_snapshot(user_id)
        if snap:
            return snap.to_dict()
        return None
