"""NRS Metacognition — Learning & Strategy Adaptation.

Two cooperating subsystems:

1. **Outcome Learning Engine** — after every interaction, converts user
   corrections, satisfaction signals, and validator outcomes into
   reusable LessonRecords.

2. **Strategy Adapter** — consumes lessons and adjusts the
   StrategyPolicySnapshot over time.  Adaptation is partitioned into
   three safety classes:

   - auto_adaptive: preference, framing, retrieval ordering, clarification
     heuristics.  Applied immediately, no gate.
   - gated_adaptive: low-risk routing changes, planner defaults,
     summarisation strategy, critique thresholds.  Applied only if a
     lightweight validator passes.
   - review_required: high-risk domain policy, refusal thresholds,
     validation bypasses.  Never applied without explicit operator review.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from nrsip.metacognition_types import (
    ConversationEpisode,
    CritiqueVerdict,
    EpisodeOutcome,
    GoalState,
    LessonRecord,
    PolicyDelta,
    ProcessingMode,
    ReasoningPlan,
    SafetyClass,
    SelfAssessment,
    StrategyPolicySnapshot,
    UserModel,
    _now_ms,
    _uid,
)
from nrsip.metacognition_memory import MetacognitionMemory

logger = logging.getLogger("nrs.metacognition.learning")


# ── Outcome signals ──────────────────────────────────────────────────────────

@dataclass
class OutcomeSignal:
    """Observable signal from a completed interaction."""
    signal_type: str          # correction | satisfaction | validator | timeout | abandonment
    description: str
    confidence: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp_ms: int = field(default_factory=_now_ms)


# ── Outcome Learning Engine ──────────────────────────────────────────────────

class OutcomeLearningEngine:
    """Converts raw outcome signals into structured, reusable lessons.

    Runs after every exchange.  Decides which signals are strong enough
    to become lessons, classifies their safety scope, and persists them.
    """

    CORRECTION_LESSON_CONFIDENCE = 0.85
    SATISFACTION_LESSON_CONFIDENCE = 0.60
    VALIDATOR_LESSON_CONFIDENCE = 0.75
    ABANDONMENT_LESSON_CONFIDENCE = 0.50

    def __init__(self, memory: MetacognitionMemory) -> None:
        self.memory = memory

    async def process_outcome(
        self,
        episode: ConversationEpisode,
        user: UserModel,
        plan: ReasoningPlan,
        assessments: List[SelfAssessment],
        signals: List[OutcomeSignal],
    ) -> List[LessonRecord]:
        """Extract lessons from the completed interaction."""
        lessons: List[LessonRecord] = []

        for signal in signals:
            extracted = self._extract_from_signal(
                signal, episode, user, plan, assessments)
            lessons.extend(extracted)

        implicit = self._extract_implicit_lessons(
            episode, user, plan, assessments)
        lessons.extend(implicit)

        for lesson in lessons:
            await self.memory.store_lesson(lesson)

        return lessons

    def _extract_from_signal(
        self,
        signal: OutcomeSignal,
        episode: ConversationEpisode,
        user: UserModel,
        plan: ReasoningPlan,
        assessments: List[SelfAssessment],
    ) -> List[LessonRecord]:
        lessons: List[LessonRecord] = []

        if signal.signal_type == "correction":
            lessons.append(LessonRecord(
                episode_id=episode.episode_id,
                user_id=user.user_id,
                lesson_type="factual_correction",
                description=signal.description,
                domain=signal.metadata.get("domain", ""),
                scope="user",
                reuse_conditions=["same_user", "similar_query"],
                safety_class=self._classify_correction_safety(signal),
                confidence=self.CORRECTION_LESSON_CONFIDENCE,
                evidence_ids=[episode.episode_id],
            ))

            user.record_correction(
                original=signal.metadata.get("original", ""),
                corrected=signal.metadata.get("corrected", ""),
                domain=signal.metadata.get("domain", ""),
            )

        elif signal.signal_type == "satisfaction":
            satisfaction = signal.confidence
            if satisfaction > 0.8:
                lessons.append(LessonRecord(
                    episode_id=episode.episode_id,
                    user_id=user.user_id,
                    lesson_type="positive_strategy",
                    description=(
                        f"Strategy worked well: mode={plan.chosen_mode.value}, "
                        f"decomposition={plan.decomposition_strategy or 'none'}"
                    ),
                    scope="user",
                    reuse_conditions=["same_user", "similar_domain"],
                    safety_class=SafetyClass.AUTO_ADAPTIVE,
                    confidence=self.SATISFACTION_LESSON_CONFIDENCE,
                    evidence_ids=[episode.episode_id],
                ))
            elif satisfaction < 0.3:
                lessons.append(LessonRecord(
                    episode_id=episode.episode_id,
                    user_id=user.user_id,
                    lesson_type="negative_strategy",
                    description=(
                        f"Strategy underperformed: mode={plan.chosen_mode.value}, "
                        f"decomposition={plan.decomposition_strategy or 'none'}"
                    ),
                    scope="user",
                    reuse_conditions=["same_user", "similar_domain"],
                    safety_class=SafetyClass.AUTO_ADAPTIVE,
                    confidence=self.SATISFACTION_LESSON_CONFIDENCE,
                    evidence_ids=[episode.episode_id],
                ))

        elif signal.signal_type == "validator":
            passed = signal.metadata.get("passed", True)
            if not passed:
                lessons.append(LessonRecord(
                    episode_id=episode.episode_id,
                    user_id=user.user_id,
                    lesson_type="validator_failure",
                    description=signal.description,
                    domain=signal.metadata.get("domain", ""),
                    scope="global",
                    reuse_conditions=["any_user", "same_domain"],
                    safety_class=SafetyClass.GATED_ADAPTIVE,
                    confidence=self.VALIDATOR_LESSON_CONFIDENCE,
                    evidence_ids=[episode.episode_id],
                ))

        elif signal.signal_type == "abandonment":
            lessons.append(LessonRecord(
                episode_id=episode.episode_id,
                user_id=user.user_id,
                lesson_type="interaction_abandoned",
                description=signal.description or "User abandoned interaction",
                scope="user",
                reuse_conditions=["same_user"],
                safety_class=SafetyClass.AUTO_ADAPTIVE,
                confidence=self.ABANDONMENT_LESSON_CONFIDENCE,
                evidence_ids=[episode.episode_id],
            ))

        elif signal.signal_type == "timeout":
            lessons.append(LessonRecord(
                episode_id=episode.episode_id,
                user_id=user.user_id,
                lesson_type="latency_issue",
                description="Response exceeded latency budget",
                scope="global",
                reuse_conditions=["any_user"],
                safety_class=SafetyClass.AUTO_ADAPTIVE,
                confidence=0.70,
                evidence_ids=[episode.episode_id],
            ))

        return lessons

    def _extract_implicit_lessons(
        self,
        episode: ConversationEpisode,
        user: UserModel,
        plan: ReasoningPlan,
        assessments: List[SelfAssessment],
    ) -> List[LessonRecord]:
        """Derive lessons that the user did not explicitly provide."""
        lessons: List[LessonRecord] = []

        # Multiple revision rounds suggest the initial strategy was poor
        revision_count = sum(1 for a in assessments
                            if a.verdict in (CritiqueVerdict.REVISE, CritiqueVerdict.ESCALATE))
        if revision_count >= 2:
            lessons.append(LessonRecord(
                episode_id=episode.episode_id,
                user_id=user.user_id,
                lesson_type="excessive_revision",
                description=(
                    f"Required {revision_count} revision rounds; "
                    f"initial plan confidence was {plan.planner_confidence:.2f}"
                ),
                scope="user",
                reuse_conditions=["same_user", "similar_query_complexity"],
                safety_class=SafetyClass.GATED_ADAPTIVE,
                confidence=0.65,
                evidence_ids=[episode.episode_id],
            ))

        # Clarification was requested — record pattern
        if plan.clarification_needed:
            lessons.append(LessonRecord(
                episode_id=episode.episode_id,
                user_id=user.user_id,
                lesson_type="clarification_pattern",
                description="System needed to ask for clarification",
                scope="user",
                reuse_conditions=["same_user", "similar_ambiguity"],
                safety_class=SafetyClass.AUTO_ADAPTIVE,
                confidence=0.60,
                evidence_ids=[episode.episode_id],
            ))

        # If user expertise was high but we over-explained
        for domain, expertise in user.expertise_estimates.items():
            if expertise > 0.7:
                for a in assessments:
                    verbosity_issues = [f for f in a.critique_findings
                                        if f.category == "verbosity_mismatch"]
                    if verbosity_issues:
                        lessons.append(LessonRecord(
                            episode_id=episode.episode_id,
                            user_id=user.user_id,
                            lesson_type="expertise_verbosity_mismatch",
                            description=f"User is expert in {domain}, reduce explanation depth",
                            domain=domain,
                            scope="user",
                            reuse_conditions=["same_user", "same_domain"],
                            safety_class=SafetyClass.AUTO_ADAPTIVE,
                            confidence=0.70,
                            evidence_ids=[episode.episode_id],
                        ))
                        break

        return lessons

    def _classify_correction_safety(self, signal: OutcomeSignal) -> SafetyClass:
        domain = signal.metadata.get("domain", "").lower()
        high_risk = {"medical", "legal", "financial", "safety", "defense"}
        if domain in high_risk:
            return SafetyClass.REVIEW_REQUIRED
        return SafetyClass.GATED_ADAPTIVE


# ── Satisfaction Detector ────────────────────────────────────────────────────

class SatisfactionDetector:
    """Infer user satisfaction from conversational signals.

    Returns a float 0.0 (very dissatisfied) to 1.0 (very satisfied).
    """

    _POSITIVE = frozenset({
        "thanks", "thank", "perfect", "great", "awesome", "excellent",
        "exactly", "yes", "correct", "right", "good", "helpful", "love",
        "nice", "wonderful", "fantastic",
    })
    _NEGATIVE = frozenset({
        "wrong", "incorrect", "no", "bad", "terrible", "awful", "hate",
        "useless", "not what", "that's not", "you're wrong", "doesn't",
    })
    _CORRECTION = frozenset({
        "actually", "no,", "that's wrong", "incorrect", "correction",
        "not quite", "that's not right",
    })

    def detect(self, user_text: str) -> OutcomeSignal:
        text_lower = user_text.lower()
        tokens = set(text_lower.split())

        pos_count = len(tokens & self._POSITIVE)
        neg_count = len(tokens & self._NEGATIVE)
        has_correction = any(c in text_lower for c in self._CORRECTION)

        if has_correction:
            return OutcomeSignal(
                signal_type="correction",
                description=f"User corrected: {user_text[:200]}",
                confidence=0.2,
                metadata={"original": "", "corrected": user_text[:200]},
            )

        total = pos_count + neg_count
        if total == 0:
            return OutcomeSignal(
                signal_type="satisfaction",
                description="neutral",
                confidence=0.5,
            )

        satisfaction = pos_count / max(total, 1)
        return OutcomeSignal(
            signal_type="satisfaction",
            description="positive" if satisfaction > 0.5 else "negative",
            confidence=satisfaction,
        )


# ── Strategy Adapter ─────────────────────────────────────────────────────────

class StrategyAdapter:
    """Adjusts the StrategyPolicySnapshot based on accumulated lessons.

    Respects safety classifications:
    - AUTO_ADAPTIVE:  apply immediately
    - GATED_ADAPTIVE: apply only if validator passes
    - REVIEW_REQUIRED: queue for human review, never auto-apply
    """

    BATCH_SIZE = 10
    MIN_LESSONS_FOR_ADAPTATION = 3
    REVIEW_QUEUE: List[Tuple[LessonRecord, str]] = []

    def __init__(self, memory: MetacognitionMemory) -> None:
        self.memory = memory

    async def adapt(
        self,
        user_id: str,
        lessons: List[LessonRecord],
    ) -> StrategyPolicySnapshot:
        strategy = await self.memory.get_or_create_strategy(user_id)

        auto_lessons = [l for l in lessons
                        if l.safety_class == SafetyClass.AUTO_ADAPTIVE
                        and not l.invalidated]
        gated_lessons = [l for l in lessons
                         if l.safety_class == SafetyClass.GATED_ADAPTIVE
                         and not l.invalidated]
        review_lessons = [l for l in lessons
                          if l.safety_class == SafetyClass.REVIEW_REQUIRED
                          and not l.invalidated]

        for lesson in auto_lessons:
            self._apply_auto(strategy, lesson)

        for lesson in gated_lessons:
            if self._gate_validates(lesson, strategy):
                self._apply_gated(strategy, lesson)
            else:
                logger.info("Gated lesson %s did not pass validator", lesson.lesson_id)

        for lesson in review_lessons:
            self.REVIEW_QUEUE.append((lesson, user_id))
            logger.info("Lesson %s queued for human review", lesson.lesson_id)

        await self.memory.save_strategy(strategy)
        return strategy

    # -- Auto-adaptive rules -----------------------------------------------

    def _apply_auto(self, strategy: StrategyPolicySnapshot,
                    lesson: LessonRecord) -> None:
        if lesson.lesson_type == "positive_strategy":
            lesson.mark_applied()
            return

        if lesson.lesson_type == "negative_strategy":
            lesson.mark_applied()
            return

        if lesson.lesson_type == "expertise_verbosity_mismatch":
            old = strategy.verbosity_preference
            new = max(0.0, old - 0.1)
            strategy.apply_delta(PolicyDelta(
                field_changed="verbosity_preference",
                old_value=old, new_value=new,
                lesson_id=lesson.lesson_id,
                reason=lesson.description,
                safety_class=SafetyClass.AUTO_ADAPTIVE,
            ))
            strategy.verbosity_preference = new
            lesson.mark_applied()

        if lesson.lesson_type == "clarification_pattern":
            old = strategy.clarification_threshold
            new = min(0.8, old + 0.05)
            strategy.apply_delta(PolicyDelta(
                field_changed="clarification_threshold",
                old_value=old, new_value=new,
                lesson_id=lesson.lesson_id,
                reason=lesson.description,
                safety_class=SafetyClass.AUTO_ADAPTIVE,
            ))
            strategy.clarification_threshold = new
            lesson.mark_applied()

        if lesson.lesson_type == "interaction_abandoned":
            old = strategy.proactive_clarification
            if not old:
                strategy.apply_delta(PolicyDelta(
                    field_changed="proactive_clarification",
                    old_value=False, new_value=True,
                    lesson_id=lesson.lesson_id,
                    reason="Abandonment suggests need for proactive clarification",
                    safety_class=SafetyClass.AUTO_ADAPTIVE,
                ))
                strategy.proactive_clarification = True
            lesson.mark_applied()

        if lesson.lesson_type == "latency_issue":
            old = strategy.revision_budget
            new = max(1, old - 1)
            if new != old:
                strategy.apply_delta(PolicyDelta(
                    field_changed="revision_budget",
                    old_value=old, new_value=new,
                    lesson_id=lesson.lesson_id,
                    reason="Latency exceeded; reduce revision budget",
                    safety_class=SafetyClass.AUTO_ADAPTIVE,
                ))
                strategy.revision_budget = new
            lesson.mark_applied()

    # -- Gated-adaptive rules ----------------------------------------------

    def _gate_validates(self, lesson: LessonRecord,
                        strategy: StrategyPolicySnapshot) -> bool:
        if lesson.confidence < 0.5:
            return False
        if lesson.applied_count > 5:
            return False
        if lesson.lesson_type == "excessive_revision":
            return strategy.revision_budget > 1
        if lesson.lesson_type == "validator_failure":
            return lesson.confidence >= 0.70
        return True

    def _apply_gated(self, strategy: StrategyPolicySnapshot,
                     lesson: LessonRecord) -> None:
        if lesson.lesson_type == "excessive_revision":
            old = strategy.critique_strictness
            new = max(0.3, old - 0.05)
            strategy.apply_delta(PolicyDelta(
                field_changed="critique_strictness",
                old_value=old, new_value=new,
                lesson_id=lesson.lesson_id,
                reason=lesson.description,
                safety_class=SafetyClass.GATED_ADAPTIVE,
            ))
            strategy.critique_strictness = new
            lesson.mark_applied()

        elif lesson.lesson_type == "validator_failure":
            domain = lesson.domain
            if domain:
                old_hint = strategy.domain_mode_hints.get(domain)
                new_hint = ProcessingMode.DETERMINISTIC.value
                strategy.apply_delta(PolicyDelta(
                    field_changed=f"domain_mode_hints.{domain}",
                    old_value=old_hint, new_value=new_hint,
                    lesson_id=lesson.lesson_id,
                    reason=f"Validator failure in {domain}; force deterministic",
                    safety_class=SafetyClass.GATED_ADAPTIVE,
                ))
                strategy.domain_mode_hints[domain] = new_hint
            lesson.mark_applied()

        elif lesson.lesson_type == "factual_correction":
            old = strategy.evidence_retrieval_threshold
            new = min(0.9, old + 0.05)
            strategy.apply_delta(PolicyDelta(
                field_changed="evidence_retrieval_threshold",
                old_value=old, new_value=new,
                lesson_id=lesson.lesson_id,
                reason="User correction suggests more evidence needed",
                safety_class=SafetyClass.GATED_ADAPTIVE,
            ))
            strategy.evidence_retrieval_threshold = new
            lesson.mark_applied()
