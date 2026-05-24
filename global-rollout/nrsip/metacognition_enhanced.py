"""NRS Metacognition — Enhanced Capabilities.

Extends the base metacognition subsystem with six upgrades:

1. Multi-step reasoning decomposition (actually executes sub-questions)
2. Confidence calibration (tracks prediction accuracy over time)
3. Cross-user lesson aggregation (global knowledge from many users)
4. Full reasoning chain trace (step-by-step audit per answer)
5. Proactive behavior (flags weak prior answers, warns about gaps)
6. Deep self-model (domain performance, knowledge boundaries, strategy history)
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from nrsip.metacognition_types import (
    ClaimConfidence,
    ConversationEpisode,
    CritiqueFinding,
    CritiqueVerdict,
    EpisodeOutcome,
    GoalState,
    LessonRecord,
    PlanAction,
    PolicyDelta,
    ProcessingMode,
    ReasoningPlan,
    ReasoningStep,
    SafetyClass,
    SelfAssessment,
    StrategyPolicySnapshot,
    SubGoal,
    UserModel,
    _now_ms,
    _uid,
)
from nrsip.metacognition_memory import MetacognitionMemory
from nrsip.metacognition_engine import (
    GenerateFn,
    MetacognitiveResult,
    MetacognitionOrchestrator,
)

logger = logging.getLogger("nrs.metacognition.enhanced")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Multi-Step Reasoning Decomposition
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SubQuestion:
    text: str
    answer: str = ""
    confidence: float = 0.0
    domain: str = ""
    mode: ProcessingMode = ProcessingMode.DETERMINISTIC


@dataclass
class DecompositionResult:
    original_query: str
    sub_questions: List[SubQuestion] = field(default_factory=list)
    merged_answer: str = ""
    overall_confidence: float = 0.0


class QueryDecomposer:
    """Breaks complex queries into answerable sub-questions.

    Detects multi-part queries (conjunctions, multiple question marks,
    enumeration patterns, conditional chains) and splits them into
    independent sub-questions that can be answered and merged.
    """

    _SPLIT_SIGNALS = frozenset({
        "and", "also", "additionally", "furthermore", "plus",
        "as well as", "along with", "besides",
    })
    _CONDITIONAL_SIGNALS = ("if", "assuming", "given that", "when")
    _COMPARISON_SIGNALS = ("compare", "versus", "vs", "difference between",
                           "similarities between", "contrast")

    def should_decompose(self, query: str) -> bool:
        q = query.lower()
        question_marks = query.count("?")
        if question_marks >= 2:
            return True
        tokens = set(q.split())
        conjunction_count = len(tokens & self._SPLIT_SIGNALS)
        if conjunction_count >= 2:
            return True
        if any(c in q for c in self._COMPARISON_SIGNALS):
            return True
        if len(query.split()) > 50:
            return True
        return False

    def decompose(self, query: str) -> List[SubQuestion]:
        q = query.strip()
        sub_qs: List[SubQuestion] = []

        if query.count("?") >= 2:
            parts = [p.strip() + "?" for p in query.split("?") if p.strip()]
            for part in parts:
                sub_qs.append(SubQuestion(text=part))
            return sub_qs if len(sub_qs) >= 2 else [SubQuestion(text=q)]

        q_lower = q.lower()
        if any(c in q_lower for c in self._COMPARISON_SIGNALS):
            sub_qs.append(SubQuestion(text=f"Describe the first item: {q}"))
            sub_qs.append(SubQuestion(text=f"Describe the second item: {q}"))
            sub_qs.append(SubQuestion(text=f"What are the key differences and similarities?"))
            return sub_qs

        for signal in sorted(self._SPLIT_SIGNALS, key=len, reverse=True):
            if f" {signal} " in q_lower:
                parts = q_lower.split(f" {signal} ", 1)
                if len(parts) == 2 and len(parts[0]) > 10 and len(parts[1]) > 10:
                    idx = q_lower.index(f" {signal} ")
                    sub_qs.append(SubQuestion(text=q[:idx].strip()))
                    sub_qs.append(SubQuestion(text=q[idx + len(signal) + 2:].strip()))
                    return sub_qs

        return [SubQuestion(text=q)]

    def merge_answers(self, original: str,
                      sub_questions: List[SubQuestion]) -> DecompositionResult:
        answered = [sq for sq in sub_questions if sq.answer]
        if not answered:
            return DecompositionResult(original_query=original)

        if len(answered) == 1:
            return DecompositionResult(
                original_query=original,
                sub_questions=sub_questions,
                merged_answer=answered[0].answer,
                overall_confidence=answered[0].confidence,
            )

        parts: List[str] = []
        for i, sq in enumerate(answered, 1):
            if len(answered) > 2:
                parts.append(f"**Part {i}:** {sq.answer}")
            else:
                parts.append(sq.answer)

        merged = "\n\n".join(parts)
        avg_conf = sum(sq.confidence for sq in answered) / len(answered)

        return DecompositionResult(
            original_query=original,
            sub_questions=sub_questions,
            merged_answer=merged,
            overall_confidence=avg_conf,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Confidence Calibration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class CalibrationBucket:
    """Tracks predicted vs actual accuracy in a confidence range."""
    range_low: float
    range_high: float
    total_predictions: int = 0
    correct_predictions: int = 0

    @property
    def actual_accuracy(self) -> float:
        if self.total_predictions == 0:
            return 0.0
        return self.correct_predictions / self.total_predictions

    @property
    def calibration_error(self) -> float:
        midpoint = (self.range_low + self.range_high) / 2
        return abs(midpoint - self.actual_accuracy)


class ConfidenceCalibrator:
    """Tracks whether confidence scores predict correctness over time.

    Maintains per-domain calibration buckets.  After enough data,
    applies a correction factor so that a reported 0.8 confidence
    actually means ~80% accuracy.
    """

    BUCKET_COUNT = 10
    MIN_SAMPLES_FOR_CALIBRATION = 20

    def __init__(self) -> None:
        self._domain_buckets: Dict[str, List[CalibrationBucket]] = {}
        self._global_buckets = self._make_buckets()

    def _make_buckets(self) -> List[CalibrationBucket]:
        step = 1.0 / self.BUCKET_COUNT
        return [CalibrationBucket(range_low=i * step, range_high=(i + 1) * step)
                for i in range(self.BUCKET_COUNT)]

    def record_outcome(self, predicted_confidence: float,
                       was_correct: bool, domain: str = "") -> None:
        conf = max(0.0, min(1.0, predicted_confidence))
        bucket_idx = min(int(conf * self.BUCKET_COUNT), self.BUCKET_COUNT - 1)

        self._global_buckets[bucket_idx].total_predictions += 1
        if was_correct:
            self._global_buckets[bucket_idx].correct_predictions += 1

        if domain:
            if domain not in self._domain_buckets:
                self._domain_buckets[domain] = self._make_buckets()
            self._domain_buckets[domain][bucket_idx].total_predictions += 1
            if was_correct:
                self._domain_buckets[domain][bucket_idx].correct_predictions += 1

    def calibrate(self, raw_confidence: float, domain: str = "") -> float:
        """Apply calibration correction to a raw confidence score."""
        buckets = self._domain_buckets.get(domain, self._global_buckets)
        total_samples = sum(b.total_predictions for b in buckets)
        if total_samples < self.MIN_SAMPLES_FOR_CALIBRATION:
            return raw_confidence

        bucket_idx = min(int(raw_confidence * self.BUCKET_COUNT), self.BUCKET_COUNT - 1)
        bucket = buckets[bucket_idx]
        if bucket.total_predictions < 5:
            return raw_confidence

        return bucket.actual_accuracy

    @property
    def expected_calibration_error(self) -> float:
        """Mean absolute calibration error across all buckets."""
        total = sum(b.total_predictions for b in self._global_buckets)
        if total == 0:
            return 0.0
        ece = 0.0
        for b in self._global_buckets:
            weight = b.total_predictions / total
            ece += weight * b.calibration_error
        return ece

    def report(self, domain: str = "") -> Dict[str, Any]:
        buckets = self._domain_buckets.get(domain, self._global_buckets)
        return {
            "domain": domain or "global",
            "total_predictions": sum(b.total_predictions for b in buckets),
            "expected_calibration_error": self.expected_calibration_error,
            "buckets": [
                {
                    "range": f"{b.range_low:.1f}-{b.range_high:.1f}",
                    "predictions": b.total_predictions,
                    "accuracy": round(b.actual_accuracy, 3),
                    "error": round(b.calibration_error, 3),
                }
                for b in buckets if b.total_predictions > 0
            ],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Cross-User Lesson Aggregation
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class GlobalLesson:
    """A lesson derived from multiple users' corrections."""
    lesson_id: str = field(default_factory=lambda: _uid("gl-"))
    description: str = ""
    domain: str = ""
    contributing_users: int = 0
    contributing_episodes: List[str] = field(default_factory=list)
    confidence: float = 0.0
    first_seen_ms: int = field(default_factory=_now_ms)
    last_seen_ms: int = field(default_factory=_now_ms)
    invalidated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "description": self.description,
            "domain": self.domain,
            "contributing_users": self.contributing_users,
            "contributing_episodes": self.contributing_episodes[-20:],
            "confidence": self.confidence,
            "first_seen_ms": self.first_seen_ms,
            "last_seen_ms": self.last_seen_ms,
            "invalidated": self.invalidated,
        }


class CrossUserAggregator:
    """Aggregates per-user lessons into global knowledge.

    When N distinct users independently correct the same type of error
    (matched by domain + description similarity), the correction is
    promoted to a GlobalLesson that applies to all users.
    """

    PROMOTION_THRESHOLD = 3
    MAX_GLOBAL_LESSONS = 500

    def __init__(self) -> None:
        self._global_lessons: Dict[str, GlobalLesson] = {}
        self._correction_clusters: Dict[str, List[LessonRecord]] = defaultdict(list)

    def ingest(self, lesson: LessonRecord) -> Optional[GlobalLesson]:
        if lesson.lesson_type != "factual_correction":
            return None
        if lesson.safety_class == SafetyClass.REVIEW_REQUIRED:
            return None

        cluster_key = self._cluster_key(lesson)
        self._correction_clusters[cluster_key].append(lesson)

        cluster = self._correction_clusters[cluster_key]
        unique_users = len(set(l.user_id for l in cluster))

        if unique_users >= self.PROMOTION_THRESHOLD:
            existing = self._global_lessons.get(cluster_key)
            if existing:
                existing.contributing_users = unique_users
                existing.contributing_episodes.append(lesson.episode_id)
                existing.confidence = min(0.95, 0.5 + unique_users * 0.1)
                existing.last_seen_ms = _now_ms()
                return existing

            gl = GlobalLesson(
                description=lesson.description,
                domain=lesson.domain,
                contributing_users=unique_users,
                contributing_episodes=[l.episode_id for l in cluster],
                confidence=min(0.95, 0.5 + unique_users * 0.1),
            )
            self._global_lessons[cluster_key] = gl
            self._enforce_limit()
            return gl

        return None

    def get_global_lessons(self, domain: str = "",
                           limit: int = 20) -> List[GlobalLesson]:
        lessons = [gl for gl in self._global_lessons.values()
                   if not gl.invalidated
                   and (not domain or gl.domain == domain)]
        lessons.sort(key=lambda gl: gl.confidence, reverse=True)
        return lessons[:limit]

    def _cluster_key(self, lesson: LessonRecord) -> str:
        words = sorted(set(lesson.description.lower().split()))
        sig = " ".join(words[:10])
        return f"{lesson.domain}:{sig}"

    def _enforce_limit(self) -> None:
        while len(self._global_lessons) > self.MAX_GLOBAL_LESSONS:
            oldest_key = min(self._global_lessons,
                             key=lambda k: self._global_lessons[k].last_seen_ms)
            del self._global_lessons[oldest_key]


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Reasoning Chain Trace
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ReasoningStep_Trace:
    """One step in the reasoning chain."""
    step_number: int
    stage: str               # plan | recall | decompose | generate | critique | revise | finalize
    description: str
    input_summary: str = ""
    output_summary: str = ""
    confidence: float = 0.0
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step_number,
            "stage": self.stage,
            "description": self.description,
            "input": self.input_summary,
            "output": self.output_summary,
            "confidence": self.confidence,
            "duration_ms": round(self.duration_ms, 1),
            "metadata": self.metadata,
        }


@dataclass
class ReasoningChain:
    """Full reasoning trace for one query-answer cycle."""
    chain_id: str = field(default_factory=lambda: _uid("chain-"))
    query: str = ""
    steps: List[ReasoningStep_Trace] = field(default_factory=list)
    final_verdict: str = ""
    total_duration_ms: float = 0.0
    revision_count: int = 0
    created_at_ms: int = field(default_factory=_now_ms)

    def add_step(self, stage: str, description: str,
                 input_summary: str = "", output_summary: str = "",
                 confidence: float = 0.0, duration_ms: float = 0.0,
                 metadata: Optional[Dict[str, Any]] = None) -> None:
        self.steps.append(ReasoningStep_Trace(
            step_number=len(self.steps) + 1,
            stage=stage,
            description=description,
            input_summary=input_summary,
            output_summary=output_summary,
            confidence=confidence,
            duration_ms=duration_ms,
            metadata=metadata or {},
        ))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "query": self.query,
            "steps": [s.to_dict() for s in self.steps],
            "final_verdict": self.final_verdict,
            "total_duration_ms": round(self.total_duration_ms, 1),
            "revision_count": self.revision_count,
        }


class ReasoningTracer:
    """Wraps a MetacognitionOrchestrator to produce reasoning chain traces."""

    def __init__(self) -> None:
        self._chains: Dict[str, ReasoningChain] = {}
        self._max_chains = 1000

    def start_chain(self, query: str) -> ReasoningChain:
        chain = ReasoningChain(query=query)
        self._chains[chain.chain_id] = chain
        if len(self._chains) > self._max_chains:
            oldest = min(self._chains, key=lambda k: self._chains[k].created_at_ms)
            del self._chains[oldest]
        return chain

    def trace_from_result(self, result: MetacognitiveResult) -> ReasoningChain:
        chain = self.start_chain(result.plan.query)
        t0 = result.plan.created_at_ms

        chain.add_step(
            stage="plan",
            description=f"Created plan with {len(result.plan.steps)} steps, mode={result.plan.chosen_mode.value}",
            input_summary=result.plan.query[:100],
            output_summary=f"confidence={result.plan.planner_confidence:.2f}, evidence_needed={result.plan.evidence_needed}",
            confidence=result.plan.planner_confidence,
        )

        for i, assessment in enumerate(result.assessments):
            stage = "pre_assessment" if i == 0 else f"critique_round_{assessment.revision_round}"
            findings_str = ", ".join(f.category for f in assessment.critique_findings) or "none"
            chain.add_step(
                stage=stage,
                description=f"Verdict: {assessment.verdict.value}, findings: {findings_str}",
                confidence=assessment.overall_confidence,
                metadata={
                    "findings_count": len(assessment.critique_findings),
                    "critical": assessment.has_critical_findings,
                },
            )

        final_stage = "clarification" if result.is_clarification else "finalize"
        chain.add_step(
            stage=final_stage,
            description=f"{'Asked clarifying question' if result.is_clarification else 'Finalized answer'}",
            output_summary=(result.clarification_question if result.is_clarification
                           else result.final_answer[:200]),
        )

        chain.final_verdict = final_stage
        chain.revision_count = result.revision_rounds
        chain.total_duration_ms = result.processing_time_ms
        return chain

    def get_chain(self, chain_id: str) -> Optional[ReasoningChain]:
        return self._chains.get(chain_id)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Proactive Behavior
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ProactiveNotice:
    """Something the system wants to tell the user unprompted."""
    notice_type: str         # weak_prior_answer | knowledge_gap | follow_up | correction_update
    priority: str            # low | medium | high
    message: str
    related_episode_id: str = ""
    evidence: str = ""
    created_at_ms: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "notice_type": self.notice_type,
            "priority": self.priority,
            "message": self.message,
            "related_episode_id": self.related_episode_id,
            "evidence": self.evidence,
        }


class ProactiveEngine:
    """Generates unsolicited notices when the system has something useful to say.

    Triggers:
    - A prior answer had low confidence and a better answer is now available.
    - A knowledge gap was detected and has since been filled.
    - A global lesson contradicts something told to this user.
    - A follow-up would be natural based on the conversation trajectory.
    """

    LOW_CONFIDENCE_THRESHOLD = 0.50
    GAP_CHECK_WINDOW_MS = 7 * 24 * 3600 * 1000  # 7 days

    def check(
        self,
        user: UserModel,
        recent_episodes: List[ConversationEpisode],
        global_lessons: List[GlobalLesson],
        goal: Optional[GoalState] = None,
    ) -> List[ProactiveNotice]:
        notices: List[ProactiveNotice] = []

        # 1. Flag weak prior answers
        for ep in recent_episodes:
            for sig_key, sig_val in ep.outcome_signals.items():
                if sig_key == "confidence" and isinstance(sig_val, (int, float)):
                    if sig_val < self.LOW_CONFIDENCE_THRESHOLD:
                        notices.append(ProactiveNotice(
                            notice_type="weak_prior_answer",
                            priority="medium",
                            message=f"My earlier answer about '{ep.summary[:60]}' had low confidence ({sig_val:.0%}). I may be able to do better now if you'd like to revisit it.",
                            related_episode_id=ep.episode_id,
                        ))

        # 2. Global lessons that contradict user's prior claims
        user_claims = set()
        for ep in recent_episodes:
            user_claims.update(ep.claims)
        for gl in global_lessons:
            gl_words = set(gl.description.lower().split())
            for claim in user_claims:
                claim_words = set(claim.lower().split())
                overlap = len(gl_words & claim_words)
                if overlap >= 3 and gl.contributing_users >= 3:
                    notices.append(ProactiveNotice(
                        notice_type="correction_update",
                        priority="high",
                        message=f"Multiple users have reported a correction related to: {gl.description[:100]}. This may affect something we discussed previously.",
                        evidence=f"{gl.contributing_users} users, confidence {gl.confidence:.0%}",
                    ))
                    break

        # 3. Unresolved items from prior sessions
        for ep in recent_episodes:
            for item in ep.unresolved_items:
                notices.append(ProactiveNotice(
                    notice_type="follow_up",
                    priority="low",
                    message=f"We left this unresolved last time: {item[:100]}. Would you like to pick it up?",
                    related_episode_id=ep.episode_id,
                ))

        # 4. Goal with open subgoals
        if goal and goal.status == "active" and goal.open_subgoals:
            remaining = [sg.description for sg in goal.open_subgoals[:3]]
            notices.append(ProactiveNotice(
                notice_type="follow_up",
                priority="medium",
                message=f"You still have open items: {'; '.join(remaining)}. Want to continue?",
            ))

        return notices


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Deep Self-Model
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class DomainPerformance:
    """Tracks system performance in a specific domain over time."""
    domain: str
    total_queries: int = 0
    successful_queries: int = 0
    corrections_received: int = 0
    avg_confidence: float = 0.5
    avg_satisfaction: float = 0.5
    preferred_mode: str = "deterministic"
    last_failure_description: str = ""
    last_updated_ms: int = field(default_factory=_now_ms)

    @property
    def success_rate(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return self.successful_queries / self.total_queries

    @property
    def is_weak_domain(self) -> bool:
        return (self.total_queries >= 5
                and (self.success_rate < 0.6 or self.corrections_received >= 3))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "total_queries": self.total_queries,
            "success_rate": round(self.success_rate, 3),
            "corrections": self.corrections_received,
            "avg_confidence": round(self.avg_confidence, 3),
            "is_weak": self.is_weak_domain,
            "preferred_mode": self.preferred_mode,
        }


@dataclass
class StrategyEffectivenessRecord:
    """Tracks how well a particular strategy performed."""
    strategy_description: str
    times_used: int = 0
    times_succeeded: int = 0
    avg_revision_rounds: float = 0.0
    avg_latency_ms: float = 0.0

    @property
    def effectiveness(self) -> float:
        if self.times_used == 0:
            return 0.0
        return self.times_succeeded / self.times_used

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy_description,
            "used": self.times_used,
            "effectiveness": round(self.effectiveness, 3),
            "avg_revisions": round(self.avg_revision_rounds, 1),
            "avg_latency_ms": round(self.avg_latency_ms, 0),
        }


class DeepSelfModel:
    """Extended self-model with domain tracking, knowledge boundaries, and strategy history.

    The base SelfModel asks "am I confident about this specific query?"
    This asks "am I generally good at this domain?" and "which strategies
    work best for me?" and "where are my knowledge boundaries?"
    """

    def __init__(self) -> None:
        self._domain_performance: Dict[str, DomainPerformance] = {}
        self._strategy_history: Dict[str, StrategyEffectivenessRecord] = {}
        self._known_weak_areas: Set[str] = set()
        self._knowledge_boundaries: Dict[str, float] = {}

    def record_interaction(
        self,
        domain: str,
        was_successful: bool,
        was_corrected: bool,
        confidence: float,
        satisfaction: float,
        mode: str,
        strategy_description: str,
        revision_rounds: int,
        latency_ms: float,
    ) -> None:
        dp = self._domain_performance.setdefault(
            domain, DomainPerformance(domain=domain))
        dp.total_queries += 1
        if was_successful:
            dp.successful_queries += 1
        if was_corrected:
            dp.corrections_received += 1
        n = dp.total_queries
        dp.avg_confidence = dp.avg_confidence * (n - 1) / n + confidence / n
        dp.avg_satisfaction = dp.avg_satisfaction * (n - 1) / n + satisfaction / n
        dp.preferred_mode = mode
        dp.last_updated_ms = _now_ms()

        if dp.is_weak_domain:
            self._known_weak_areas.add(domain)

        se = self._strategy_history.setdefault(
            strategy_description,
            StrategyEffectivenessRecord(strategy_description=strategy_description))
        se.times_used += 1
        if was_successful:
            se.times_succeeded += 1
        n2 = se.times_used
        se.avg_revision_rounds = se.avg_revision_rounds * (n2 - 1) / n2 + revision_rounds / n2
        se.avg_latency_ms = se.avg_latency_ms * (n2 - 1) / n2 + latency_ms / n2

        self._knowledge_boundaries[domain] = dp.success_rate

    def get_domain_assessment(self, domain: str) -> Dict[str, Any]:
        dp = self._domain_performance.get(domain)
        if not dp:
            return {"domain": domain, "known": False, "recommendation": "proceed_with_caution"}

        recommendation = "confident"
        if dp.is_weak_domain:
            recommendation = "seek_evidence"
        elif dp.total_queries < 5:
            recommendation = "proceed_with_caution"

        return {
            "domain": domain,
            "known": True,
            "performance": dp.to_dict(),
            "recommendation": recommendation,
        }

    def get_best_strategy(self, domain: str = "") -> Optional[str]:
        if not self._strategy_history:
            return None
        candidates = list(self._strategy_history.values())
        candidates = [s for s in candidates if s.times_used >= 3]
        if not candidates:
            return None
        best = max(candidates, key=lambda s: s.effectiveness)
        return best.strategy_description if best.effectiveness > 0.5 else None

    @property
    def weak_domains(self) -> Set[str]:
        return self._known_weak_areas.copy()

    @property
    def knowledge_map(self) -> Dict[str, float]:
        return dict(self._knowledge_boundaries)

    def full_report(self) -> Dict[str, Any]:
        return {
            "domain_performance": {d: dp.to_dict()
                                   for d, dp in self._domain_performance.items()},
            "weak_domains": sorted(self._known_weak_areas),
            "knowledge_boundaries": {d: round(v, 3)
                                     for d, v in self._knowledge_boundaries.items()},
            "strategy_effectiveness": {s: se.to_dict()
                                       for s, se in self._strategy_history.items()
                                       if se.times_used >= 2},
            "best_strategy": self.get_best_strategy(),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Enhanced Orchestrator (wires all enhancements together)
# ═══════════════════════════════════════════════════════════════════════════════

class EnhancedMetacognition:
    """Facade that adds all six enhancements to the base metacognition system.

    Usage::

        from nrsip.metacognition_bridge import MetacognitionBridge
        from nrsip.metacognition_enhanced import EnhancedMetacognition

        bridge = MetacognitionBridge.create()
        enhanced = EnhancedMetacognition(bridge)

        result = await enhanced.process(query, session_id, user_id, domain)
        # result now includes: reasoning chain, proactive notices,
        # calibrated confidence, decomposed sub-answers, and domain assessment.
    """

    def __init__(self, bridge) -> None:
        self.bridge = bridge
        self.decomposer = QueryDecomposer()
        self.calibrator = ConfidenceCalibrator()
        self.aggregator = CrossUserAggregator()
        self.tracer = ReasoningTracer()
        self.proactive = ProactiveEngine()
        self.deep_model = DeepSelfModel()

    async def process(
        self,
        query: str,
        session_id: str,
        user_id: str,
        domain: str = "",
        generate_fn: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """Run the full enhanced metacognitive pipeline."""

        # 1. Decompose if needed
        decomposition = None
        if self.decomposer.should_decompose(query):
            sub_qs = self.decomposer.decompose(query)
            if len(sub_qs) > 1:
                for sq in sub_qs:
                    answer = await self.bridge.metacognitive_wrap(
                        raw_answer="", query=sq.text,
                        session_id=session_id, user_id=user_id,
                        domain=domain, generate_fn=generate_fn,
                    )
                    sq.answer = answer
                    sq.confidence = 0.7
                decomposition = self.decomposer.merge_answers(query, sub_qs)
                final_answer = decomposition.merged_answer
            else:
                final_answer = await self.bridge.metacognitive_wrap(
                    raw_answer="", query=query,
                    session_id=session_id, user_id=user_id,
                    domain=domain, generate_fn=generate_fn,
                )
        else:
            final_answer = await self.bridge.metacognitive_wrap(
                raw_answer="", query=query,
                session_id=session_id, user_id=user_id,
                domain=domain, generate_fn=generate_fn,
            )

        # 2. Build reasoning chain from last result
        chain = None
        if self.bridge._last_result:
            chain = self.tracer.trace_from_result(self.bridge._last_result)

        # 3. Calibrate confidence
        raw_confidence = (self.bridge._last_result.assessments[-1].overall_confidence
                         if self.bridge._last_result and self.bridge._last_result.assessments
                         else 0.5)
        calibrated_confidence = self.calibrator.calibrate(raw_confidence, domain)

        # 4. Domain assessment
        domain_assessment = self.deep_model.get_domain_assessment(domain)

        # 5. Proactive notices
        user = await self.bridge.memory.get_or_create_user(user_id)
        recent = await self.bridge.memory.store.list_episodes(user_id, limit=5)
        global_lessons = self.aggregator.get_global_lessons(domain)
        goal = await self.bridge.memory.store.load_active_goal(session_id)
        notices = self.proactive.check(user, recent, global_lessons, goal)

        return {
            "answer": final_answer,
            "raw_confidence": raw_confidence,
            "calibrated_confidence": calibrated_confidence,
            "domain_assessment": domain_assessment,
            "reasoning_chain": chain.to_dict() if chain else None,
            "decomposition": {
                "was_decomposed": decomposition is not None,
                "sub_questions": [{"q": sq.text, "a": sq.answer[:100]}
                                  for sq in (decomposition.sub_questions if decomposition else [])],
            },
            "proactive_notices": [n.to_dict() for n in notices],
        }

    async def post_response_learn(
        self,
        session_id: str,
        user_id: str,
        domain: str = "",
        was_correct: bool = True,
        satisfaction: float = 0.5,
        next_user_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Extended post-response learning with all enhancements."""

        lessons = await self.bridge.post_response_learn(
            session_id=session_id, user_id=user_id,
            next_user_message=next_user_message,
        )

        result = self.bridge._last_result
        raw_conf = (result.assessments[-1].overall_confidence
                    if result and result.assessments else 0.5)

        self.calibrator.record_outcome(raw_conf, was_correct, domain)

        promoted: List[Dict[str, Any]] = []
        for lesson in lessons:
            gl = self.aggregator.ingest(lesson)
            if gl:
                promoted.append(gl.to_dict())

        strategy_desc = f"mode={result.plan.chosen_mode.value}" if result else "unknown"
        self.deep_model.record_interaction(
            domain=domain,
            was_successful=was_correct,
            was_corrected=any(l.lesson_type == "factual_correction" for l in lessons),
            confidence=raw_conf,
            satisfaction=satisfaction,
            mode=result.plan.chosen_mode.value if result else "deterministic",
            strategy_description=strategy_desc,
            revision_rounds=result.revision_rounds if result else 0,
            latency_ms=result.processing_time_ms if result else 0,
        )

        return {
            "lessons_extracted": len(lessons),
            "global_lessons_promoted": promoted,
            "calibration": self.calibrator.report(domain),
            "domain_performance": self.deep_model.get_domain_assessment(domain),
            "self_model_report": self.deep_model.full_report(),
        }
