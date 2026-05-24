"""NRS Metacognition — Core Data Objects.

Seven record types that replace flat turn logs with structured
metacognitive state.  Every subsystem (memory, planner, critique,
learning, governance) reads and writes these objects.

Objects are deliberately plain dataclasses so they serialise to
JSON/Redis/Spanner without an ORM dependency.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple


# ── Shared enums ─────────────────────────────────────────────────────────────

class ProcessingMode(str, Enum):
    DETERMINISTIC = "DETERMINISTIC"
    PROBABILISTIC = "PROBABILISTIC"
    HYBRID = "HYBRID"


class SafetyClass(str, Enum):
    """Learning-safety classification used by governance gates."""
    AUTO_ADAPTIVE = "auto_adaptive"
    GATED_ADAPTIVE = "gated_adaptive"
    REVIEW_REQUIRED = "review_required"


class CritiqueVerdict(str, Enum):
    FINALIZE = "finalize"
    REVISE = "revise"
    CLARIFY = "clarify"
    ESCALATE = "escalate"
    REFUSE = "refuse"


class PlanAction(str, Enum):
    ANSWER_DIRECT = "answer_direct"
    RETRIEVE_EVIDENCE = "retrieve_evidence"
    ASK_CLARIFICATION = "ask_clarification"
    DECOMPOSE_TASK = "decompose_task"
    SWITCH_MODE = "switch_mode"
    REFUSE = "refuse"


class EpisodeOutcome(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    CORRECTED = "corrected"
    FAILED = "failed"
    UNKNOWN = "unknown"


# ── Helpers ──────────────────────────────────────────────────────────────────

def _uid(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:16]}"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _deterministic_id(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


# ── 1. ConversationEpisode ───────────────────────────────────────────────────

@dataclass
class ConversationTurn:
    role: str
    content: str
    timestamp_ms: int = field(default_factory=_now_ms)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp_ms": self.timestamp_ms,
            "metadata": self.metadata,
        }


@dataclass
class ConversationEpisode:
    """Full record of a multi-turn interaction.

    Stores raw turns plus derived summaries, entity/claim extractions,
    active references, and any unresolved follow-ups so that episodic
    recall can retrieve relevant prior conversations by meaning.
    """
    episode_id: str = field(default_factory=lambda: _uid("ep-"))
    session_id: str = ""
    user_id: str = ""
    turns: List[ConversationTurn] = field(default_factory=list)
    summary: str = ""
    entities: List[str] = field(default_factory=list)
    claims: List[str] = field(default_factory=list)
    active_references: List[str] = field(default_factory=list)
    unresolved_items: List[str] = field(default_factory=list)
    running_themes: List[str] = field(default_factory=list)
    outcome: EpisodeOutcome = EpisodeOutcome.UNKNOWN
    outcome_signals: Dict[str, Any] = field(default_factory=dict)
    created_at_ms: int = field(default_factory=_now_ms)
    updated_at_ms: int = field(default_factory=_now_ms)
    tags: Set[str] = field(default_factory=set)

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    def append_turn(self, role: str, content: str,
                    metadata: Optional[Dict[str, Any]] = None) -> None:
        self.turns.append(ConversationTurn(
            role=role, content=content, metadata=metadata or {},
        ))
        self.updated_at_ms = _now_ms()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "turns": [t.to_dict() for t in self.turns],
            "summary": self.summary,
            "entities": self.entities,
            "claims": self.claims,
            "active_references": self.active_references,
            "unresolved_items": self.unresolved_items,
            "running_themes": self.running_themes,
            "outcome": self.outcome.value,
            "outcome_signals": self.outcome_signals,
            "created_at_ms": self.created_at_ms,
            "updated_at_ms": self.updated_at_ms,
            "tags": sorted(self.tags),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ConversationEpisode:
        ep = cls(
            episode_id=d.get("episode_id", _uid("ep-")),
            session_id=d.get("session_id", ""),
            user_id=d.get("user_id", ""),
            summary=d.get("summary", ""),
            entities=d.get("entities", []),
            claims=d.get("claims", []),
            active_references=d.get("active_references", []),
            unresolved_items=d.get("unresolved_items", []),
            running_themes=d.get("running_themes", []),
            outcome=EpisodeOutcome(d.get("outcome", "unknown")),
            outcome_signals=d.get("outcome_signals", {}),
            created_at_ms=d.get("created_at_ms", 0),
            updated_at_ms=d.get("updated_at_ms", 0),
            tags=set(d.get("tags", [])),
        )
        for td in d.get("turns", []):
            ep.turns.append(ConversationTurn(
                role=td["role"], content=td["content"],
                timestamp_ms=td.get("timestamp_ms", 0),
                metadata=td.get("metadata", {}),
            ))
        return ep


# ── 2. UserModel ─────────────────────────────────────────────────────────────

@dataclass
class CorrectionRecord:
    """A single user correction event."""
    original_claim: str
    corrected_claim: str
    domain: str = ""
    timestamp_ms: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_claim": self.original_claim,
            "corrected_claim": self.corrected_claim,
            "domain": self.domain,
            "timestamp_ms": self.timestamp_ms,
        }


@dataclass
class UserModel:
    """Durable model of a specific user's preferences and behaviour.

    Persists across sessions.  Updated after every exchange via the
    learning engine, never from raw turn content alone.
    """
    user_id: str
    preferred_length: str = "moderate"          # brief | moderate | detailed
    preferred_tone: str = "neutral"             # casual | neutral | formal | technical
    expertise_estimates: Dict[str, float] = field(default_factory=dict)
    domain_affinities: Dict[str, float] = field(default_factory=dict)
    correction_history: List[CorrectionRecord] = field(default_factory=list)
    trust_boundaries: Dict[str, str] = field(default_factory=dict)
    recurring_topics: List[str] = field(default_factory=list)
    answer_style_notes: List[str] = field(default_factory=list)
    interaction_count: int = 0
    last_seen_ms: int = field(default_factory=_now_ms)
    created_at_ms: int = field(default_factory=_now_ms)
    version: int = 0

    MAX_CORRECTIONS = 200
    MAX_STYLE_NOTES = 50

    def record_correction(self, original: str, corrected: str,
                          domain: str = "") -> None:
        self.correction_history.append(CorrectionRecord(
            original_claim=original, corrected_claim=corrected, domain=domain,
        ))
        if len(self.correction_history) > self.MAX_CORRECTIONS:
            self.correction_history = self.correction_history[-self.MAX_CORRECTIONS:]
        self.version += 1

    def update_expertise(self, domain: str, delta: float) -> None:
        current = self.expertise_estimates.get(domain, 0.5)
        self.expertise_estimates[domain] = max(0.0, min(1.0, current + delta))
        self.version += 1

    def touch(self) -> None:
        self.last_seen_ms = _now_ms()
        self.interaction_count += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "preferred_length": self.preferred_length,
            "preferred_tone": self.preferred_tone,
            "expertise_estimates": self.expertise_estimates,
            "domain_affinities": self.domain_affinities,
            "correction_history": [c.to_dict() for c in self.correction_history],
            "trust_boundaries": self.trust_boundaries,
            "recurring_topics": self.recurring_topics,
            "answer_style_notes": self.answer_style_notes,
            "interaction_count": self.interaction_count,
            "last_seen_ms": self.last_seen_ms,
            "created_at_ms": self.created_at_ms,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> UserModel:
        m = cls(
            user_id=d["user_id"],
            preferred_length=d.get("preferred_length", "moderate"),
            preferred_tone=d.get("preferred_tone", "neutral"),
            expertise_estimates=d.get("expertise_estimates", {}),
            domain_affinities=d.get("domain_affinities", {}),
            trust_boundaries=d.get("trust_boundaries", {}),
            recurring_topics=d.get("recurring_topics", []),
            answer_style_notes=d.get("answer_style_notes", []),
            interaction_count=d.get("interaction_count", 0),
            last_seen_ms=d.get("last_seen_ms", 0),
            created_at_ms=d.get("created_at_ms", 0),
            version=d.get("version", 0),
        )
        for cd in d.get("correction_history", []):
            m.correction_history.append(CorrectionRecord(
                original_claim=cd["original_claim"],
                corrected_claim=cd["corrected_claim"],
                domain=cd.get("domain", ""),
                timestamp_ms=cd.get("timestamp_ms", 0),
            ))
        return m


# ── 3. GoalState ─────────────────────────────────────────────────────────────

@dataclass
class SubGoal:
    description: str
    status: str = "open"                        # open | complete | blocked
    blockers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "description": self.description,
            "status": self.status,
            "blockers": self.blockers,
        }


@dataclass
class GoalState:
    """Explicit representation of what the user is trying to accomplish.

    Distinct from raw turn history: captures intent, decomposition,
    assumptions, and completion criteria so multi-turn interactions
    feel goal-directed rather than merely conversational.
    """
    goal_id: str = field(default_factory=lambda: _uid("goal-"))
    session_id: str = ""
    primary_objective: str = ""
    subgoals: List[SubGoal] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)
    completion_criteria: List[str] = field(default_factory=list)
    confidence_to_complete: float = 0.5
    status: str = "active"                      # active | completed | abandoned
    created_at_ms: int = field(default_factory=_now_ms)
    updated_at_ms: int = field(default_factory=_now_ms)

    def mark_subgoal(self, index: int, status: str) -> None:
        if 0 <= index < len(self.subgoals):
            self.subgoals[index].status = status
            self.updated_at_ms = _now_ms()

    @property
    def open_subgoals(self) -> List[SubGoal]:
        return [sg for sg in self.subgoals if sg.status == "open"]

    @property
    def progress_pct(self) -> float:
        if not self.subgoals:
            return 0.0
        done = sum(1 for sg in self.subgoals if sg.status == "complete")
        return done / len(self.subgoals)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "session_id": self.session_id,
            "primary_objective": self.primary_objective,
            "subgoals": [sg.to_dict() for sg in self.subgoals],
            "assumptions": self.assumptions,
            "blockers": self.blockers,
            "completion_criteria": self.completion_criteria,
            "confidence_to_complete": self.confidence_to_complete,
            "status": self.status,
            "created_at_ms": self.created_at_ms,
            "updated_at_ms": self.updated_at_ms,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> GoalState:
        gs = cls(
            goal_id=d.get("goal_id", _uid("goal-")),
            session_id=d.get("session_id", ""),
            primary_objective=d.get("primary_objective", ""),
            assumptions=d.get("assumptions", []),
            blockers=d.get("blockers", []),
            completion_criteria=d.get("completion_criteria", []),
            confidence_to_complete=d.get("confidence_to_complete", 0.5),
            status=d.get("status", "active"),
            created_at_ms=d.get("created_at_ms", 0),
            updated_at_ms=d.get("updated_at_ms", 0),
        )
        for sgd in d.get("subgoals", []):
            gs.subgoals.append(SubGoal(
                description=sgd["description"],
                status=sgd.get("status", "open"),
                blockers=sgd.get("blockers", []),
            ))
        return gs


# ── 4. ReasoningPlan ─────────────────────────────────────────────────────────

@dataclass
class ReasoningStep:
    action: PlanAction
    description: str
    target_mode: Optional[ProcessingMode] = None
    retrieval_hints: List[str] = field(default_factory=list)
    estimated_confidence: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action.value,
            "description": self.description,
            "target_mode": self.target_mode.value if self.target_mode else None,
            "retrieval_hints": self.retrieval_hints,
            "estimated_confidence": self.estimated_confidence,
        }


@dataclass
class ReasoningPlan:
    """Pre-answer plan produced by the metacognitive planner.

    Decides the approach before any generation happens: retrieve
    evidence, answer directly, decompose, switch mode, ask a
    clarifying question, or refuse.
    """
    plan_id: str = field(default_factory=lambda: _uid("plan-"))
    session_id: str = ""
    query: str = ""
    steps: List[ReasoningStep] = field(default_factory=list)
    chosen_mode: ProcessingMode = ProcessingMode.DETERMINISTIC
    decomposition_strategy: str = ""
    stopping_condition: str = "single_pass"
    max_revision_rounds: int = 2
    planner_confidence: float = 0.5
    evidence_needed: bool = False
    clarification_needed: bool = False
    created_at_ms: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "session_id": self.session_id,
            "query": self.query,
            "steps": [s.to_dict() for s in self.steps],
            "chosen_mode": self.chosen_mode.value,
            "decomposition_strategy": self.decomposition_strategy,
            "stopping_condition": self.stopping_condition,
            "max_revision_rounds": self.max_revision_rounds,
            "planner_confidence": self.planner_confidence,
            "evidence_needed": self.evidence_needed,
            "clarification_needed": self.clarification_needed,
            "created_at_ms": self.created_at_ms,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ReasoningPlan:
        rp = cls(
            plan_id=d.get("plan_id", _uid("plan-")),
            session_id=d.get("session_id", ""),
            query=d.get("query", ""),
            chosen_mode=ProcessingMode(d.get("chosen_mode", "deterministic")),
            decomposition_strategy=d.get("decomposition_strategy", ""),
            stopping_condition=d.get("stopping_condition", "single_pass"),
            max_revision_rounds=d.get("max_revision_rounds", 2),
            planner_confidence=d.get("planner_confidence", 0.5),
            evidence_needed=d.get("evidence_needed", False),
            clarification_needed=d.get("clarification_needed", False),
            created_at_ms=d.get("created_at_ms", 0),
        )
        for sd in d.get("steps", []):
            rp.steps.append(ReasoningStep(
                action=PlanAction(sd["action"]),
                description=sd["description"],
                target_mode=(ProcessingMode(sd["target_mode"])
                             if sd.get("target_mode") else None),
                retrieval_hints=sd.get("retrieval_hints", []),
                estimated_confidence=sd.get("estimated_confidence", 0.5),
            ))
        return rp


# ── 5. SelfAssessment ────────────────────────────────────────────────────────

@dataclass
class ClaimConfidence:
    """Confidence assessment for a single factual claim in a draft."""
    claim_text: str
    confidence: float
    source: str = ""
    uncertainty_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_text": self.claim_text,
            "confidence": self.confidence,
            "source": self.source,
            "uncertainty_reason": self.uncertainty_reason,
        }


@dataclass
class CritiqueFinding:
    """A single issue found during self-critique."""
    category: str
    severity: str                               # low | medium | high | critical
    description: str
    suggested_action: CritiqueVerdict = CritiqueVerdict.REVISE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "severity": self.severity,
            "description": self.description,
            "suggested_action": self.suggested_action.value,
        }


@dataclass
class SelfAssessment:
    """Introspective evaluation of a draft response.

    Captures per-claim confidence, uncertainty sources, critique
    findings, and escalation triggers so the revision controller
    can decide whether to finalize, revise, clarify, or refuse.
    """
    assessment_id: str = field(default_factory=lambda: _uid("sa-"))
    plan_id: str = ""
    overall_confidence: float = 0.5
    claim_confidences: List[ClaimConfidence] = field(default_factory=list)
    uncertainty_sources: List[str] = field(default_factory=list)
    critique_findings: List[CritiqueFinding] = field(default_factory=list)
    memory_sufficiency: float = 1.0
    strategy_appropriate: bool = True
    escalation_triggers: List[str] = field(default_factory=list)
    verdict: CritiqueVerdict = CritiqueVerdict.FINALIZE
    revision_round: int = 0
    created_at_ms: int = field(default_factory=_now_ms)

    @property
    def has_critical_findings(self) -> bool:
        return any(f.severity == "critical" for f in self.critique_findings)

    @property
    def min_claim_confidence(self) -> float:
        if not self.claim_confidences:
            return self.overall_confidence
        return min(cc.confidence for cc in self.claim_confidences)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "plan_id": self.plan_id,
            "overall_confidence": self.overall_confidence,
            "claim_confidences": [c.to_dict() for c in self.claim_confidences],
            "uncertainty_sources": self.uncertainty_sources,
            "critique_findings": [f.to_dict() for f in self.critique_findings],
            "memory_sufficiency": self.memory_sufficiency,
            "strategy_appropriate": self.strategy_appropriate,
            "escalation_triggers": self.escalation_triggers,
            "verdict": self.verdict.value,
            "revision_round": self.revision_round,
            "created_at_ms": self.created_at_ms,
        }


# ── 6. LessonRecord ─────────────────────────────────────────────────────────

@dataclass
class LessonRecord:
    """A reusable lesson extracted from an interaction outcome.

    The learning engine produces these; the strategy adapter consumes
    them.  Each lesson carries a safety classification that governs
    whether it may be applied automatically.
    """
    lesson_id: str = field(default_factory=lambda: _uid("les-"))
    episode_id: str = ""
    user_id: str = ""
    lesson_type: str = ""
    description: str = ""
    domain: str = ""
    scope: str = "user"                         # user | global | domain
    reuse_conditions: List[str] = field(default_factory=list)
    safety_class: SafetyClass = SafetyClass.AUTO_ADAPTIVE
    confidence: float = 0.5
    applied_count: int = 0
    last_applied_ms: int = 0
    invalidated: bool = False
    invalidation_reason: str = ""
    evidence_ids: List[str] = field(default_factory=list)
    created_at_ms: int = field(default_factory=_now_ms)

    def mark_applied(self) -> None:
        self.applied_count += 1
        self.last_applied_ms = _now_ms()

    def invalidate(self, reason: str) -> None:
        self.invalidated = True
        self.invalidation_reason = reason

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "episode_id": self.episode_id,
            "user_id": self.user_id,
            "lesson_type": self.lesson_type,
            "description": self.description,
            "domain": self.domain,
            "scope": self.scope,
            "reuse_conditions": self.reuse_conditions,
            "safety_class": self.safety_class.value,
            "confidence": self.confidence,
            "applied_count": self.applied_count,
            "last_applied_ms": self.last_applied_ms,
            "invalidated": self.invalidated,
            "invalidation_reason": self.invalidation_reason,
            "evidence_ids": self.evidence_ids,
            "created_at_ms": self.created_at_ms,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> LessonRecord:
        return cls(
            lesson_id=d.get("lesson_id", _uid("les-")),
            episode_id=d.get("episode_id", ""),
            user_id=d.get("user_id", ""),
            lesson_type=d.get("lesson_type", ""),
            description=d.get("description", ""),
            domain=d.get("domain", ""),
            scope=d.get("scope", "user"),
            reuse_conditions=d.get("reuse_conditions", []),
            safety_class=SafetyClass(d.get("safety_class", "auto_adaptive")),
            confidence=d.get("confidence", 0.5),
            applied_count=d.get("applied_count", 0),
            last_applied_ms=d.get("last_applied_ms", 0),
            invalidated=d.get("invalidated", False),
            invalidation_reason=d.get("invalidation_reason", ""),
            evidence_ids=d.get("evidence_ids", []),
            created_at_ms=d.get("created_at_ms", 0),
        )


# ── 7. StrategyPolicySnapshot ────────────────────────────────────────────────

@dataclass
class PolicyDelta:
    """A single change applied to the strategy policy."""
    field_changed: str
    old_value: Any
    new_value: Any
    lesson_id: str = ""
    reason: str = ""
    safety_class: SafetyClass = SafetyClass.AUTO_ADAPTIVE
    timestamp_ms: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_changed": self.field_changed,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "lesson_id": self.lesson_id,
            "reason": self.reason,
            "safety_class": self.safety_class.value,
            "timestamp_ms": self.timestamp_ms,
        }


@dataclass
class StrategyPolicySnapshot:
    """Versioned snapshot of the system's planning and routing behaviour.

    Every time the strategy adapter changes a policy parameter, it
    increments the version and records the delta so that changes are
    auditable and rollbackable.
    """
    snapshot_id: str = field(default_factory=lambda: _uid("snap-"))
    version: int = 0
    user_id: str = ""

    default_mode: ProcessingMode = ProcessingMode.DETERMINISTIC
    clarification_threshold: float = 0.40
    evidence_retrieval_threshold: float = 0.55
    critique_strictness: float = 0.60
    revision_budget: int = 2
    verbosity_preference: float = 0.50
    decomposition_preference: float = 0.50
    proactive_clarification: bool = True

    routing_overrides: Dict[str, str] = field(default_factory=dict)
    domain_mode_hints: Dict[str, str] = field(default_factory=dict)

    deltas: List[PolicyDelta] = field(default_factory=list)
    created_at_ms: int = field(default_factory=_now_ms)
    updated_at_ms: int = field(default_factory=_now_ms)

    MAX_DELTAS = 500

    def apply_delta(self, delta: PolicyDelta) -> None:
        self.deltas.append(delta)
        if len(self.deltas) > self.MAX_DELTAS:
            self.deltas = self.deltas[-self.MAX_DELTAS:]
        self.version += 1
        self.updated_at_ms = _now_ms()

    def rollback_to(self, target_version: int) -> List[PolicyDelta]:
        """Return deltas that would need to be reversed to reach target_version."""
        return [d for d in reversed(self.deltas)
                if d.timestamp_ms > 0 and self.version > target_version]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "version": self.version,
            "user_id": self.user_id,
            "default_mode": self.default_mode.value,
            "clarification_threshold": self.clarification_threshold,
            "evidence_retrieval_threshold": self.evidence_retrieval_threshold,
            "critique_strictness": self.critique_strictness,
            "revision_budget": self.revision_budget,
            "verbosity_preference": self.verbosity_preference,
            "decomposition_preference": self.decomposition_preference,
            "proactive_clarification": self.proactive_clarification,
            "routing_overrides": self.routing_overrides,
            "domain_mode_hints": self.domain_mode_hints,
            "deltas": [d.to_dict() for d in self.deltas],
            "created_at_ms": self.created_at_ms,
            "updated_at_ms": self.updated_at_ms,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> StrategyPolicySnapshot:
        snap = cls(
            snapshot_id=d.get("snapshot_id", _uid("snap-")),
            version=d.get("version", 0),
            user_id=d.get("user_id", ""),
            default_mode=ProcessingMode(
                d.get("default_mode", "deterministic")),
            clarification_threshold=d.get("clarification_threshold", 0.40),
            evidence_retrieval_threshold=d.get(
                "evidence_retrieval_threshold", 0.55),
            critique_strictness=d.get("critique_strictness", 0.60),
            revision_budget=d.get("revision_budget", 2),
            verbosity_preference=d.get("verbosity_preference", 0.50),
            decomposition_preference=d.get("decomposition_preference", 0.50),
            proactive_clarification=d.get("proactive_clarification", True),
            routing_overrides=d.get("routing_overrides", {}),
            domain_mode_hints=d.get("domain_mode_hints", {}),
            created_at_ms=d.get("created_at_ms", 0),
            updated_at_ms=d.get("updated_at_ms", 0),
        )
        for dd in d.get("deltas", []):
            snap.deltas.append(PolicyDelta(
                field_changed=dd["field_changed"],
                old_value=dd["old_value"],
                new_value=dd["new_value"],
                lesson_id=dd.get("lesson_id", ""),
                reason=dd.get("reason", ""),
                safety_class=SafetyClass(
                    dd.get("safety_class", "auto_adaptive")),
                timestamp_ms=dd.get("timestamp_ms", 0),
            ))
        return snap
