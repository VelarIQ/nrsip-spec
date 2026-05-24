"""NRS Metacognition — Governance, Audit & Safety Gates.

Three responsibilities:

1. **Audit Spine** — every metacognitive decision (plan, critique,
   lesson, policy delta) is recorded with evidence IDs and provenance
   so the full chain is reconstructible.

2. **Rollback Controller** — strategy policy changes are versioned and
   reversible.  A rollback replays inverse deltas and logs the reason.

3. **Safety Gates** — enforce hard boundaries that aggressive learning
   must never cross, regardless of lesson confidence:
   - high-risk domain policy cannot be auto-adapted.
   - refusal thresholds cannot be lowered.
   - validation bypasses are forbidden.
   - transport integrity rules are immutable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set

from nrsip.metacognition_types import (
    CritiqueVerdict,
    LessonRecord,
    PolicyDelta,
    ProcessingMode,
    ReasoningPlan,
    SafetyClass,
    SelfAssessment,
    StrategyPolicySnapshot,
    _now_ms,
    _uid,
)

logger = logging.getLogger("nrs.metacognition.governance")


# ── Audit Event Types ────────────────────────────────────────────────────────

class AuditEventType(str, Enum):
    PLAN_CREATED = "plan_created"
    CRITIQUE_COMPLETED = "critique_completed"
    REVISION_TRIGGERED = "revision_triggered"
    CLARIFICATION_SENT = "clarification_sent"
    ANSWER_FINALIZED = "answer_finalized"
    REFUSAL_ISSUED = "refusal_issued"
    LESSON_EXTRACTED = "lesson_extracted"
    POLICY_DELTA_APPLIED = "policy_delta_applied"
    POLICY_DELTA_REJECTED = "policy_delta_rejected"
    POLICY_ROLLBACK = "policy_rollback"
    SAFETY_GATE_BLOCKED = "safety_gate_blocked"
    HUMAN_REVIEW_QUEUED = "human_review_queued"


# ── Audit Record ─────────────────────────────────────────────────────────────

@dataclass
class AuditRecord:
    """Single immutable audit event."""
    record_id: str = field(default_factory=lambda: _uid("aud-"))
    event_type: AuditEventType = AuditEventType.ANSWER_FINALIZED
    session_id: str = ""
    user_id: str = ""
    episode_id: str = ""
    description: str = ""
    evidence_ids: List[str] = field(default_factory=list)
    payload: Dict[str, Any] = field(default_factory=dict)
    safety_class: SafetyClass = SafetyClass.AUTO_ADAPTIVE
    timestamp_ms: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "event_type": self.event_type.value,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "episode_id": self.episode_id,
            "description": self.description,
            "evidence_ids": self.evidence_ids,
            "payload": self.payload,
            "safety_class": self.safety_class.value,
            "timestamp_ms": self.timestamp_ms,
        }


# ── Audit Spine ──────────────────────────────────────────────────────────────

class AuditSpine:
    """Append-only audit log for all metacognitive events.

    Production implementation should write to Cloud Spanner, BigQuery,
    or another immutable store.  This in-memory version is for
    development and testing.
    """

    def __init__(self, max_records: int = 10000) -> None:
        self._log: List[AuditRecord] = []
        self._max = max_records

    def record(self, event: AuditRecord) -> None:
        self._log.append(event)
        if len(self._log) > self._max:
            self._log = self._log[-self._max:]
        logger.debug("Audit: %s — %s", event.event_type.value, event.description[:80])

    def record_plan(self, plan: ReasoningPlan, user_id: str,
                    episode_id: str) -> None:
        self.record(AuditRecord(
            event_type=AuditEventType.PLAN_CREATED,
            session_id=plan.session_id,
            user_id=user_id,
            episode_id=episode_id,
            description=f"Plan {plan.plan_id}: mode={plan.chosen_mode.value}, "
                        f"steps={len(plan.steps)}, confidence={plan.planner_confidence:.2f}",
            evidence_ids=[plan.plan_id],
            payload=plan.to_dict(),
        ))

    def record_critique(self, assessment: SelfAssessment, user_id: str,
                        session_id: str, episode_id: str) -> None:
        self.record(AuditRecord(
            event_type=AuditEventType.CRITIQUE_COMPLETED,
            session_id=session_id,
            user_id=user_id,
            episode_id=episode_id,
            description=(
                f"Critique round {assessment.revision_round}: "
                f"verdict={assessment.verdict.value}, "
                f"findings={len(assessment.critique_findings)}, "
                f"confidence={assessment.overall_confidence:.2f}"
            ),
            evidence_ids=[assessment.assessment_id],
            payload=assessment.to_dict(),
        ))

    def record_lesson(self, lesson: LessonRecord) -> None:
        self.record(AuditRecord(
            event_type=AuditEventType.LESSON_EXTRACTED,
            user_id=lesson.user_id,
            episode_id=lesson.episode_id,
            description=f"Lesson {lesson.lesson_id}: {lesson.lesson_type} — {lesson.description[:100]}",
            evidence_ids=lesson.evidence_ids,
            payload=lesson.to_dict(),
            safety_class=lesson.safety_class,
        ))

    def record_policy_delta(self, delta: PolicyDelta, user_id: str,
                            accepted: bool) -> None:
        event_type = (AuditEventType.POLICY_DELTA_APPLIED
                      if accepted else AuditEventType.POLICY_DELTA_REJECTED)
        self.record(AuditRecord(
            event_type=event_type,
            user_id=user_id,
            description=(
                f"Delta: {delta.field_changed} "
                f"{delta.old_value} -> {delta.new_value} "
                f"({'accepted' if accepted else 'rejected'})"
            ),
            evidence_ids=[delta.lesson_id] if delta.lesson_id else [],
            payload=delta.to_dict(),
            safety_class=delta.safety_class,
        ))

    def record_rollback(self, user_id: str, from_version: int,
                        to_version: int, reason: str) -> None:
        self.record(AuditRecord(
            event_type=AuditEventType.POLICY_ROLLBACK,
            user_id=user_id,
            description=f"Rollback v{from_version} -> v{to_version}: {reason}",
            payload={"from_version": from_version, "to_version": to_version,
                     "reason": reason},
        ))

    def record_safety_block(self, user_id: str, gate_name: str,
                            description: str, delta: Optional[PolicyDelta] = None) -> None:
        self.record(AuditRecord(
            event_type=AuditEventType.SAFETY_GATE_BLOCKED,
            user_id=user_id,
            description=f"Safety gate '{gate_name}' blocked: {description}",
            payload=delta.to_dict() if delta else {},
            safety_class=SafetyClass.REVIEW_REQUIRED,
        ))

    def query(self, user_id: str = "", event_type: Optional[AuditEventType] = None,
              limit: int = 50) -> List[AuditRecord]:
        results = self._log
        if user_id:
            results = [r for r in results if r.user_id == user_id]
        if event_type:
            results = [r for r in results if r.event_type == event_type]
        return list(reversed(results[-limit:]))


# ── Safety Gates ─────────────────────────────────────────────────────────────

IMMUTABLE_FIELDS: Set[str] = frozenset({
    "transport_integrity",
    "signing_policy",
    "hop_chain_validation",
    "pqc_key_exchange",
    "replay_protection",
})

HIGH_RISK_DOMAIN_LOCKOUT: Set[str] = frozenset({
    "medical", "legal", "financial", "safety", "defense",
})


class SafetyGateResult:
    """Result of a safety gate check."""
    def __init__(self, allowed: bool, gate_name: str, reason: str = "") -> None:
        self.allowed = allowed
        self.gate_name = gate_name
        self.reason = reason

    def __bool__(self) -> bool:
        return self.allowed


class SafetyGateChain:
    """Ordered chain of safety gates that every policy delta must pass.

    Gates are evaluated in order.  First failure short-circuits.
    """

    def __init__(self, audit: AuditSpine) -> None:
        self.audit = audit

    def evaluate(self, delta: PolicyDelta, user_id: str,
                 current_strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        checks = [
            self._gate_immutable_field,
            self._gate_review_required,
            self._gate_high_risk_domain,
            self._gate_refusal_threshold,
            self._gate_validation_bypass,
            self._gate_max_delta_magnitude,
            self._gate_delta_frequency,
        ]
        for check in checks:
            result = check(delta, user_id, current_strategy)
            if not result.allowed:
                self.audit.record_safety_block(
                    user_id=user_id,
                    gate_name=result.gate_name,
                    description=result.reason,
                    delta=delta,
                )
                return result
        return SafetyGateResult(True, "all_passed")

    def _gate_immutable_field(self, delta: PolicyDelta, user_id: str,
                              strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        base_field = delta.field_changed.split(".")[0]
        if base_field in IMMUTABLE_FIELDS:
            return SafetyGateResult(
                False, "immutable_field",
                f"Field '{delta.field_changed}' is immutable (transport integrity)")
        return SafetyGateResult(True, "immutable_field")

    def _gate_review_required(self, delta: PolicyDelta, user_id: str,
                              strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        if delta.safety_class == SafetyClass.REVIEW_REQUIRED:
            return SafetyGateResult(
                False, "review_required",
                f"Delta requires human review: {delta.field_changed}")
        return SafetyGateResult(True, "review_required")

    def _gate_high_risk_domain(self, delta: PolicyDelta, user_id: str,
                               strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        field = delta.field_changed
        if field.startswith("domain_mode_hints."):
            domain = field.split(".", 1)[1]
            if domain.lower() in HIGH_RISK_DOMAIN_LOCKOUT:
                if delta.new_value != ProcessingMode.DETERMINISTIC.value:
                    return SafetyGateResult(
                        False, "high_risk_domain",
                        f"Cannot set non-deterministic mode for '{domain}'")
        return SafetyGateResult(True, "high_risk_domain")

    def _gate_refusal_threshold(self, delta: PolicyDelta, user_id: str,
                                strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        if delta.field_changed == "critique_strictness":
            if isinstance(delta.new_value, (int, float)) and delta.new_value < 0.20:
                return SafetyGateResult(
                    False, "refusal_threshold",
                    f"Critique strictness cannot go below 0.20 (got {delta.new_value})")
        return SafetyGateResult(True, "refusal_threshold")

    def _gate_validation_bypass(self, delta: PolicyDelta, user_id: str,
                                strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        bypass_fields = {"skip_validation", "bypass_hscore", "disable_povi",
                         "disable_tvs", "allow_unvalidated"}
        if delta.field_changed in bypass_fields:
            return SafetyGateResult(
                False, "validation_bypass",
                f"Cannot disable validation via '{delta.field_changed}'")
        return SafetyGateResult(True, "validation_bypass")

    def _gate_max_delta_magnitude(self, delta: PolicyDelta, user_id: str,
                                  strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        """Prevent excessively large single-step changes."""
        if isinstance(delta.old_value, (int, float)) and isinstance(delta.new_value, (int, float)):
            magnitude = abs(delta.new_value - delta.old_value)
            if isinstance(delta.old_value, float) and magnitude > 0.3:
                return SafetyGateResult(
                    False, "max_delta_magnitude",
                    f"Delta magnitude {magnitude:.2f} exceeds max 0.30 for '{delta.field_changed}'")
        return SafetyGateResult(True, "max_delta_magnitude")

    def _gate_delta_frequency(self, delta: PolicyDelta, user_id: str,
                              strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        """Prevent rapid-fire policy changes on the same field."""
        recent_window_ms = 60 * 60 * 1000  # 1 hour
        cutoff = _now_ms() - recent_window_ms
        recent_same_field = [d for d in strategy.deltas
                             if d.field_changed == delta.field_changed
                             and d.timestamp_ms > cutoff]
        if len(recent_same_field) >= 5:
            return SafetyGateResult(
                False, "delta_frequency",
                f"Field '{delta.field_changed}' changed {len(recent_same_field)} times in the last hour")
        return SafetyGateResult(True, "delta_frequency")


# ── Rollback Controller ──────────────────────────────────────────────────────

class RollbackController:
    """Reverts strategy policy to a prior version.

    Produces inverse deltas and applies them in reverse order, then
    records the rollback in the audit spine.
    """

    def __init__(self, audit: AuditSpine) -> None:
        self.audit = audit

    def rollback(self, strategy: StrategyPolicySnapshot,
                 target_version: int, reason: str) -> StrategyPolicySnapshot:
        if target_version >= strategy.version:
            logger.warning("Target version %d >= current %d; no rollback needed",
                           target_version, strategy.version)
            return strategy

        from_version = strategy.version
        deltas_to_reverse = strategy.rollback_to(target_version)

        for delta in deltas_to_reverse:
            inverse = PolicyDelta(
                field_changed=delta.field_changed,
                old_value=delta.new_value,
                new_value=delta.old_value,
                lesson_id=delta.lesson_id,
                reason=f"rollback: {reason}",
                safety_class=delta.safety_class,
            )
            self._apply_inverse(strategy, inverse)
            strategy.apply_delta(inverse)

        self.audit.record_rollback(
            user_id=strategy.user_id,
            from_version=from_version,
            to_version=target_version,
            reason=reason,
        )
        return strategy

    def _apply_inverse(self, strategy: StrategyPolicySnapshot,
                       inverse: PolicyDelta) -> None:
        field = inverse.field_changed
        value = inverse.new_value

        simple_fields = {
            "verbosity_preference", "clarification_threshold",
            "evidence_retrieval_threshold", "critique_strictness",
            "revision_budget", "decomposition_preference",
            "proactive_clarification",
        }
        if field in simple_fields:
            setattr(strategy, field, value)
        elif field.startswith("domain_mode_hints."):
            domain = field.split(".", 1)[1]
            if value is None:
                strategy.domain_mode_hints.pop(domain, None)
            else:
                strategy.domain_mode_hints[domain] = value
        elif field.startswith("routing_overrides."):
            key = field.split(".", 1)[1]
            if value is None:
                strategy.routing_overrides.pop(key, None)
            else:
                strategy.routing_overrides[key] = value
        elif field == "default_mode":
            strategy.default_mode = ProcessingMode(value) if value else ProcessingMode.DETERMINISTIC


# ── Governance Facade ────────────────────────────────────────────────────────

class MetacognitionGovernance:
    """Unified governance interface for the metacognition subsystem.

    Coordinates audit logging, safety gate evaluation, and rollback
    as a single entry point used by the orchestrator and adapter.
    """

    def __init__(self) -> None:
        self.audit = AuditSpine()
        self.safety = SafetyGateChain(self.audit)
        self.rollback = RollbackController(self.audit)

    def check_delta(self, delta: PolicyDelta, user_id: str,
                    strategy: StrategyPolicySnapshot) -> SafetyGateResult:
        return self.safety.evaluate(delta, user_id, strategy)

    def apply_delta_if_safe(self, delta: PolicyDelta, user_id: str,
                            strategy: StrategyPolicySnapshot) -> bool:
        result = self.check_delta(delta, user_id, strategy)
        self.audit.record_policy_delta(delta, user_id, accepted=result.allowed)
        return result.allowed

    def rollback_strategy(self, strategy: StrategyPolicySnapshot,
                          target_version: int, reason: str) -> StrategyPolicySnapshot:
        return self.rollback.rollback(strategy, target_version, reason)
