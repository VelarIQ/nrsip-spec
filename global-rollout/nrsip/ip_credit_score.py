"""NRSIP IP Credit Score: the AI credit report.

Real-time 0.0–5.0 reliability score for every entity on the NRSIP network.
Determines access level, routing priority, and trust tier.

Score = weighted combination of 5 factors:
  - Response Quality  (25%) — PRISM T0–T4 validation scores
  - Incident Rate     (25%) — hallucinations, complaints, blocks, bans, security incidents
  - Interaction Count (20%) — volume of validated interactions proves reliability
  - Node Liveness     (20%) — continuous uptime, time-builds-trust
  - Verification Level(10%) — KYC bonus: Verified > Pseudonymous > Anonymous

6 Tiers:
  UNTRUSTED  (0.0–1.0)  — severely restricted or suspended
  LOW        (1.0–2.0)  — basic queries only
  DEVELOPING (2.0–3.0)  — earning trust
  ESTABLISHED(3.0–4.0)  — standard access
  TRUSTED    (4.0–4.5)  — priority routing + full access
  EXEMPLARY  (4.5–5.0)  — can endorse other entities

Capability Unlocks:
  >= 0.5  Basic queries only
  >= 1.5  Standard access (alive >= 7d)
  >= 2.5  Domain-specific queries (alive >= 30d)
  >= 3.0  Cross-provider trust (alive >= 60d)
  >= 4.0  Priority routing + full access
  >= 4.5  Can endorse other entities
  <  1.0  Network suspension
  <  0.5  Complete ban

Patent-covered: IP Credit Report, reputation scoring, tiered identity,
capability unlock thresholds, PRISM-fed response quality scoring.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol

logger = logging.getLogger("nrsip.credit")


# ─── Tier Definitions ───────────────────────────────────────────────

class CreditTier(str, Enum):
    UNTRUSTED = "UNTRUSTED"
    LOW = "LOW"
    DEVELOPING = "DEVELOPING"
    ESTABLISHED = "ESTABLISHED"
    TRUSTED = "TRUSTED"
    EXEMPLARY = "EXEMPLARY"


TIER_THRESHOLDS = [
    (0.0, 1.0, CreditTier.UNTRUSTED),
    (1.0, 2.0, CreditTier.LOW),
    (2.0, 3.0, CreditTier.DEVELOPING),
    (3.0, 4.0, CreditTier.ESTABLISHED),
    (4.0, 4.5, CreditTier.TRUSTED),
    (4.5, 5.0, CreditTier.EXEMPLARY),
]


def tier_for_score(score: float) -> CreditTier:
    clamped = max(0.0, min(5.0, score))
    for low, high, tier in TIER_THRESHOLDS:
        if low <= clamped < high:
            return tier
    return CreditTier.EXEMPLARY if clamped >= 4.5 else CreditTier.UNTRUSTED


# ─── Entity Types ────────────────────────────────────────────────────

class EntityType(str, Enum):
    NRS_INSTANCE = "nrs_instance"
    USER = "user"
    APPLICATION = "application"
    SERVICE = "service"


class TrustLevel(str, Enum):
    ANONYMOUS = "ANONYMOUS"
    AUTHENTICATED = "AUTHENTICATED"
    ATTESTED = "ATTESTED"


# ─── Verification Level Factor ───────────────────────────────────────

VERIFICATION_SCORES = {
    TrustLevel.ANONYMOUS: 0.2,
    TrustLevel.AUTHENTICATED: 0.6,
    TrustLevel.ATTESTED: 1.0,
}


# ─── Factor Weights (from patent/docs) ──────────────────────────────

WEIGHT_RESPONSE_QUALITY = 0.25
WEIGHT_INCIDENT_RATE = 0.25
WEIGHT_INTERACTION_COUNT = 0.20
WEIGHT_NODE_LIVENESS = 0.20
WEIGHT_VERIFICATION_LEVEL = 0.10


# ─── Capability Unlocks ─────────────────────────────────────────────

@dataclass(frozen=True)
class CapabilityRequirement:
    min_score: float
    min_alive_days: int = 0
    description: str = ""


CAPABILITIES = {
    "basic_queries": CapabilityRequirement(0.5, 0, "Basic queries only"),
    "standard_access": CapabilityRequirement(1.5, 7, "Standard access"),
    "domain_specific": CapabilityRequirement(2.5, 30, "Domain-specific queries"),
    "cross_provider": CapabilityRequirement(3.0, 60, "Cross-provider trust"),
    "priority_routing": CapabilityRequirement(4.0, 0, "Priority routing + full access"),
    "endorse_entities": CapabilityRequirement(4.5, 0, "Can endorse other entities"),
}

SUSPENSION_THRESHOLD = 1.0
BAN_THRESHOLD = 0.5


# ─── Incident Types ─────────────────────────────────────────────────

class IncidentType(str, Enum):
    HALLUCINATION = "hallucination"
    COMPLAINT = "complaint"
    BLOCK = "block"
    BAN = "ban"
    SECURITY = "security"
    ATTESTATION_FAILURE = "attestation_failure"


INCIDENT_SEVERITY = {
    IncidentType.HALLUCINATION: 1.0,
    IncidentType.COMPLAINT: 0.5,
    IncidentType.BLOCK: 2.0,
    IncidentType.BAN: 5.0,
    IncidentType.SECURITY: 3.0,
    IncidentType.ATTESTATION_FAILURE: 4.0,
}


# ─── Raw Factor Scores ──────────────────────────────────────────────

@dataclass
class FactorScores:
    """Normalized 0.0–1.0 factor scores before weighting."""
    response_quality: float = 0.0
    incident_rate: float = 1.0  # 1.0 = no incidents (inverted: lower incidents = higher score)
    interaction_count: float = 0.0
    node_liveness: float = 0.0
    verification_level: float = 0.0


# ─── Interaction Record ─────────────────────────────────────────────

@dataclass
class InteractionRecord:
    """Single validated interaction outcome."""
    timestamp_ms: int
    prism_tier: str  # T0, T1, T2, T3, T4
    h_score: float
    validated: bool
    domain: str = ""
    processing_mode: str = ""


# ─── Incident Record ────────────────────────────────────────────────

@dataclass
class IncidentRecord:
    """Single incident against an entity."""
    timestamp_ms: int
    incident_type: IncidentType
    severity: float = 0.0
    description: str = ""
    resolved: bool = False

    def __post_init__(self):
        if self.severity == 0.0:
            self.severity = INCIDENT_SEVERITY.get(self.incident_type, 1.0)


# ─── Credit Ledger (per-entity state) ───────────────────────────────

@dataclass
class CreditLedger:
    """Full state for an entity's IP Credit Score computation."""
    entity_id: str
    entity_type: EntityType
    nrsip_address: str = ""
    trust_level: TrustLevel = TrustLevel.ANONYMOUS

    enrolled_at_ms: int = 0
    last_seen_ms: int = 0
    uptime_pct: float = 0.0

    total_interactions: int = 0
    validated_interactions: int = 0
    positive_feedback_count: int = 0

    prism_score_sum: float = 0.0
    prism_score_count: int = 0

    incidents: List[IncidentRecord] = field(default_factory=list)
    domain_certifications: List[str] = field(default_factory=list)

    current_score: float = 0.0
    current_tier: CreditTier = CreditTier.UNTRUSTED
    factor_scores: FactorScores = field(default_factory=FactorScores)

    suspended: bool = False
    banned: bool = False

    score_history: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def alive_days(self) -> float:
        if self.enrolled_at_ms <= 0:
            return 0.0
        now_ms = int(time.time() * 1000)
        return (now_ms - self.enrolled_at_ms) / 86_400_000

    @property
    def positive_feedback_pct(self) -> float:
        if self.total_interactions == 0:
            return 0.0
        return (self.positive_feedback_count / self.total_interactions) * 100

    @property
    def unresolved_incidents(self) -> int:
        return sum(1 for inc in self.incidents if not inc.resolved)

    @property
    def weighted_incident_severity(self) -> float:
        return sum(inc.severity for inc in self.incidents if not inc.resolved)


# ─── Score Computation Engine ────────────────────────────────────────

class IPCreditScoreEngine:
    """Computes the IP Credit Score for NRSIP entities.

    The score is a weighted combination of 5 factors, each normalized to 0.0–1.0,
    then scaled to the 0.0–5.0 range.

    Factor 1: Response Quality (25%)
      - Average PRISM T0–T4 validation score across all interactions.
      - h_score average for validated queries.
      - New entities start at 0.0 and build up.

    Factor 2: Incident Rate (25%)
      - Inverted: fewer incidents = higher score.
      - Weighted by severity: bans >> security >> blocks >> hallucinations >> complaints.
      - Decays toward 0 as incidents accumulate relative to interaction volume.

    Factor 3: Interaction Count (20%)
      - Logarithmic scale: volume proves reliability.
      - Saturates around 10,000 interactions (score = 1.0).

    Factor 4: Node Liveness (20%)
      - Combination of alive_days and uptime_pct.
      - Time builds trust: 90+ days with 99%+ uptime = 1.0.

    Factor 5: Verification Level (10%)
      - Anonymous = 0.2, Authenticated = 0.6, Attested = 1.0.
    """

    INTERACTION_SATURATION = 10_000
    LIVENESS_FULL_DAYS = 90
    INCIDENT_DECAY_BASE = 5.0

    def compute_response_quality(self, ledger: CreditLedger) -> float:
        if ledger.prism_score_count == 0:
            return 0.0
        avg_prism = ledger.prism_score_sum / ledger.prism_score_count
        validation_ratio = (
            ledger.validated_interactions / ledger.total_interactions
            if ledger.total_interactions > 0 else 0.0
        )
        return min(1.0, (avg_prism * 0.7 + validation_ratio * 0.3))

    def compute_incident_rate(self, ledger: CreditLedger) -> float:
        if ledger.total_interactions == 0:
            return 1.0 if not ledger.incidents else 0.0
        severity = ledger.weighted_incident_severity
        ratio = severity / max(ledger.total_interactions, 1)
        score = math.exp(-self.INCIDENT_DECAY_BASE * ratio)
        return max(0.0, min(1.0, score))

    def compute_interaction_count(self, ledger: CreditLedger) -> float:
        if ledger.total_interactions <= 0:
            return 0.0
        normalized = math.log1p(ledger.total_interactions) / math.log1p(self.INTERACTION_SATURATION)
        return max(0.0, min(1.0, normalized))

    def compute_node_liveness(self, ledger: CreditLedger) -> float:
        days = ledger.alive_days
        uptime = ledger.uptime_pct / 100.0 if ledger.uptime_pct > 1.0 else ledger.uptime_pct

        days_score = min(1.0, days / self.LIVENESS_FULL_DAYS)
        uptime_score = min(1.0, max(0.0, (uptime - 0.9) / 0.1)) if uptime >= 0.9 else uptime
        return days_score * 0.5 + uptime_score * 0.5

    def compute_verification_level(self, ledger: CreditLedger) -> float:
        return VERIFICATION_SCORES.get(ledger.trust_level, 0.2)

    def compute(self, ledger: CreditLedger) -> float:
        """Compute the full IP Credit Score and update the ledger."""
        f1 = self.compute_response_quality(ledger)
        f2 = self.compute_incident_rate(ledger)
        f3 = self.compute_interaction_count(ledger)
        f4 = self.compute_node_liveness(ledger)
        f5 = self.compute_verification_level(ledger)

        ledger.factor_scores = FactorScores(
            response_quality=f1,
            incident_rate=f2,
            interaction_count=f3,
            node_liveness=f4,
            verification_level=f5,
        )

        weighted = (
            f1 * WEIGHT_RESPONSE_QUALITY
            + f2 * WEIGHT_INCIDENT_RATE
            + f3 * WEIGHT_INTERACTION_COUNT
            + f4 * WEIGHT_NODE_LIVENESS
            + f5 * WEIGHT_VERIFICATION_LEVEL
        )

        score = max(0.0, min(5.0, weighted * 5.0))

        ledger.current_score = round(score, 4)
        ledger.current_tier = tier_for_score(score)
        ledger.suspended = score < SUSPENSION_THRESHOLD
        ledger.banned = score < BAN_THRESHOLD

        ledger.score_history.append({
            "timestamp_ms": int(time.time() * 1000),
            "score": ledger.current_score,
            "tier": ledger.current_tier.value,
            "factors": {
                "response_quality": round(f1, 4),
                "incident_rate": round(f2, 4),
                "interaction_count": round(f3, 4),
                "node_liveness": round(f4, 4),
                "verification_level": round(f5, 4),
            },
        })

        return ledger.current_score

    def record_interaction(self, ledger: CreditLedger, interaction: InteractionRecord) -> float:
        """Record a validated interaction and recompute the score."""
        ledger.total_interactions += 1
        if interaction.validated:
            ledger.validated_interactions += 1
            ledger.positive_feedback_count += 1
        ledger.prism_score_sum += interaction.h_score
        ledger.prism_score_count += 1
        ledger.last_seen_ms = interaction.timestamp_ms
        return self.compute(ledger)

    def record_incident(self, ledger: CreditLedger, incident: IncidentRecord) -> float:
        """Record an incident and recompute the score."""
        ledger.incidents.append(incident)
        return self.compute(ledger)

    def resolve_incident(self, ledger: CreditLedger, index: int) -> float:
        """Mark an incident as resolved and recompute."""
        if 0 <= index < len(ledger.incidents):
            ledger.incidents[index].resolved = True
        return self.compute(ledger)

    def update_liveness(self, ledger: CreditLedger, uptime_pct: float) -> float:
        """Update liveness metrics and recompute."""
        ledger.uptime_pct = uptime_pct
        ledger.last_seen_ms = int(time.time() * 1000)
        return self.compute(ledger)

    def set_trust_level(self, ledger: CreditLedger, level: TrustLevel) -> float:
        """Update verification level and recompute."""
        ledger.trust_level = level
        return self.compute(ledger)

    def add_domain_certification(self, ledger: CreditLedger, domain: str) -> None:
        if domain not in ledger.domain_certifications:
            ledger.domain_certifications.append(domain)


# ─── Capability Enforcement ──────────────────────────────────────────

class CapabilityEnforcer:
    """Determines what capabilities an entity has unlocked based on its credit score."""

    def unlocked_capabilities(self, ledger: CreditLedger) -> Dict[str, bool]:
        result = {}
        for cap_name, req in CAPABILITIES.items():
            meets_score = ledger.current_score >= req.min_score
            meets_age = ledger.alive_days >= req.min_alive_days
            result[cap_name] = meets_score and meets_age
        return result

    def can(self, ledger: CreditLedger, capability: str) -> bool:
        req = CAPABILITIES.get(capability)
        if req is None:
            return False
        if ledger.banned:
            return False
        if ledger.suspended and capability != "basic_queries":
            return False
        return ledger.current_score >= req.min_score and ledger.alive_days >= req.min_alive_days

    def enforcement_decision(self, ledger: CreditLedger, requested_capability: str) -> Dict[str, Any]:
        """Full enforcement decision with evidence for audit trail."""
        req = CAPABILITIES.get(requested_capability)
        if req is None:
            return {
                "allowed": False,
                "reason": f"unknown capability: {requested_capability}",
                "entity_id": ledger.entity_id,
            }

        allowed = self.can(ledger, requested_capability)
        reason = ""
        if ledger.banned:
            reason = f"entity banned (score {ledger.current_score} < {BAN_THRESHOLD})"
        elif ledger.suspended and requested_capability != "basic_queries":
            reason = f"entity suspended (score {ledger.current_score} < {SUSPENSION_THRESHOLD})"
        elif ledger.current_score < req.min_score:
            reason = f"score {ledger.current_score} below required {req.min_score}"
        elif ledger.alive_days < req.min_alive_days:
            reason = f"alive {ledger.alive_days:.0f}d below required {req.min_alive_days}d"

        return {
            "allowed": allowed,
            "capability": requested_capability,
            "entity_id": ledger.entity_id,
            "entity_score": ledger.current_score,
            "entity_tier": ledger.current_tier.value,
            "required_score": req.min_score,
            "required_alive_days": req.min_alive_days,
            "actual_alive_days": round(ledger.alive_days, 1),
            "reason": reason,
            "suspended": ledger.suspended,
            "banned": ledger.banned,
        }


# ─── Credit Report (the full "IP Credit Report") ────────────────────

@dataclass
class IPCreditReport:
    """The full IP Credit Report for an entity — the AI credit score."""
    entity: str
    entity_type: str
    nrsip_address: str
    reliability_score: float
    tier: str
    alive_days: float
    uptime_pct: float
    total_interactions: int
    positive_feedback_pct: float
    incidents: int
    unresolved_incidents: int
    domain_certifications: List[str]
    cross_provider_enabled: bool
    priority_routing: bool
    can_endorse: bool
    suspended: bool
    banned: bool
    trust_level: str
    factor_breakdown: Dict[str, float]
    unlocked_capabilities: Dict[str, bool]
    score_history_length: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity": self.entity,
            "type": self.entity_type,
            "nrsip_address": self.nrsip_address,
            "reliability_score": self.reliability_score,
            "tier": self.tier,
            "alive_days": round(self.alive_days, 1),
            "uptime_pct": round(self.uptime_pct, 2),
            "total_interactions": self.total_interactions,
            "positive_feedback_pct": round(self.positive_feedback_pct, 1),
            "incidents": self.incidents,
            "unresolved_incidents": self.unresolved_incidents,
            "domain_certifications": self.domain_certifications,
            "cross_provider_enabled": self.cross_provider_enabled,
            "priority_routing": self.priority_routing,
            "can_endorse": self.can_endorse,
            "suspended": self.suspended,
            "banned": self.banned,
            "trust_level": self.trust_level,
            "factor_breakdown": {
                "response_quality_25pct": round(self.factor_breakdown.get("response_quality", 0), 4),
                "incident_rate_25pct": round(self.factor_breakdown.get("incident_rate", 0), 4),
                "interaction_count_20pct": round(self.factor_breakdown.get("interaction_count", 0), 4),
                "node_liveness_20pct": round(self.factor_breakdown.get("node_liveness", 0), 4),
                "verification_level_10pct": round(self.factor_breakdown.get("verification_level", 0), 4),
            },
            "unlocked_capabilities": self.unlocked_capabilities,
        }


def generate_credit_report(ledger: CreditLedger) -> IPCreditReport:
    """Generate the full IP Credit Report from a ledger."""
    enforcer = CapabilityEnforcer()
    caps = enforcer.unlocked_capabilities(ledger)

    return IPCreditReport(
        entity=ledger.entity_id,
        entity_type=ledger.entity_type.value,
        nrsip_address=ledger.nrsip_address,
        reliability_score=ledger.current_score,
        tier=ledger.current_tier.value,
        alive_days=ledger.alive_days,
        uptime_pct=ledger.uptime_pct,
        total_interactions=ledger.total_interactions,
        positive_feedback_pct=ledger.positive_feedback_pct,
        incidents=len(ledger.incidents),
        unresolved_incidents=ledger.unresolved_incidents,
        domain_certifications=list(ledger.domain_certifications),
        cross_provider_enabled=caps.get("cross_provider", False),
        priority_routing=caps.get("priority_routing", False),
        can_endorse=caps.get("endorse_entities", False),
        suspended=ledger.suspended,
        banned=ledger.banned,
        trust_level=ledger.trust_level.value,
        factor_breakdown={
            "response_quality": ledger.factor_scores.response_quality,
            "incident_rate": ledger.factor_scores.incident_rate,
            "interaction_count": ledger.factor_scores.interaction_count,
            "node_liveness": ledger.factor_scores.node_liveness,
            "verification_level": ledger.factor_scores.verification_level,
        },
        unlocked_capabilities=caps,
        score_history_length=len(ledger.score_history),
    )
