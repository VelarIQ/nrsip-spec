"""NRS Reasoning — Knowledge Provenance Chain.

Every claim the system makes has:
  - Source (where the knowledge came from)
  - Derivation path (how it was inferred)
  - Confidence (Bayesian posterior)
  - Staleness indicator (when was this last confirmed?)
  - Alternative viewpoints (what else could be true?)
  - Evidence count (how many sources support/contradict)

Full epistemic accountability.  LLMs cannot provide this because
they have no explicit knowledge representation to trace.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType
from .reasoning_bayesian import GraphConfidenceManager, BayesianUpdater


# ── Provenance Record ────────────────────────────────────────────────────────

@dataclass
class ProvenanceRecord:
    """Complete provenance for a single claim."""
    claim: str
    edge_id: str
    source_type: str
    source_detail: str
    derivation_path: List[str]
    confidence: float
    confidence_label: str
    created_at: float
    last_accessed: float
    age_days: float
    is_stale: bool
    evidence_for: int
    evidence_against: int
    alternatives: List[Dict[str, Any]]
    domain: str

    def summary(self) -> str:
        parts = [
            f"Claim: {self.claim}",
            f"Source: {self.source_type} ({self.source_detail})",
            f"Confidence: {self.confidence:.0%} ({self.confidence_label})",
            f"Age: {self.age_days:.0f} days {'[STALE]' if self.is_stale else ''}",
            f"Evidence: {self.evidence_for} for, {self.evidence_against} against",
        ]
        if self.derivation_path:
            parts.append(f"Derived via: {' → '.join(self.derivation_path)}")
        if self.alternatives:
            alt_strs = [f"{a['claim']} ({a['confidence']:.0%})" for a in self.alternatives[:3]]
            parts.append(f"Alternatives: {'; '.join(alt_strs)}")
        return "\n".join(parts)


@dataclass
class ClaimAuditTrail:
    """Full audit trail for a response."""
    claims: List[ProvenanceRecord]
    total_claims: int
    grounded_claims: int
    speculative_claims: int
    stale_claims: int
    avg_confidence: float
    avg_age_days: float
    strongest_claim: Optional[ProvenanceRecord] = None
    weakest_claim: Optional[ProvenanceRecord] = None

    def summary(self) -> str:
        parts = [
            f"Claims: {self.total_claims} total, {self.grounded_claims} grounded, "
            f"{self.speculative_claims} speculative, {self.stale_claims} stale",
            f"Avg confidence: {self.avg_confidence:.0%}",
            f"Avg age: {self.avg_age_days:.0f} days",
        ]
        if self.strongest_claim:
            parts.append(f"Strongest: {self.strongest_claim.claim} "
                         f"({self.strongest_claim.confidence:.0%})")
        if self.weakest_claim:
            parts.append(f"Weakest: {self.weakest_claim.claim} "
                         f"({self.weakest_claim.confidence:.0%})")
        return "\n".join(parts)


# ── Staleness thresholds (seconds) ──────────────────────────────────────────

_STALENESS_THRESHOLDS: Dict[str, float] = {
    "knowledge_pack": 365 * 86400,
    "conversation": 1 * 86400,
    "derivation": 30 * 86400,
    "curiosity": 7 * 86400,
    "common_sense": 3650 * 86400,
    "user_correction": 90 * 86400,
}

_CONFIDENCE_LABELS = [
    (0.8, "established"),
    (0.6, "likely"),
    (0.4, "tentative"),
    (0.2, "uncertain"),
    (0.0, "speculative"),
]


def _confidence_label(conf: float) -> str:
    for threshold, label in _CONFIDENCE_LABELS:
        if conf >= threshold:
            return label
    return "speculative"


# ── Provenance Tracker ───────────────────────────────────────────────────────

class ProvenanceTracker:
    """Track and query the provenance of every piece of knowledge.

    This is what no LLM can do: for every claim it makes, the system
    can tell you exactly where it came from, how sure it is, how old
    the knowledge is, and what the alternatives are.
    """

    def __init__(self, graph: CausalGraph,
                 confidence_mgr: Optional[GraphConfidenceManager] = None) -> None:
        self._graph = graph
        self._confidence = confidence_mgr or GraphConfidenceManager(graph)

    def trace(self, subject: str, relation: RelationType,
              target: str) -> Optional[ProvenanceRecord]:
        subject = subject.lower().strip()
        target = target.lower().strip()

        edge = self._graph.get_edge(subject, relation, target)
        if not edge:
            return None

        now = time.time()
        age_seconds = now - edge.created_at
        age_days = age_seconds / 86400

        source_type = self._classify_source(edge)
        staleness_threshold = _STALENESS_THRESHOLDS.get(source_type, 365 * 86400)
        is_stale = age_seconds > staleness_threshold

        derivation = list(edge.provenance) if edge.provenance else []
        if edge.derived:
            derivation.insert(0, "derived")

        alternatives = self._find_alternatives(subject, relation, target)

        belief = self._confidence.get_belief(edge.edge_id)
        evidence_for = belief.supporting_evidence if belief else 0
        evidence_against = belief.contradicting_evidence if belief else 0
        conf = belief.posterior if belief and belief.evidence_count > 0 else edge.confidence

        return ProvenanceRecord(
            claim=f"{subject} {relation.value} {target}",
            edge_id=edge.edge_id,
            source_type=source_type,
            source_detail=edge.evidence[:100] if edge.evidence else "no detail",
            derivation_path=derivation,
            confidence=conf,
            confidence_label=_confidence_label(conf),
            created_at=edge.created_at,
            last_accessed=edge.last_accessed,
            age_days=age_days,
            is_stale=is_stale,
            evidence_for=evidence_for,
            evidence_against=evidence_against,
            alternatives=alternatives,
            domain=edge.domain,
        )

    def trace_concept(self, concept: str) -> List[ProvenanceRecord]:
        concept = concept.lower().strip()
        records: List[ProvenanceRecord] = []

        for edge in self._graph.outgoing(concept):
            record = self.trace(edge.source, edge.relation, edge.target)
            if record:
                records.append(record)

        for edge in self._graph.incoming(concept):
            record = self.trace(edge.source, edge.relation, edge.target)
            if record:
                records.append(record)

        records.sort(key=lambda r: r.confidence, reverse=True)
        return records

    def audit_response(self, claims: List[Tuple[str, str, str]]) -> ClaimAuditTrail:
        records: List[ProvenanceRecord] = []
        for subj, rel_str, obj in claims:
            try:
                rel = RelationType(rel_str)
            except ValueError:
                continue
            record = self.trace(subj, rel, obj)
            if record:
                records.append(record)

        grounded = sum(1 for r in records if r.confidence >= 0.5)
        speculative = sum(1 for r in records if r.confidence < 0.3)
        stale = sum(1 for r in records if r.is_stale)
        confs = [r.confidence for r in records] if records else [0.0]
        ages = [r.age_days for r in records] if records else [0.0]

        strongest = max(records, key=lambda r: r.confidence) if records else None
        weakest = min(records, key=lambda r: r.confidence) if records else None

        return ClaimAuditTrail(
            claims=records,
            total_claims=len(claims),
            grounded_claims=grounded,
            speculative_claims=speculative,
            stale_claims=stale,
            avg_confidence=sum(confs) / len(confs),
            avg_age_days=sum(ages) / len(ages),
            strongest_claim=strongest,
            weakest_claim=weakest,
        )

    def _classify_source(self, edge: GraphEdge) -> str:
        if edge.derived:
            return "derivation"
        evidence = (edge.evidence or "").lower()
        if "template" in evidence or "common_sense" in edge.domain:
            return "common_sense"
        if "conv-" in edge.fact_id:
            return "conversation"
        if "curiosity" in evidence:
            return "curiosity"
        if edge.domain and edge.domain != "":
            return "knowledge_pack"
        return "unknown"

    def _find_alternatives(self, subject: str, relation: RelationType,
                            target: str) -> List[Dict[str, Any]]:
        alternatives: List[Dict[str, Any]] = []

        for edge in self._graph.incoming(target, relation):
            if edge.source != subject:
                alternatives.append({
                    "claim": f"{edge.source} {relation.value} {target}",
                    "confidence": edge.confidence,
                    "source": self._classify_source(edge),
                })

        if relation == RelationType.CAUSES:
            for edge in self._graph.incoming(target, RelationType.CORRELATES):
                alternatives.append({
                    "claim": f"{edge.source} correlates with {target}",
                    "confidence": edge.confidence,
                    "source": self._classify_source(edge),
                    "note": "correlation, not causation",
                })

        alternatives.sort(key=lambda a: a["confidence"], reverse=True)
        return alternatives[:5]
