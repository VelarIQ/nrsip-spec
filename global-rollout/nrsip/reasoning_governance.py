"""NRS Reasoning — Knowledge Governance.

Validates every edge before it enters the causal graph.  Detects
contradictions, enforces confidence floors, checks source credibility,
and maintains graph coherence.

Closes the governance gap where derived/curiosity/analogy edges
could enter the graph unchecked.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, GraphNode, RelationType

logger = logging.getLogger("nrs.reasoning-governance")


# ── Contradiction pairs ──────────────────────────────────────────────────────

_CONTRADICTING_RELATIONS: Set[Tuple[RelationType, RelationType]] = {
    (RelationType.CAUSES, RelationType.PREVENTS),
    (RelationType.PREVENTS, RelationType.CAUSES),
    (RelationType.ENABLES, RelationType.INHIBITS),
    (RelationType.INHIBITS, RelationType.ENABLES),
    (RelationType.ENABLES, RelationType.PREVENTS),
    (RelationType.PREVENTS, RelationType.ENABLES),
    (RelationType.PRODUCES, RelationType.INHIBITS),
    (RelationType.INHIBITS, RelationType.PRODUCES),
}


class GateVerdict(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"
    QUARANTINE = "quarantine"


class RejectionReason(str, Enum):
    BELOW_CONFIDENCE_FLOOR = "below_confidence_floor"
    CONTRADICTS_EXISTING = "contradicts_existing_edge"
    SELF_LOOP = "self_loop"
    CONCEPT_TOO_SHORT = "concept_too_short"
    CONCEPT_TOO_LONG = "concept_too_long"
    DUPLICATE_EDGE = "duplicate_edge"
    CYCLE_DETECTED = "would_create_tight_cycle"
    LOW_SOURCE_CREDIBILITY = "low_source_credibility"
    MAX_GRAPH_SIZE_REACHED = "max_graph_size"
    INCOHERENT_DOMAIN = "incoherent_domain_mix"


@dataclass
class GateDecision:
    verdict: GateVerdict
    edge_id: str
    reason: Optional[RejectionReason] = None
    details: str = ""
    confidence_adjusted: float = 0.0
    contradictions_found: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class IngestionAuditEntry:
    edge_source: str
    edge_target: str
    relation: str
    original_confidence: float
    decision: GateVerdict
    reason: str
    timestamp: float = field(default_factory=time.time)


# ── Contradiction Detector ───────────────────────────────────────────────────

class ContradictionDetector:
    """Detect logical contradictions between a proposed edge and existing
    graph knowledge.

    Contradiction types:
    1. Direct: A causes B already exists, new edge says A prevents B
    2. Transitive: A causes B, B causes C → A should not prevent C
       (within a short chain)
    3. Symmetric: A is_a B and B is_a A (circular taxonomy)
    """

    def __init__(self, graph: CausalGraph, max_transitive_depth: int = 3) -> None:
        self._graph = graph
        self._max_depth = max_transitive_depth

    def check(self, source: str, relation: RelationType,
              target: str, confidence: float) -> List[str]:
        contradictions: List[str] = []
        source = source.lower().strip()
        target = target.lower().strip()

        contradictions.extend(self._check_direct(source, relation, target))
        contradictions.extend(self._check_transitive(source, relation, target))
        contradictions.extend(self._check_circular_taxonomy(source, relation, target))

        return contradictions

    def _check_direct(self, source: str, relation: RelationType,
                      target: str) -> List[str]:
        results: List[str] = []
        for existing in self._graph.outgoing(source):
            if existing.target != target:
                continue
            pair = (relation, existing.relation)
            if pair in _CONTRADICTING_RELATIONS:
                results.append(
                    f"Direct contradiction: proposed '{source} {relation.value} "
                    f"{target}' conflicts with existing '{source} "
                    f"{existing.relation.value} {target}' "
                    f"(conf={existing.confidence:.2f})"
                )

        for existing in self._graph.outgoing(target):
            if existing.target != source:
                continue
            if relation == existing.relation and relation in (
                RelationType.CAUSES, RelationType.PREVENTS,
                RelationType.ENABLES, RelationType.INHIBITS,
            ):
                results.append(
                    f"Reverse-direction conflict: proposed '{source} "
                    f"{relation.value} {target}' but '{target} "
                    f"{existing.relation.value} {source}' already exists"
                )

        return results

    def _check_transitive(self, source: str, relation: RelationType,
                          target: str) -> List[str]:
        if relation not in (RelationType.CAUSES, RelationType.PREVENTS):
            return []

        results: List[str] = []
        visited: Set[str] = {source}
        frontier = [source]

        for depth in range(self._max_depth):
            next_frontier: List[str] = []
            for node in frontier:
                for edge in self._graph.outgoing(node):
                    if edge.target in visited:
                        continue
                    visited.add(edge.target)

                    if edge.target == target:
                        pair = (relation, edge.relation)
                        if pair in _CONTRADICTING_RELATIONS:
                            results.append(
                                f"Transitive contradiction at depth {depth + 1}: "
                                f"chain from '{source}' reaches '{target}' via "
                                f"'{edge.relation.value}' but proposed relation "
                                f"is '{relation.value}'"
                            )
                    next_frontier.append(edge.target)
            frontier = next_frontier

        return results

    def _check_circular_taxonomy(self, source: str, relation: RelationType,
                                  target: str) -> List[str]:
        if relation not in (RelationType.IS_A, RelationType.PART_OF):
            return []

        visited: Set[str] = set()
        current = target
        for _ in range(10):
            edges = self._graph.outgoing(current, relation)
            found_next = False
            for edge in edges:
                if edge.target == source:
                    return [
                        f"Circular taxonomy: '{source} {relation.value} {target}' "
                        f"would create a cycle since '{target}' already "
                        f"{relation.value} ... '{source}'"
                    ]
                if edge.target not in visited:
                    visited.add(edge.target)
                    current = edge.target
                    found_next = True
                    break
            if not found_next:
                break

        return []


# ── Source Credibility ───────────────────────────────────────────────────────

class SourceCredibilityTracker:
    """Track reliability of different edge sources (fact packs, curiosity,
    derivation, analogy, user corrections).

    Sources that produce contradicted or low-quality edges get their
    credibility reduced over time.
    """

    DEFAULT_CREDIBILITY = {
        "knowledge_pack": 0.9,
        "user_correction": 0.85,
        "web_retrieval": 0.55,
        "derivation": 0.6,
        "curiosity": 0.4,
        "analogy_transfer": 0.35,
    }

    def __init__(self) -> None:
        self._credibility: Dict[str, float] = dict(self.DEFAULT_CREDIBILITY)
        self._accept_count: Dict[str, int] = defaultdict(int)
        self._reject_count: Dict[str, int] = defaultdict(int)

    def get_credibility(self, source_type: str) -> float:
        return self._credibility.get(source_type, 0.3)

    def record_accept(self, source_type: str) -> None:
        self._accept_count[source_type] += 1
        self._adjust(source_type)

    def record_reject(self, source_type: str) -> None:
        self._reject_count[source_type] += 1
        self._adjust(source_type)

    def _adjust(self, source_type: str) -> None:
        accepts = self._accept_count[source_type]
        rejects = self._reject_count[source_type]
        total = accepts + rejects
        if total < 5:
            return
        base = self.DEFAULT_CREDIBILITY.get(source_type, 0.3)
        ratio = accepts / total
        self._credibility[source_type] = base * (0.5 + 0.5 * ratio)

    def stats(self) -> Dict[str, Any]:
        return {
            "credibility": dict(self._credibility),
            "accepts": dict(self._accept_count),
            "rejects": dict(self._reject_count),
        }


# ── Knowledge Ingestion Gate ─────────────────────────────────────────────────

class KnowledgeIngestionGate:
    """Validates every proposed edge before it enters the CausalGraph.

    Seven gates, applied in order:
    1. Concept quality: reject if source/target too short or too long
    2. Self-loop: reject A→A edges
    3. Duplicate: reject if identical edge already exists
    4. Confidence floor: reject if confidence < floor (adjusted by source credibility)
    5. Contradiction: reject or quarantine if it conflicts with existing knowledge
    6. Cycle detection: reject tight causal cycles (A→B→A within 3 hops)
    7. Graph size cap: reject if graph exceeds max_edges

    Accepted edges get their confidence adjusted by source credibility.
    """

    def __init__(
        self,
        graph: CausalGraph,
        confidence_floor: float = 0.15,
        min_concept_len: int = 3,
        max_concept_len: int = 80,
        max_edges: int = 50_000,
        quarantine_on_contradiction: bool = True,
    ) -> None:
        self._graph = graph
        self._confidence_floor = confidence_floor
        self._min_concept_len = min_concept_len
        self._max_concept_len = max_concept_len
        self._max_edges = max_edges
        self._quarantine_on_contradiction = quarantine_on_contradiction
        self._contradiction_detector = ContradictionDetector(graph)
        self._credibility = SourceCredibilityTracker()
        self._quarantine: List[Tuple[str, RelationType, str, float, str]] = []
        self._audit_log: List[IngestionAuditEntry] = []

    @property
    def quarantine(self) -> List[Tuple[str, RelationType, str, float, str]]:
        return list(self._quarantine)

    @property
    def audit_log(self) -> List[IngestionAuditEntry]:
        return list(self._audit_log)

    def evaluate(
        self,
        source: str,
        target: str,
        relation: RelationType,
        confidence: float,
        source_type: str = "knowledge_pack",
        domain: str = "",
        evidence: str = "",
    ) -> GateDecision:
        source_clean = source.lower().strip()
        target_clean = target.lower().strip()
        edge_id = f"{source_clean}|{relation.value}|{target_clean}"

        # Gate 1: concept quality
        for concept, label in [(source_clean, "source"), (target_clean, "target")]:
            if len(concept) < self._min_concept_len:
                return self._reject(edge_id, RejectionReason.CONCEPT_TOO_SHORT,
                                    f"{label} concept '{concept}' too short",
                                    source_clean, target_clean, relation, confidence, source_type)
            if len(concept) > self._max_concept_len:
                return self._reject(edge_id, RejectionReason.CONCEPT_TOO_LONG,
                                    f"{label} concept '{concept}' too long",
                                    source_clean, target_clean, relation, confidence, source_type)

        # Gate 2: self-loop
        if source_clean == target_clean:
            return self._reject(edge_id, RejectionReason.SELF_LOOP,
                                "Source equals target",
                                source_clean, target_clean, relation, confidence, source_type)

        # Gate 3: duplicate
        existing = self._graph.get_edge(source_clean, relation, target_clean)
        if existing and existing.confidence >= confidence:
            return self._reject(edge_id, RejectionReason.DUPLICATE_EDGE,
                                f"Edge already exists with conf={existing.confidence:.2f}",
                                source_clean, target_clean, relation, confidence, source_type)

        # Gate 4: confidence floor (adjusted by source credibility)
        cred = self._credibility.get_credibility(source_type)
        adjusted_conf = confidence * cred
        if adjusted_conf < self._confidence_floor:
            return self._reject(edge_id, RejectionReason.BELOW_CONFIDENCE_FLOOR,
                                f"Adjusted confidence {adjusted_conf:.3f} "
                                f"(raw={confidence:.2f} × cred={cred:.2f}) "
                                f"below floor {self._confidence_floor}",
                                source_clean, target_clean, relation, confidence, source_type)

        # Gate 5: contradiction detection
        contradictions = self._contradiction_detector.check(
            source_clean, relation, target_clean, confidence,
        )
        if contradictions:
            if self._quarantine_on_contradiction:
                self._quarantine.append(
                    (source_clean, relation, target_clean, confidence, "; ".join(contradictions))
                )
                decision = GateDecision(
                    verdict=GateVerdict.QUARANTINE,
                    edge_id=edge_id,
                    reason=RejectionReason.CONTRADICTS_EXISTING,
                    details="; ".join(contradictions),
                    confidence_adjusted=adjusted_conf,
                    contradictions_found=contradictions,
                )
                self._log(source_clean, target_clean, relation, confidence,
                          GateVerdict.QUARANTINE, decision.details, source_type)
                return decision
            else:
                return self._reject(edge_id, RejectionReason.CONTRADICTS_EXISTING,
                                    "; ".join(contradictions),
                                    source_clean, target_clean, relation, confidence, source_type)

        # Gate 6: tight cycle detection (A→B→...→A within 3 hops)
        if relation in (RelationType.CAUSES, RelationType.PRODUCES,
                        RelationType.ENABLES, RelationType.PRECEDES):
            if self._would_create_cycle(target_clean, source_clean, max_depth=3):
                return self._reject(edge_id, RejectionReason.CYCLE_DETECTED,
                                    f"Would create causal cycle back to '{source_clean}'",
                                    source_clean, target_clean, relation, confidence, source_type)

        # Gate 7: graph size
        if self._graph.edge_count >= self._max_edges:
            return self._reject(edge_id, RejectionReason.MAX_GRAPH_SIZE_REACHED,
                                f"Graph has {self._graph.edge_count} edges (max={self._max_edges})",
                                source_clean, target_clean, relation, confidence, source_type)

        # All gates passed
        self._credibility.record_accept(source_type)
        decision = GateDecision(
            verdict=GateVerdict.ACCEPT,
            edge_id=edge_id,
            confidence_adjusted=adjusted_conf,
        )
        self._log(source_clean, target_clean, relation, confidence,
                  GateVerdict.ACCEPT, "passed all gates", source_type)
        return decision

    def gated_add_edge(
        self,
        source: str,
        target: str,
        relation: RelationType,
        confidence: float,
        source_type: str = "knowledge_pack",
        domain: str = "",
        evidence: str = "",
        fact_id: str = "",
        derived: bool = False,
        provenance: Optional[List[str]] = None,
    ) -> GateDecision:
        decision = self.evaluate(
            source, target, relation, confidence, source_type, domain, evidence,
        )
        if decision.verdict == GateVerdict.ACCEPT:
            self._graph.add_edge(
                source=source, target=target, relation=relation,
                confidence=decision.confidence_adjusted,
                domain=domain, evidence=evidence, fact_id=fact_id,
                derived=derived, provenance=provenance,
            )
        return decision

    def _would_create_cycle(self, start: str, target: str,
                            max_depth: int) -> bool:
        visited: Set[str] = set()
        frontier = [start]
        for _ in range(max_depth):
            next_frontier: List[str] = []
            for node in frontier:
                if node in visited:
                    continue
                visited.add(node)
                for edge in self._graph.outgoing(node):
                    if edge.target == target:
                        return True
                    if edge.target not in visited:
                        next_frontier.append(edge.target)
            frontier = next_frontier
        return False

    def _reject(self, edge_id: str, reason: RejectionReason, details: str,
                source: str, target: str, relation: RelationType,
                confidence: float, source_type: str) -> GateDecision:
        self._credibility.record_reject(source_type)
        decision = GateDecision(
            verdict=GateVerdict.REJECT, edge_id=edge_id,
            reason=reason, details=details,
        )
        self._log(source, target, relation, confidence,
                  GateVerdict.REJECT, f"{reason.value}: {details}", source_type)
        return decision

    def _log(self, source: str, target: str, relation: RelationType,
             confidence: float, verdict: GateVerdict, reason: str,
             source_type: str) -> None:
        self._audit_log.append(IngestionAuditEntry(
            edge_source=source, edge_target=target,
            relation=relation.value, original_confidence=confidence,
            decision=verdict, reason=reason,
        ))
        if len(self._audit_log) > 10_000:
            self._audit_log = self._audit_log[-5_000:]

    def stats(self) -> Dict[str, Any]:
        accepts = sum(1 for e in self._audit_log if e.decision == GateVerdict.ACCEPT)
        rejects = sum(1 for e in self._audit_log if e.decision == GateVerdict.REJECT)
        quarantined = sum(1 for e in self._audit_log if e.decision == GateVerdict.QUARANTINE)
        return {
            "total_evaluated": len(self._audit_log),
            "accepted": accepts,
            "rejected": rejects,
            "quarantined": quarantined,
            "quarantine_queue": len(self._quarantine),
            "credibility": self._credibility.stats(),
        }
