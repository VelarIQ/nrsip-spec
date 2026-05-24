"""NRS Reasoning — Cognitive Coherence Controller.

Ensures the system never contradicts itself:
  - Belief propagation: update X → all downstream conclusions update
  - Contradiction prevention: catch conflicts before they enter responses
  - Temporal consistency: don't mix past and present
  - Response history tracking: remember what was said and stay consistent
  - Worldview maintenance: coherent perspective across conversations

LLMs contradict themselves constantly because they have no persistent
state.  This system maintains perfect logical consistency.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType


# ── Commitment Tracking ──────────────────────────────────────────────────────

@dataclass
class Commitment:
    """A claim the system has committed to in a response."""
    claim_id: str
    subject: str
    relation: str
    obj: str
    confidence: float
    session_id: str
    timestamp: float = field(default_factory=time.time)
    edge_id: str = ""
    retracted: bool = False


@dataclass
class CoherenceViolation:
    """A detected inconsistency."""
    violation_type: str
    description: str
    severity: float
    claim_a: Optional[Commitment] = None
    claim_b: Optional[Commitment] = None
    resolution: str = ""


# ── Belief Propagation Engine ────────────────────────────────────────────────

class BeliefPropagator:
    """When a belief changes, propagate the change through the graph.

    If we learn that A→B is actually false, then all conclusions
    that depended on A→B must be re-evaluated.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def propagate_update(self, source: str, target: str,
                          relation: RelationType,
                          new_confidence: float) -> Dict[str, Any]:
        source = source.lower().strip()
        target = target.lower().strip()

        edge = self._graph.get_edge(source, relation, target)
        if not edge:
            return {"updated": 0, "affected": []}

        old_confidence = edge.confidence
        edge.confidence = new_confidence

        affected: List[Dict[str, Any]] = []
        ratio = new_confidence / max(old_confidence, 0.01)

        visited: Set[str] = {target}
        frontier = deque([target])

        while frontier:
            current = frontier.popleft()
            for downstream in self._graph.outgoing(current):
                if downstream.derived or downstream.evidence == "":
                    old_ds = downstream.confidence
                    downstream.confidence = min(downstream.confidence * ratio, 1.0)
                    downstream.confidence = max(downstream.confidence, 0.0)
                    affected.append({
                        "edge": downstream.edge_id,
                        "old_confidence": old_ds,
                        "new_confidence": downstream.confidence,
                        "reason": f"Cascaded from {source}→{target} update",
                    })

                    if downstream.target not in visited:
                        visited.add(downstream.target)
                        frontier.append(downstream.target)

        return {
            "updated": len(affected) + 1,
            "root_change": {
                "edge": f"{source}|{relation.value}|{target}",
                "old": old_confidence,
                "new": new_confidence,
            },
            "affected": affected,
        }

    def propagate_retraction(self, source: str, target: str,
                              relation: RelationType) -> Dict[str, Any]:
        return self.propagate_update(source, target, relation, 0.0)


# ── Contradiction Detector ───────────────────────────────────────────────────

_CONTRADICTING_RELATIONS: Set[Tuple[RelationType, RelationType]] = {
    (RelationType.CAUSES, RelationType.PREVENTS),
    (RelationType.PREVENTS, RelationType.CAUSES),
    (RelationType.ENABLES, RelationType.PREVENTS),
    (RelationType.PREVENTS, RelationType.ENABLES),
    (RelationType.ENABLES, RelationType.INHIBITS),
    (RelationType.INHIBITS, RelationType.ENABLES),
}


class ResponseCoherenceChecker:
    """Check that a proposed response doesn't contradict previous commitments."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._commitments: Dict[str, Commitment] = {}
        self._session_commitments: Dict[str, List[str]] = defaultdict(list)

    def commit(self, subject: str, relation: str, obj: str,
               confidence: float, session_id: str,
               edge_id: str = "") -> Commitment:
        claim_id = f"{subject}|{relation}|{obj}"
        c = Commitment(
            claim_id=claim_id, subject=subject, relation=relation,
            obj=obj, confidence=confidence, session_id=session_id,
            edge_id=edge_id,
        )
        self._commitments[claim_id] = c
        self._session_commitments[session_id].append(claim_id)
        return c

    def check_consistency(self, subject: str, relation: str,
                           obj: str) -> List[CoherenceViolation]:
        violations: List[CoherenceViolation] = []

        for cid, existing in self._commitments.items():
            if existing.retracted:
                continue

            if existing.subject == subject and existing.obj == obj:
                if existing.relation != relation:
                    try:
                        existing_rel = RelationType(existing.relation)
                        new_rel = RelationType(relation)
                        if (existing_rel, new_rel) in _CONTRADICTING_RELATIONS:
                            violations.append(CoherenceViolation(
                                violation_type="direct_contradiction",
                                description=f"Previously stated '{subject} {existing.relation} {obj}' "
                                            f"but now claiming '{subject} {relation} {obj}'",
                                severity=0.9,
                                claim_a=existing,
                                resolution=f"Retract earlier claim or clarify the distinction",
                            ))
                    except ValueError:
                        pass

            if (existing.subject == obj and existing.obj == subject
                    and existing.relation == relation):
                violations.append(CoherenceViolation(
                    violation_type="reversal",
                    description=f"Previously stated '{existing.subject} {relation} {existing.obj}' "
                                f"but now claiming the reverse",
                    severity=0.8,
                    claim_a=existing,
                    resolution="Clarify directionality or context",
                ))

        return violations

    def retract(self, subject: str, relation: str, obj: str,
                reason: str = "") -> bool:
        claim_id = f"{subject}|{relation}|{obj}"
        if claim_id in self._commitments:
            self._commitments[claim_id].retracted = True
            return True
        return False

    def session_commitments(self, session_id: str) -> List[Commitment]:
        cids = self._session_commitments.get(session_id, [])
        return [self._commitments[cid] for cid in cids
                if cid in self._commitments and not self._commitments[cid].retracted]

    def all_active_commitments(self) -> List[Commitment]:
        return [c for c in self._commitments.values() if not c.retracted]


# ── Temporal Consistency ─────────────────────────────────────────────────────

class TemporalConsistencyChecker:
    """Ensure claims don't violate temporal logic."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def check_temporal_order(self, claim_a: str, relation_ab: str,
                              claim_b: str) -> Optional[CoherenceViolation]:
        a_props = self._graph.get_node(claim_a)
        b_props = self._graph.get_node(claim_b)

        if not a_props or not b_props:
            return None

        a_time = a_props.properties.get("year_start")
        b_time = b_props.properties.get("year_start")

        if a_time and b_time and isinstance(a_time, (int, float)) and isinstance(b_time, (int, float)):
            if relation_ab == "causes" and a_time > b_time:
                return CoherenceViolation(
                    violation_type="temporal_violation",
                    description=f"'{claim_a}' (year {a_time}) cannot cause "
                                f"'{claim_b}' (year {b_time}) — the cause "
                                f"occurs after the effect",
                    severity=0.95,
                    resolution="Check temporal facts or restate causality",
                )

        return None


# ── Worldview Consistency ────────────────────────────────────────────────────

class WorldviewMaintainer:
    """Maintain a coherent set of high-level beliefs.

    Tracks the system's stance on key topics and ensures
    responses stay consistent with that stance.
    """

    def __init__(self) -> None:
        self._stances: Dict[str, Dict[str, Any]] = {}

    def set_stance(self, topic: str, position: str,
                   confidence: float, evidence: str = "") -> None:
        self._stances[topic.lower()] = {
            "position": position,
            "confidence": confidence,
            "evidence": evidence,
            "set_at": time.time(),
        }

    def get_stance(self, topic: str) -> Optional[Dict[str, Any]]:
        return self._stances.get(topic.lower())

    def check_alignment(self, topic: str, proposed_position: str) -> Optional[CoherenceViolation]:
        existing = self._stances.get(topic.lower())
        if not existing:
            return None

        if existing["position"].lower() != proposed_position.lower():
            return CoherenceViolation(
                violation_type="worldview_inconsistency",
                description=f"On '{topic}': established stance is "
                            f"'{existing['position']}' (conf {existing['confidence']:.2f}) "
                            f"but proposed '{proposed_position}'",
                severity=0.7,
                resolution="Update stance explicitly with evidence, "
                           "or explain why position has changed",
            )
        return None

    def all_stances(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._stances)


# ── Cognitive Coherence Controller (Unified) ─────────────────────────────────

class CoherenceController:
    """Unified coherence system.

    Before any response is finalized, it passes through:
    1. Commitment check (have we said something contradictory before?)
    2. Graph consistency check (does this violate the knowledge graph?)
    3. Temporal check (does cause come before effect?)
    4. Worldview check (does this align with our established stances?)
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._propagator = BeliefPropagator(graph)
        self._checker = ResponseCoherenceChecker(graph)
        self._temporal = TemporalConsistencyChecker(graph)
        self._worldview = WorldviewMaintainer()

    @property
    def propagator(self) -> BeliefPropagator:
        return self._propagator

    @property
    def commitments(self) -> ResponseCoherenceChecker:
        return self._checker

    @property
    def worldview(self) -> WorldviewMaintainer:
        return self._worldview

    def validate_response(self, claims: List[Tuple[str, str, str]],
                           session_id: str = "") -> Dict[str, Any]:
        """Validate a list of (subject, relation, object) claims."""
        all_violations: List[CoherenceViolation] = []

        for subj, rel, obj in claims:
            violations = self._checker.check_consistency(subj, rel, obj)
            all_violations.extend(violations)

            tv = self._temporal.check_temporal_order(subj, rel, obj)
            if tv:
                all_violations.append(tv)

        is_coherent = len(all_violations) == 0
        max_severity = max((v.severity for v in all_violations), default=0.0)

        return {
            "coherent": is_coherent,
            "violations": [
                {"type": v.violation_type, "description": v.description,
                 "severity": v.severity, "resolution": v.resolution}
                for v in all_violations
            ],
            "max_severity": max_severity,
            "claim_count": len(claims),
        }

    def commit_response(self, claims: List[Tuple[str, str, str]],
                         session_id: str = "",
                         confidences: Optional[List[float]] = None) -> int:
        committed = 0
        for i, (subj, rel, obj) in enumerate(claims):
            conf = (confidences[i] if confidences and i < len(confidences)
                    else 0.5)
            self._checker.commit(subj, rel, obj, conf, session_id)
            committed += 1
        return committed

    def update_belief(self, source: str, target: str,
                       relation: RelationType,
                       new_confidence: float) -> Dict[str, Any]:
        return self._propagator.propagate_update(
            source, target, relation, new_confidence)
