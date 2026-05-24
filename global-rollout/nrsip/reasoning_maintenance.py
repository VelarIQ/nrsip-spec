"""NRS Reasoning — Graph Maintenance.

TTL/decay on edges, contradiction resolution, pruning of low-value
nodes, and coherence auditing.  Keeps the knowledge graph healthy
as it grows through extraction, derivation, and curiosity.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, GraphNode, RelationType
from .reasoning_governance import ContradictionDetector

logger = logging.getLogger("nrs.reasoning-maintenance")


# ── Confidence Decay ─────────────────────────────────────────────────────────

class ConfidenceDecay:
    """Derived and curiosity-acquired edges decay over time unless
    reinforced by access or new evidence.

    Knowledge-pack edges (from authoritative sources) do not decay.
    Derived edges decay faster than curiosity-acquired ones.
    """

    DECAY_RATES = {
        "derived": 0.01,
        "curiosity": 0.005,
        "analogy": 0.008,
        "knowledge_pack": 0.0,
        "user_correction": 0.0,
    }

    REINFORCEMENT_BONUS = 0.02

    def __init__(self, graph: CausalGraph,
                 min_confidence: float = 0.05,
                 decay_interval_hours: float = 24.0) -> None:
        self._graph = graph
        self._min_confidence = min_confidence
        self._interval = decay_interval_hours * 3600

    def apply_decay(self) -> Dict[str, int]:
        now = time.time()
        stats = {"decayed": 0, "reinforced": 0, "pruned": 0}

        edges_to_remove: List[str] = []
        for edge in self._graph.all_edges():
            if not edge.derived and not edge.fact_id.startswith("curiosity"):
                continue

            elapsed = now - edge.last_accessed
            periods = elapsed / self._interval

            source_type = "derived" if edge.derived else "curiosity"
            if edge.fact_id.startswith("analogy"):
                source_type = "analogy"
            rate = self.DECAY_RATES.get(source_type, 0.005)

            if edge.access_count > 0:
                reinforcement = min(
                    edge.access_count * self.REINFORCEMENT_BONUS, 0.1
                )
                edge.confidence = min(edge.confidence + reinforcement, 1.0)
                edge.access_count = 0
                stats["reinforced"] += 1

            decay = rate * periods
            if decay > 0:
                edge.confidence = max(edge.confidence - decay, 0.0)
                stats["decayed"] += 1

            if edge.confidence < self._min_confidence:
                edges_to_remove.append(edge.edge_id)
                stats["pruned"] += 1

        for eid in edges_to_remove:
            self._remove_edge(eid)

        return stats

    def _remove_edge(self, edge_id: str) -> None:
        edge = self._graph._edges.get(edge_id)
        if not edge:
            return
        if edge_id in self._graph._outgoing.get(edge.source, []):
            self._graph._outgoing[edge.source].remove(edge_id)
        if edge_id in self._graph._incoming.get(edge.target, []):
            self._graph._incoming[edge.target].remove(edge_id)
        del self._graph._edges[edge_id]


# ── Contradiction Resolution ─────────────────────────────────────────────────

@dataclass
class ContradictionReport:
    edge_a: str
    edge_b: str
    description: str
    resolution: str
    resolved: bool = False


class ContradictionResolver:
    """Find and resolve contradictions in the graph.

    Resolution strategies:
    1. Confidence-based: keep the higher-confidence edge, downgrade the other
    2. Evidence-based: keep edges with fact_ids (sourced), remove derived
    3. Recency-based: tie-break by which edge was created more recently
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._detector = ContradictionDetector(graph)

    def scan(self) -> List[ContradictionReport]:
        reports: List[ContradictionReport] = []
        checked: Set[str] = set()

        for edge in self._graph.all_edges():
            key = f"{edge.source}|{edge.target}"
            if key in checked:
                continue
            checked.add(key)

            contradictions = self._detector.check(
                edge.source, edge.relation, edge.target, edge.confidence,
            )
            if not contradictions:
                continue

            for desc in contradictions:
                reports.append(ContradictionReport(
                    edge_a=edge.edge_id,
                    edge_b="",
                    description=desc,
                    resolution="pending",
                ))

        return reports

    def resolve_all(self) -> List[ContradictionReport]:
        reports = self.scan()
        for report in reports:
            self._resolve_one(report)
        return reports

    def _resolve_one(self, report: ContradictionReport) -> None:
        parts = report.edge_a.split("|")
        if len(parts) != 3:
            return

        source, rel_str, target = parts
        edge_a = self._graph._edges.get(report.edge_a)
        if not edge_a:
            return

        competing: List[GraphEdge] = []
        for e in self._graph.outgoing(source):
            if e.target == target and e.edge_id != report.edge_a:
                competing.append(e)

        if not competing:
            report.resolution = "no competing edge found"
            return

        for comp in competing:
            pair = (edge_a.relation, comp.relation)
            from .reasoning_governance import _CONTRADICTING_RELATIONS
            if pair not in _CONTRADICTING_RELATIONS:
                continue

            if edge_a.derived and not comp.derived:
                edge_a.confidence *= 0.3
                report.resolution = (
                    f"Downgraded derived edge '{edge_a.edge_id}' "
                    f"(sourced edge '{comp.edge_id}' takes precedence)"
                )
                report.resolved = True
            elif comp.derived and not edge_a.derived:
                comp.confidence *= 0.3
                report.resolution = (
                    f"Downgraded derived edge '{comp.edge_id}' "
                    f"(sourced edge '{edge_a.edge_id}' takes precedence)"
                )
                report.resolved = True
            elif edge_a.confidence >= comp.confidence:
                comp.confidence *= 0.5
                report.resolution = (
                    f"Downgraded lower-confidence '{comp.edge_id}' "
                    f"({comp.confidence:.2f} vs {edge_a.confidence:.2f})"
                )
                report.resolved = True
            else:
                edge_a.confidence *= 0.5
                report.resolution = (
                    f"Downgraded lower-confidence '{edge_a.edge_id}' "
                    f"({edge_a.confidence:.2f} vs {comp.confidence:.2f})"
                )
                report.resolved = True


# ── Node Pruning ─────────────────────────────────────────────────────────────

class NodePruner:
    """Remove low-value nodes from the graph.

    A node is low-value if:
    - It has no edges (isolated) after edge pruning
    - It was derived (not from a fact pack) and has low connectivity
    - Its concept name is noise (too short, all stop words)
    """

    NOISE_PATTERNS = [
        r"^[a-z]{1,2}$",
        r"^\d+$",
        r"^(however|therefore|thus|hence|moreover)$",
    ]

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        import re
        self._noise_re = [re.compile(p, re.IGNORECASE) for p in self.NOISE_PATTERNS]

    def prune(self) -> int:
        to_remove: List[str] = []

        for node in self._graph.all_nodes():
            nid = node.node_id

            if self._is_noise(nid):
                to_remove.append(nid)
                continue

            outgoing = self._graph.outgoing(nid)
            incoming = self._graph.incoming(nid)
            if not outgoing and not incoming:
                to_remove.append(nid)

        for nid in to_remove:
            if nid in self._graph._nodes:
                del self._graph._nodes[nid]

        return len(to_remove)

    def _is_noise(self, concept: str) -> bool:
        for regex in self._noise_re:
            if regex.match(concept):
                return True
        return False


# ── Coherence Auditor ────────────────────────────────────────────────────────

@dataclass
class CoherenceReport:
    total_nodes: int
    total_edges: int
    isolated_nodes: int
    contradictions: int
    weak_edges: int
    noise_nodes: int
    domain_coverage: Dict[str, int]
    health_score: float
    recommendations: List[str]


class CoherenceAuditor:
    """Comprehensive audit of graph health."""

    def __init__(self, graph: CausalGraph,
                 weak_edge_threshold: float = 0.2) -> None:
        self._graph = graph
        self._weak_threshold = weak_edge_threshold

    def audit(self) -> CoherenceReport:
        nodes = self._graph.all_nodes()
        edges = self._graph.all_edges()
        isolated = self._graph.isolated_nodes()
        weak = [e for e in edges if e.confidence < self._weak_threshold]

        domain_counts: Dict[str, int] = defaultdict(int)
        for e in edges:
            if e.domain:
                domain_counts[e.domain] += 1

        contradiction_detector = ContradictionDetector(self._graph)
        contradiction_count = 0
        checked: Set[str] = set()
        for e in edges:
            key = f"{e.source}|{e.target}"
            if key in checked:
                continue
            checked.add(key)
            hits = contradiction_detector.check(e.source, e.relation, e.target, e.confidence)
            contradiction_count += len(hits)

        pruner = NodePruner(self._graph)
        noise_count = sum(1 for n in nodes if pruner._is_noise(n.node_id))

        total = len(nodes) + len(edges)
        if total == 0:
            health = 0.0
        else:
            penalty = (
                (len(isolated) / max(len(nodes), 1)) * 0.3
                + (len(weak) / max(len(edges), 1)) * 0.3
                + (contradiction_count / max(len(edges), 1)) * 0.3
                + (noise_count / max(len(nodes), 1)) * 0.1
            )
            health = max(1.0 - penalty, 0.0)

        recommendations: List[str] = []
        if len(isolated) > len(nodes) * 0.3:
            recommendations.append(
                f"High isolation: {len(isolated)} of {len(nodes)} nodes have "
                f"no edges. Run curiosity cycle to fill gaps."
            )
        if contradiction_count > 0:
            recommendations.append(
                f"{contradiction_count} contradiction(s) found. "
                f"Run ContradictionResolver.resolve_all()."
            )
        if len(weak) > len(edges) * 0.2:
            recommendations.append(
                f"{len(weak)} weak edges (conf < {self._weak_threshold}). "
                f"Consider evidence reinforcement or pruning."
            )
        if noise_count > 0:
            recommendations.append(
                f"{noise_count} noise node(s) detected. Run NodePruner.prune()."
            )

        return CoherenceReport(
            total_nodes=len(nodes), total_edges=len(edges),
            isolated_nodes=len(isolated), contradictions=contradiction_count,
            weak_edges=len(weak), noise_nodes=noise_count,
            domain_coverage=dict(domain_counts),
            health_score=health,
            recommendations=recommendations,
        )


# ── Maintenance Runner ───────────────────────────────────────────────────────

class GraphMaintenance:
    """Orchestrates all maintenance operations in the correct order."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._decay = ConfidenceDecay(graph)
        self._resolver = ContradictionResolver(graph)
        self._pruner = NodePruner(graph)
        self._auditor = CoherenceAuditor(graph)

    def run_full_maintenance(self) -> Dict[str, Any]:
        decay_stats = self._decay.apply_decay()

        contradictions = self._resolver.resolve_all()
        resolved_count = sum(1 for c in contradictions if c.resolved)

        pruned_nodes = self._pruner.prune()

        audit = self._auditor.audit()

        return {
            "decay": decay_stats,
            "contradictions_found": len(contradictions),
            "contradictions_resolved": resolved_count,
            "nodes_pruned": pruned_nodes,
            "health_score": audit.health_score,
            "recommendations": audit.recommendations,
            "graph_size": {
                "nodes": self._graph.node_count,
                "edges": self._graph.edge_count,
            },
        }

    def audit(self) -> CoherenceReport:
        return self._auditor.audit()
