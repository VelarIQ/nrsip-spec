"""NRS Reasoning — Epistemic Awareness Engine.

The system knows exactly:
  - What it knows (with quantified confidence)
  - What it doesn't know (knowledge gaps)
  - When it's speculating vs stating facts
  - How reliable its knowledge is per domain
  - What would change its mind (sensitivity analysis)

No LLM can do this.  They cannot introspect their own weights.
This system has explicit knowledge boundaries.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType
from .reasoning_bayesian import GraphConfidenceManager, BayesianUpdater


# ── Knowledge Boundary ───────────────────────────────────────────────────────

@dataclass
class KnowledgeBoundary:
    """What the system knows and doesn't know about a concept."""
    concept: str
    known_relations: int
    known_properties: List[str]
    unknown_aspects: List[str]
    confidence_range: Tuple[float, float]
    domain: str
    depth: int
    is_well_known: bool
    is_peripheral: bool


@dataclass
class DomainProfile:
    """How much the system knows about a domain."""
    domain: str
    node_count: int
    edge_count: int
    avg_confidence: float
    min_confidence: float
    max_confidence: float
    coverage_score: float
    weakest_areas: List[str]
    strongest_areas: List[str]


@dataclass
class EpistemicState:
    """Full epistemic state for a query."""
    query: str
    know_well: List[str]
    know_partially: List[str]
    dont_know: List[str]
    speculating_about: List[str]
    overall_certainty: float
    domain_profiles: Dict[str, DomainProfile]
    sensitivity: List[Dict[str, Any]]
    honest_assessment: str


# ── Epistemic Awareness Engine ───────────────────────────────────────────────

class EpistemicEngine:
    """Map the system's knowledge boundaries with precision.

    LLMs say "I think" without knowing if they actually know.
    This engine provides calibrated epistemic self-awareness.
    """

    def __init__(self, graph: CausalGraph,
                 confidence_mgr: Optional[GraphConfidenceManager] = None) -> None:
        self._graph = graph
        self._confidence = confidence_mgr or GraphConfidenceManager(graph)

    def assess_knowledge(self, concept: str) -> KnowledgeBoundary:
        concept = concept.lower().strip()
        outgoing = self._graph.outgoing(concept)
        incoming = self._graph.incoming(concept)
        all_edges = outgoing + incoming

        known_props = []
        for e in outgoing:
            known_props.append(f"{e.relation.value} → {e.target}")
        for e in incoming:
            known_props.append(f"{e.source} → {e.relation.value}")

        confs = [e.confidence for e in all_edges] if all_edges else [0.0]
        conf_range = (min(confs), max(confs))

        unknown = self._identify_gaps(concept, all_edges)

        domains = set(e.domain for e in all_edges if e.domain)
        domain = max(domains, key=lambda d: sum(1 for e in all_edges if e.domain == d)) if domains else ""

        depth = self._measure_depth(concept)

        return KnowledgeBoundary(
            concept=concept,
            known_relations=len(all_edges),
            known_properties=known_props[:10],
            unknown_aspects=unknown,
            confidence_range=conf_range,
            domain=domain,
            depth=depth,
            is_well_known=len(all_edges) >= 5 and conf_range[0] >= 0.5,
            is_peripheral=len(all_edges) <= 1,
        )

    def assess_query(self, concepts: List[str]) -> EpistemicState:
        know_well: List[str] = []
        know_partially: List[str] = []
        dont_know: List[str] = []
        speculating: List[str] = []

        for c in concepts:
            boundary = self.assess_knowledge(c)
            if boundary.is_well_known:
                know_well.append(c)
            elif boundary.known_relations > 0:
                if boundary.confidence_range[1] < 0.4:
                    speculating.append(c)
                else:
                    know_partially.append(c)
            else:
                dont_know.append(c)

        domains = self.profile_domains()

        sensitivity = []
        for c in (know_well + know_partially)[:5]:
            sens = self._sensitivity_analysis(c)
            if sens:
                sensitivity.append(sens)

        total = len(know_well) + len(know_partially) + len(dont_know) + len(speculating)
        certainty = len(know_well) / max(total, 1)

        assessment = self._generate_honest_assessment(
            know_well, know_partially, dont_know, speculating, certainty)

        return EpistemicState(
            query=" ".join(concepts),
            know_well=know_well,
            know_partially=know_partially,
            dont_know=dont_know,
            speculating_about=speculating,
            overall_certainty=certainty,
            domain_profiles=domains,
            sensitivity=sensitivity,
            honest_assessment=assessment,
        )

    def profile_domains(self) -> Dict[str, DomainProfile]:
        domain_edges: Dict[str, List[GraphEdge]] = defaultdict(list)
        domain_nodes: Dict[str, Set[str]] = defaultdict(set)

        for edge in self._graph.all_edges():
            d = edge.domain or "unknown"
            domain_edges[d].append(edge)
            domain_nodes[d].add(edge.source)
            domain_nodes[d].add(edge.target)

        profiles: Dict[str, DomainProfile] = {}
        for domain, edges in domain_edges.items():
            confs = [e.confidence for e in edges]
            avg = sum(confs) / len(confs)

            weak = sorted(edges, key=lambda e: e.confidence)[:3]
            strong = sorted(edges, key=lambda e: e.confidence, reverse=True)[:3]

            node_count = len(domain_nodes[domain])
            coverage = min(node_count / 50.0, 1.0)

            profiles[domain] = DomainProfile(
                domain=domain,
                node_count=node_count,
                edge_count=len(edges),
                avg_confidence=avg,
                min_confidence=min(confs),
                max_confidence=max(confs),
                coverage_score=coverage,
                weakest_areas=[f"{e.source}→{e.target} ({e.confidence:.2f})" for e in weak],
                strongest_areas=[f"{e.source}→{e.target} ({e.confidence:.2f})" for e in strong],
            )

        return profiles

    def what_would_change_my_mind(self, concept: str) -> Dict[str, Any]:
        """Identify what evidence would change conclusions about a concept."""
        concept = concept.lower().strip()
        edges = self._graph.outgoing(concept) + self._graph.incoming(concept)

        if not edges:
            return {"concept": concept, "status": "no knowledge to change"}

        changeables: List[Dict[str, Any]] = []
        for e in edges:
            if e.confidence < 0.7:
                contrary_strength_needed = 0.7 - e.confidence + 0.1
                changeables.append({
                    "claim": f"{e.source} {e.relation.value} {e.target}",
                    "current_confidence": e.confidence,
                    "evidence_needed": f"Contradictory evidence with strength "
                                       f">= {contrary_strength_needed:.2f} "
                                       f"would make this uncertain",
                })

        strong_claims = [e for e in edges if e.confidence >= 0.7]
        for e in strong_claims:
            changeables.append({
                "claim": f"{e.source} {e.relation.value} {e.target}",
                "current_confidence": e.confidence,
                "evidence_needed": "Multiple strong contradictory sources "
                                   "would be needed to overturn this",
            })

        return {
            "concept": concept,
            "total_claims": len(edges),
            "changeable_claims": len(changeables),
            "details": changeables[:10],
        }

    def knowledge_map(self) -> Dict[str, Any]:
        """Global map of what the system knows."""
        domains = self.profile_domains()
        total_nodes = self._graph.node_count
        total_edges = self._graph.edge_count

        edges = self._graph.all_edges()
        confs = [e.confidence for e in edges] if edges else [0.0]

        well_known = sum(1 for c in confs if c >= 0.7)
        partially = sum(1 for c in confs if 0.3 <= c < 0.7)
        speculative = sum(1 for c in confs if c < 0.3)

        return {
            "total_concepts": total_nodes,
            "total_relations": total_edges,
            "well_established": well_known,
            "partially_known": partially,
            "speculative": speculative,
            "knowledge_ratio": f"{well_known / max(total_edges, 1):.0%} established, "
                               f"{partially / max(total_edges, 1):.0%} partial, "
                               f"{speculative / max(total_edges, 1):.0%} speculative",
            "domains": {k: {"nodes": v.node_count, "edges": v.edge_count,
                            "avg_confidence": f"{v.avg_confidence:.2f}"}
                        for k, v in sorted(domains.items(),
                                           key=lambda x: x[1].edge_count, reverse=True)[:10]},
        }

    def _identify_gaps(self, concept: str,
                       edges: List[GraphEdge]) -> List[str]:
        gaps: List[str] = []
        existing_relations = {e.relation for e in edges}

        expected = {RelationType.IS_A, RelationType.CAUSES, RelationType.PART_OF}
        for rel in expected:
            if rel not in existing_relations:
                gaps.append(f"No {rel.value} relation known")

        has_effects = any(e.relation in (RelationType.CAUSES, RelationType.PRODUCES)
                          for e in edges if e.source == concept)
        has_causes = any(e.relation in (RelationType.CAUSES, RelationType.PRODUCES)
                         for e in edges if e.target == concept)

        if not has_effects:
            gaps.append("Unknown effects/consequences")
        if not has_causes:
            gaps.append("Unknown causes/origins")

        return gaps

    def _measure_depth(self, concept: str, max_depth: int = 5) -> int:
        visited: Set[str] = {concept}
        frontier = {concept}
        depth = 0

        while frontier and depth < max_depth:
            next_frontier: Set[str] = set()
            for c in frontier:
                for e in self._graph.outgoing(c):
                    if e.target not in visited:
                        visited.add(e.target)
                        next_frontier.add(e.target)
            if not next_frontier:
                break
            frontier = next_frontier
            depth += 1

        return depth

    def _sensitivity_analysis(self, concept: str) -> Optional[Dict[str, Any]]:
        edges = self._graph.outgoing(concept)
        if not edges:
            return None

        sensitivities: List[Dict[str, Any]] = []
        for e in edges:
            downstream = self._graph.outgoing(e.target)
            impact = 1 + len(downstream)
            sensitivities.append({
                "edge": f"{e.source} → {e.target}",
                "confidence": e.confidence,
                "downstream_impact": impact,
                "risk": "high" if e.confidence < 0.5 and impact > 2 else "low",
            })

        sensitivities.sort(key=lambda s: s["downstream_impact"], reverse=True)
        return {
            "concept": concept,
            "most_sensitive": sensitivities[:3],
        }

    def _generate_honest_assessment(self, know_well: List[str],
                                     know_partially: List[str],
                                     dont_know: List[str],
                                     speculating: List[str],
                                     certainty: float) -> str:
        parts: List[str] = []

        if know_well:
            parts.append(f"I have strong knowledge about: {', '.join(know_well[:3])}")
        if know_partially:
            parts.append(f"I have partial knowledge about: {', '.join(know_partially[:3])}")
        if dont_know:
            parts.append(f"I have no knowledge about: {', '.join(dont_know[:3])}")
        if speculating:
            parts.append(f"I would be speculating about: {', '.join(speculating[:3])}")

        if certainty >= 0.7:
            parts.append("I can answer this question with reasonable confidence.")
        elif certainty >= 0.3:
            parts.append("My answer will be partly based on inference rather than direct knowledge.")
        else:
            parts.append("I should be transparent that my knowledge here is limited.")

        return " ".join(parts)
