"""NRS Reasoning — Analogical Transfer via Structure Mapping.

Gentner-style structure mapping: align relational structures between
domain subgraphs, score analogy quality by structural depth, and
transfer conclusions from a known domain to a novel one.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, GraphNode, RelationType

logger = logging.getLogger("nrs.reasoning-analogy")


# ── Relational Structure ─────────────────────────────────────────────────────

@dataclass
class RelationalStructure:
    """A subgraph extracted from the CausalGraph for a specific domain,
    represented as a set of nodes and typed edges suitable for alignment."""
    domain: str
    nodes: List[str] = field(default_factory=list)
    edges: List[Tuple[str, RelationType, str]] = field(default_factory=list)
    node_properties: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.edges)

    def edge_types(self) -> Set[RelationType]:
        return {e[1] for e in self.edges}

    def adjacency(self, node: str) -> List[Tuple[RelationType, str]]:
        return [(rel, tgt) for src, rel, tgt in self.edges if src == node]

    def reverse_adjacency(self, node: str) -> List[Tuple[RelationType, str]]:
        return [(rel, src) for src, rel, tgt in self.edges if tgt == node]


def extract_structure(graph: CausalGraph, domain: str) -> RelationalStructure:
    sub = graph.domain_subgraph(domain)
    nodes = [n.node_id for n in sub.all_nodes()]
    edges = [(e.source, e.relation, e.target) for e in sub.all_edges()]
    props = {n.node_id: n.properties for n in sub.all_nodes()}
    return RelationalStructure(
        domain=domain, nodes=nodes, edges=edges, node_properties=props,
    )


def extract_structure_around(graph: CausalGraph, concept: str,
                              depth: int = 2) -> RelationalStructure:
    """Extract a local relational structure around a concept regardless of domain."""
    concept = concept.lower().strip()
    visited: Set[str] = set()
    frontier = {concept}
    edges_found: List[Tuple[str, RelationType, str]] = []

    for _ in range(depth):
        next_frontier: Set[str] = set()
        for node in frontier:
            if node in visited:
                continue
            visited.add(node)
            for e in graph.outgoing(node):
                edges_found.append((e.source, e.relation, e.target))
                next_frontier.add(e.target)
            for e in graph.incoming(node):
                edges_found.append((e.source, e.relation, e.target))
                next_frontier.add(e.source)
        frontier = next_frontier - visited

    unique_edges = list(set(edges_found))
    all_nodes = set()
    for s, _, t in unique_edges:
        all_nodes.add(s)
        all_nodes.add(t)

    node = graph.get_node(concept)
    domain = node.domain if node else ""
    props = {}
    for n in all_nodes:
        gn = graph.get_node(n)
        if gn:
            props[n] = gn.properties

    return RelationalStructure(
        domain=domain, nodes=list(all_nodes),
        edges=unique_edges, node_properties=props,
    )


# ── Node Mapping ─────────────────────────────────────────────────────────────

@dataclass
class NodeMapping:
    source_node: str
    target_node: str
    score: float
    reason: str


@dataclass
class StructuralMapping:
    source_domain: str
    target_domain: str
    node_map: Dict[str, str]
    edge_alignments: List[Tuple[Tuple[str, RelationType, str],
                                Tuple[str, RelationType, str]]]
    score: float
    depth: int


# ── Structure Mapper ─────────────────────────────────────────────────────────

class StructureMapper:
    """Gentner-style structure mapping between two relational structures.

    Alignment strategy:
    1. Match edges by relation type
    2. Build candidate node mappings from edge-consistent pairs
    3. Extend mappings greedily by maximizing edge alignment count
    4. Score by structural depth (longer aligned chains = better)
    """

    def __init__(self, min_shared_edges: int = 2) -> None:
        self._min_shared = min_shared_edges

    def map(self, source: RelationalStructure,
            target: RelationalStructure) -> Optional[StructuralMapping]:
        shared_types = source.edge_types() & target.edge_types()
        if not shared_types:
            return None

        src_by_type: Dict[RelationType, List[Tuple[str, str]]] = defaultdict(list)
        tgt_by_type: Dict[RelationType, List[Tuple[str, str]]] = defaultdict(list)

        for s, r, t in source.edges:
            if r in shared_types:
                src_by_type[r].append((s, t))
        for s, r, t in target.edges:
            if r in shared_types:
                tgt_by_type[r].append((s, t))

        candidate_maps: Dict[str, Set[str]] = defaultdict(set)
        for rtype in shared_types:
            for (ss, st), (ts, tt) in product(src_by_type[rtype], tgt_by_type[rtype]):
                candidate_maps[ss].add(ts)
                candidate_maps[st].add(tt)

        best_mapping = self._greedy_align(
            source, target, candidate_maps, shared_types,
            src_by_type, tgt_by_type,
        )
        return best_mapping

    def _greedy_align(
        self,
        source: RelationalStructure,
        target: RelationalStructure,
        candidates: Dict[str, Set[str]],
        shared_types: Set[RelationType],
        src_by_type: Dict[RelationType, List[Tuple[str, str]]],
        tgt_by_type: Dict[RelationType, List[Tuple[str, str]]],
    ) -> Optional[StructuralMapping]:

        best_score = 0
        best_node_map: Dict[str, str] = {}
        best_alignments: List[Tuple[Tuple[str, RelationType, str],
                                     Tuple[str, RelationType, str]]] = []

        scored_seeds: List[Tuple[float, str, str]] = []
        for src_node, tgt_options in candidates.items():
            for tgt_node in tgt_options:
                src_adj = source.adjacency(src_node)
                tgt_adj = target.adjacency(tgt_node)
                shared = sum(1 for sr, _ in src_adj for tr, _ in tgt_adj if sr == tr)
                if shared > 0:
                    scored_seeds.append((shared, src_node, tgt_node))

        scored_seeds.sort(reverse=True)

        for _, seed_src, seed_tgt in scored_seeds[:20]:
            node_map: Dict[str, str] = {seed_src: seed_tgt}
            used_tgt: Set[str] = {seed_tgt}
            alignments: List[Tuple[Tuple[str, RelationType, str],
                                    Tuple[str, RelationType, str]]] = []

            for rtype in shared_types:
                for (ss, st) in src_by_type[rtype]:
                    for (ts, tt) in tgt_by_type[rtype]:
                        s_ok = (ss in node_map and node_map[ss] == ts) or ss not in node_map
                        t_ok = (st in node_map and node_map[st] == tt) or st not in node_map
                        ts_free = ts not in used_tgt or (ss in node_map and node_map[ss] == ts)
                        tt_free = tt not in used_tgt or (st in node_map and node_map[st] == tt)

                        if s_ok and t_ok and ts_free and tt_free:
                            if ss not in node_map:
                                node_map[ss] = ts
                                used_tgt.add(ts)
                            if st not in node_map:
                                node_map[st] = tt
                                used_tgt.add(tt)
                            alignments.append(
                                ((ss, rtype, st), (ts, rtype, tt))
                            )

            if len(alignments) > best_score:
                best_score = len(alignments)
                best_node_map = dict(node_map)
                best_alignments = list(alignments)

        if best_score < self._min_shared:
            return None

        depth = self._compute_depth(best_alignments, source)

        return StructuralMapping(
            source_domain=source.domain,
            target_domain=target.domain,
            node_map=best_node_map,
            edge_alignments=best_alignments,
            score=best_score,
            depth=depth,
        )

    def _compute_depth(
        self,
        alignments: List[Tuple[Tuple[str, RelationType, str],
                                Tuple[str, RelationType, str]]],
        source: RelationalStructure,
    ) -> int:
        """Measure the longest aligned causal chain in the source side."""
        aligned_edges = {(s, r, t) for (s, r, t), _ in alignments}
        adj: Dict[str, List[str]] = defaultdict(list)
        for s, _, t in aligned_edges:
            adj[s].append(t)

        max_depth = 0
        for start in adj:
            visited: Set[str] = set()
            stack = [(start, 1)]
            while stack:
                node, d = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                max_depth = max(max_depth, d)
                for nxt in adj.get(node, []):
                    if nxt not in visited:
                        stack.append((nxt, d + 1))
        return max_depth


# ── Analogy Scorer ───────────────────────────────────────────────────────────

class AnalogyScorer:
    """Score analogy quality based on Gentner's systematicity principle:
    deeper shared relational structure = better analogy.

    Scoring factors:
    - Number of aligned edges
    - Depth of aligned chains
    - Proportion of source structure that maps
    """

    def score(self, mapping: StructuralMapping,
              source: RelationalStructure) -> float:
        if not mapping or source.size == 0:
            return 0.0

        coverage = mapping.score / max(source.size, 1)
        depth_bonus = min(mapping.depth / 4.0, 1.0)
        alignment_count = min(mapping.score / 10.0, 1.0)

        raw = (coverage * 0.4) + (depth_bonus * 0.4) + (alignment_count * 0.2)
        return min(max(raw, 0.0), 1.0)


# ── Transfer Engine ──────────────────────────────────────────────────────────

@dataclass
class TransferredHypothesis:
    """A conclusion transferred from a known domain to a novel one."""
    source_conclusion: str
    source_domain: str
    target_hypothesis: str
    target_domain: str
    confidence: float
    analogy_score: float
    provenance: str
    is_hypothetical: bool = True


class TransferEngine:
    """Given a structural mapping, transfer conclusions from the source
    domain to generate hypotheses in the target domain.

    Transferred conclusions are always marked hypothetical and get
    reduced confidence proportional to analogy quality.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._scorer = AnalogyScorer()
        self._mapper = StructureMapper(min_shared_edges=2)

    def transfer(self, source_domain: str, target_domain: str,
                 max_hypotheses: int = 10) -> List[TransferredHypothesis]:
        src_struct = extract_structure(self._graph, source_domain)
        tgt_struct = extract_structure(self._graph, target_domain)

        if not src_struct.edges or not tgt_struct.edges:
            return []

        mapping = self._mapper.map(src_struct, tgt_struct)
        if not mapping:
            return []

        analogy_score = self._scorer.score(mapping, src_struct)
        if analogy_score < 0.1:
            return []

        node_map = mapping.node_map
        mapped_src_targets = {(s, r, t) for (s, r, t), _ in mapping.edge_alignments}

        hypotheses: List[TransferredHypothesis] = []
        for s, r, t in src_struct.edges:
            if (s, r, t) in mapped_src_targets:
                continue
            if s in node_map or t in node_map:
                mapped_s = node_map.get(s, f"[{s}→?]")
                mapped_t = node_map.get(t, f"[{t}→?]")
                if "→?" in mapped_s or "→?" in mapped_t:
                    continue

                edge_obj = self._graph.get_edge(s, r, t)
                base_conf = edge_obj.confidence if edge_obj else 0.5
                transfer_conf = base_conf * analogy_score * 0.7

                hypotheses.append(TransferredHypothesis(
                    source_conclusion=f"{s} {r.value} {t}",
                    source_domain=source_domain,
                    target_hypothesis=f"{mapped_s} {r.value} {mapped_t}",
                    target_domain=target_domain,
                    confidence=transfer_conf,
                    analogy_score=analogy_score,
                    provenance=(
                        f"Transferred from {source_domain} via structural "
                        f"analogy (score={analogy_score:.2f}, "
                        f"aligned={mapping.score} edges, "
                        f"depth={mapping.depth})"
                    ),
                ))

        hypotheses.sort(key=lambda h: h.confidence, reverse=True)
        return hypotheses[:max_hypotheses]

    def transfer_between_concepts(self, concept_a: str, concept_b: str,
                                   depth: int = 2,
                                   max_hypotheses: int = 10) -> List[TransferredHypothesis]:
        struct_a = extract_structure_around(self._graph, concept_a, depth)
        struct_b = extract_structure_around(self._graph, concept_b, depth)

        if not struct_a.edges or not struct_b.edges:
            return []

        mapping = self._mapper.map(struct_a, struct_b)
        if not mapping:
            return []

        analogy_score = self._scorer.score(mapping, struct_a)
        if analogy_score < 0.1:
            return []

        node_map = mapping.node_map
        mapped_edges = {(s, r, t) for (s, r, t), _ in mapping.edge_alignments}

        hypotheses: List[TransferredHypothesis] = []
        for s, r, t in struct_a.edges:
            if (s, r, t) in mapped_edges:
                continue
            mapped_s = node_map.get(s)
            mapped_t = node_map.get(t)
            if not mapped_s or not mapped_t:
                continue

            edge_obj = self._graph.get_edge(s, r, t)
            base_conf = edge_obj.confidence if edge_obj else 0.5
            transfer_conf = base_conf * analogy_score * 0.7

            hypotheses.append(TransferredHypothesis(
                source_conclusion=f"{s} {r.value} {t}",
                source_domain=struct_a.domain or "source",
                target_hypothesis=f"{mapped_s} {r.value} {mapped_t}",
                target_domain=struct_b.domain or "target",
                confidence=transfer_conf,
                analogy_score=analogy_score,
                provenance=(
                    f"Transferred via concept analogy between "
                    f"'{concept_a}' and '{concept_b}' "
                    f"(score={analogy_score:.2f})"
                ),
            ))

        hypotheses.sort(key=lambda h: h.confidence, reverse=True)
        return hypotheses[:max_hypotheses]
