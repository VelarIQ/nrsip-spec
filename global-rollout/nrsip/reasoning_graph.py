"""NRS Reasoning — Causal Knowledge Graph.

Directed graph where nodes are concepts and edges are typed relations.
Replaces flat fact retrieval with structured relational knowledge that
supports multi-hop inference, analogical transfer, and compositional
concept formation.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

_STOP = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "has",
    "have", "had", "do", "does", "did", "will", "can", "may", "in",
    "of", "to", "for", "on", "with", "at", "by", "from", "as", "or",
    "and", "but", "not", "it", "its", "this", "that", "so", "if",
    "they", "them", "their", "these", "those", "there", "here",
    "which", "what", "when", "where", "who", "how", "also", "very",
    "each", "both", "many", "such", "some", "other", "than",
})


# ── Relation types ───────────────────────────────────────────────────────────

class RelationType(str, Enum):
    CAUSES = "causes"
    PREVENTS = "prevents"
    REQUIRES = "requires"
    ENABLES = "enables"
    PRODUCES = "produces"
    INHIBITS = "inhibits"
    PART_OF = "part_of"
    IS_A = "is_a"
    HAS_PROPERTY = "has_property"
    USED_FOR = "used_for"
    LOCATED_IN = "located_in"
    PRECEDES = "precedes"
    CONTRADICTS = "contradicts"
    CORRELATES = "correlates"


# ── Graph primitives ─────────────────────────────────────────────────────────

@dataclass
class GraphNode:
    """A concept in the knowledge graph."""
    concept: str
    domain: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    fact_ids: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def node_id(self) -> str:
        return self.concept.lower().strip()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept": self.concept,
            "domain": self.domain,
            "properties": self.properties,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "constraints": self.constraints,
            "fact_ids": self.fact_ids,
        }


@dataclass
class GraphEdge:
    """A typed, directed relation between two concepts."""
    source: str
    target: str
    relation: RelationType
    confidence: float = 0.5
    domain: str = ""
    evidence: str = ""
    fact_id: str = ""
    derived: bool = False
    provenance: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0

    @property
    def edge_id(self) -> str:
        return f"{self.source}|{self.relation.value}|{self.target}"

    def touch(self) -> None:
        self.last_accessed = time.time()
        self.access_count += 1

    def age_seconds(self) -> float:
        return time.time() - self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation.value,
            "confidence": self.confidence,
            "domain": self.domain,
            "evidence": self.evidence[:200],
            "fact_id": self.fact_id,
            "derived": self.derived,
            "provenance": self.provenance,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
        }


@dataclass(frozen=True)
class CausalChain:
    """Simple causal chain structure used by traversal helpers."""

    nodes: List[str]
    edges: List[GraphEdge]
    total_confidence: float


@dataclass(frozen=True)
class CounterfactualResult:
    """Result shape for counterfactual / intervention APIs."""

    removed_node: str
    affected_nodes: List[str]
    removed_edges: List[GraphEdge]
    summary: str


# ── Causal Graph ─────────────────────────────────────────────────────────────

class CausalGraph:
    """Directed knowledge graph with typed relations.

    Supports:
    - Add/remove nodes and edges
    - Query outgoing/incoming edges by relation type
    - Extract domain subgraphs
    - Serialise/deserialise for persistence
    """

    def __init__(self, graph_id: str = "reasoning", graph_type: str = "reasoning") -> None:
        self.graph_id = graph_id
        self.graph_type = graph_type
        self._nodes: Dict[str, GraphNode] = {}
        self._edges: Dict[str, GraphEdge] = {}
        self._outgoing: Dict[str, List[str]] = defaultdict(list)
        self._incoming: Dict[str, List[str]] = defaultdict(list)
        self._interventions: Dict[str, str] = {}

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    # -- Node operations ---------------------------------------------------

    def add_node(self, concept: str, domain: str = "",
                 properties: Optional[Dict[str, Any]] = None,
                 inputs: Optional[List[str]] = None,
                 outputs: Optional[List[str]] = None,
                 fact_id: str = "") -> GraphNode:
        nid = concept.lower().strip()
        if nid in self._nodes:
            node = self._nodes[nid]
            if fact_id and fact_id not in node.fact_ids:
                node.fact_ids.append(fact_id)
            if properties:
                node.properties.update(properties)
            if inputs:
                node.inputs = list(set(node.inputs + inputs))
            if outputs:
                node.outputs = list(set(node.outputs + outputs))
            if domain and not node.domain:
                node.domain = domain
            return node
        node = GraphNode(
            concept=concept, domain=domain,
            properties=properties or {},
            inputs=inputs or [], outputs=outputs or [],
            fact_ids=[fact_id] if fact_id else [],
        )
        self._nodes[nid] = node
        return node

    def get_node(self, concept: str) -> Optional[GraphNode]:
        return self._nodes.get(concept.lower().strip())

    def has_node(self, concept: str) -> bool:
        return concept.lower().strip() in self._nodes

    # -- Edge operations ---------------------------------------------------

    def add_edge(self, source: str, target: str, relation: RelationType,
                 confidence: float = 0.5, domain: str = "",
                 evidence: str = "", fact_id: str = "",
                 derived: bool = False,
                 provenance: Optional[List[str]] = None) -> GraphEdge:
        self.add_node(source, domain=domain, fact_id=fact_id)
        self.add_node(target, domain=domain, fact_id=fact_id)

        edge = GraphEdge(
            source=source.lower().strip(),
            target=target.lower().strip(),
            relation=relation,
            confidence=confidence,
            domain=domain,
            evidence=evidence,
            fact_id=fact_id,
            derived=derived,
            provenance=provenance or [],
        )

        existing = self._edges.get(edge.edge_id)
        if existing:
            if confidence > existing.confidence:
                existing.confidence = confidence
                existing.evidence = evidence
            return existing

        self._edges[edge.edge_id] = edge
        self._outgoing[edge.source].append(edge.edge_id)
        self._incoming[edge.target].append(edge.edge_id)
        return edge

    def get_edge(self, source: str, relation: RelationType,
                 target: str) -> Optional[GraphEdge]:
        eid = f"{source.lower().strip()}|{relation.value}|{target.lower().strip()}"
        return self._edges.get(eid)

    def has_edge(self, source: str, target: str,
                 relation: Optional[RelationType] = None) -> bool:
        if relation:
            eid = f"{source.lower().strip()}|{relation.value}|{target.lower().strip()}"
            return eid in self._edges
        src = source.lower().strip()
        tgt = target.lower().strip()
        for eid in self._outgoing.get(src, []):
            e = self._edges.get(eid)
            if e and e.target == tgt:
                return True
        return False

    # -- Query operations --------------------------------------------------

    def outgoing(self, concept: str,
                 relation: Optional[RelationType] = None) -> List[GraphEdge]:
        nid = concept.lower().strip()
        eids = self._outgoing.get(nid, [])
        edges = [self._edges[eid] for eid in eids if eid in self._edges]
        if relation:
            edges = [e for e in edges if e.relation == relation]
        return edges

    def incoming(self, concept: str,
                 relation: Optional[RelationType] = None) -> List[GraphEdge]:
        nid = concept.lower().strip()
        eids = self._incoming.get(nid, [])
        edges = [self._edges[eid] for eid in eids if eid in self._edges]
        if relation:
            edges = [e for e in edges if e.relation == relation]
        return edges

    def neighbors(self, concept: str) -> Set[str]:
        nid = concept.lower().strip()
        result: Set[str] = set()
        for eid in self._outgoing.get(nid, []):
            e = self._edges.get(eid)
            if e:
                result.add(e.target)
        for eid in self._incoming.get(nid, []):
            e = self._edges.get(eid)
            if e:
                result.add(e.source)
        return result

    def forward_chain(self, start: str, max_depth: int = 15,
                      min_confidence: float = 0.0) -> List[CausalChain]:
        start_n = start.lower().strip()
        if start_n not in self._nodes or max_depth <= 0:
            return []
        chains: List[CausalChain] = []

        def _dfs(current: str, path_nodes: List[str], path_edges: List[GraphEdge],
                 confidence: float, depth: int, visited: Set[str]) -> None:
            if len(chains) >= 100:
                return
            if depth >= max_depth or current in visited:
                if len(path_nodes) > 1:
                    chains.append(CausalChain(list(path_nodes), list(path_edges), confidence))
                return
            visited_here = visited | {current}
            edges = self.outgoing(current)
            if not edges:
                if len(path_nodes) > 1:
                    chains.append(CausalChain(list(path_nodes), list(path_edges), confidence))
                return
            for edge in edges:
                if edge.confidence < min_confidence:
                    continue
                nxt = edge.target
                next_conf = confidence * max(0.0, min(1.0, edge.confidence))
                _dfs(nxt, path_nodes + [nxt], path_edges + [edge], next_conf, depth + 1, visited_here)

        _dfs(start_n, [start_n], [], 1.0, 0, set())
        chains.sort(key=lambda c: c.total_confidence, reverse=True)
        return chains

    def backward_chain(self, target: str, max_depth: int = 15,
                       min_confidence: float = 0.0) -> List[CausalChain]:
        target_n = target.lower().strip()
        if target_n not in self._nodes or max_depth <= 0:
            return []
        chains: List[CausalChain] = []

        def _dfs(current: str, path_nodes: List[str], path_edges: List[GraphEdge],
                 confidence: float, depth: int, visited: Set[str]) -> None:
            if len(chains) >= 100:
                return
            if depth >= max_depth or current in visited:
                if len(path_nodes) > 1:
                    chains.append(CausalChain(list(reversed(path_nodes)), list(reversed(path_edges)), confidence))
                return
            visited_here = visited | {current}
            edges = self.incoming(current)
            if not edges:
                if len(path_nodes) > 1:
                    chains.append(CausalChain(list(reversed(path_nodes)), list(reversed(path_edges)), confidence))
                return
            for edge in edges:
                if edge.confidence < min_confidence:
                    continue
                prev = edge.source
                next_conf = confidence * max(0.0, min(1.0, edge.confidence))
                _dfs(prev, path_nodes + [prev], path_edges + [edge], next_conf, depth + 1, visited_here)

        _dfs(target_n, [target_n], [], 1.0, 0, set())
        chains.sort(key=lambda c: c.total_confidence, reverse=True)
        return chains

    def find_path(self, source: str, target: str,
                  min_confidence: float = 0.0) -> Optional[CausalChain]:
        src = source.lower().strip()
        tgt = target.lower().strip()
        if src not in self._nodes or tgt not in self._nodes:
            return None
        if src == tgt:
            return CausalChain([src], [], 1.0)
        queue = deque([(src, [src], [], 1.0)])
        seen: Set[str] = {src}
        while queue:
            current, path_nodes, path_edges, conf = queue.popleft()
            for edge in self.outgoing(current):
                if edge.confidence < min_confidence:
                    continue
                nxt = edge.target
                if nxt in seen:
                    continue
                new_conf = conf * max(0.0, min(1.0, edge.confidence))
                if nxt == tgt:
                    return CausalChain(path_nodes + [nxt], path_edges + [edge], new_conf)
                seen.add(nxt)
                queue.append((nxt, path_nodes + [nxt], path_edges + [edge], new_conf))
        return None

    def all_causes(self, target: str, min_confidence: float = 0.3) -> List[Tuple[str, float]]:
        target_n = target.lower().strip()
        if target_n not in self._nodes:
            return []
        scores: Dict[str, float] = {}
        for chain in self.backward_chain(target_n, max_depth=20, min_confidence=min_confidence):
            if len(chain.nodes) < 2:
                continue
            for node in chain.nodes[:-1]:
                if node == target_n:
                    continue
                scores[node] = max(scores.get(node, 0.0), chain.total_confidence)
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    def all_effects(self, source: str, min_confidence: float = 0.3) -> List[Tuple[str, float]]:
        source_n = source.lower().strip()
        if source_n not in self._nodes:
            return []
        scores: Dict[str, float] = {}
        for chain in self.forward_chain(source_n, max_depth=20, min_confidence=min_confidence):
            if len(chain.nodes) < 2:
                continue
            for node in chain.nodes[1:]:
                scores[node] = max(scores.get(node, 0.0), chain.total_confidence)
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    def intervene(self, node: str, new_state: str = "active") -> CounterfactualResult:
        key = node.lower().strip()
        if key not in self._nodes:
            return CounterfactualResult(
                removed_node=key,
                affected_nodes=[],
                removed_edges=[],
                summary=f"intervention-noop:{key}:missing",
            )
        prev = self._interventions.get(key, "active")
        self._interventions[key] = new_state
        removed = [e for e in self.incoming(key) if e.confidence > 0]
        removed += [e for e in self.outgoing(key) if e.confidence > 0]
        affected: List[str] = []
        effects = self.all_effects(key, min_confidence=0.0)
        for target, _ in effects:
            if target != key and target not in affected:
                affected.append(target)
        return CounterfactualResult(
            removed_node=key,
            affected_nodes=affected,
            removed_edges=removed,
            summary=f"intervention:{key}:{prev}->{new_state}; affected={len(affected)}",
        )

    def counterfactual(self, removed_node: str) -> CounterfactualResult:
        effects = self.all_effects(removed_node, min_confidence=0.0)
        removed_edges: List[GraphEdge] = []
        for _, _ in effects:
            removed_edges.extend([e for e in self.outgoing(removed_node)])
        return CounterfactualResult(
            removed_node=removed_node.lower().strip(),
            affected_nodes=[n for n, _ in effects],
            removed_edges=removed_edges,
            summary=f"counterfactual:{removed_node}=>effects={len(effects)}",
        )

    def domain_subgraph(self, domain: str) -> "CausalGraph":
        sub = CausalGraph()
        for nid, node in self._nodes.items():
            if node.domain == domain:
                sub._nodes[nid] = node
        for eid, edge in self._edges.items():
            if edge.domain == domain:
                sub._edges[eid] = edge
                sub._outgoing[edge.source].append(eid)
                sub._incoming[edge.target].append(eid)
        return sub

    def all_nodes(self) -> List[GraphNode]:
        return list(self._nodes.values())

    def all_edges(self) -> List[GraphEdge]:
        return list(self._edges.values())

    def isolated_nodes(self) -> List[GraphNode]:
        return [n for n in self._nodes.values()
                if not self._outgoing.get(n.node_id)
                and not self._incoming.get(n.node_id)]

    # -- Serialisation -----------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "graph_type": self.graph_type,
            "nodes": {nid: n.to_dict() for nid, n in self._nodes.items()},
            "edges": {eid: e.to_dict() for eid, e in self._edges.items()},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> CausalGraph:
        g = cls(
            graph_id=d.get("graph_id", "reasoning"),
            graph_type=d.get("graph_type", "reasoning"),
        )
        for nid, nd in d.get("nodes", {}).items():
            g._nodes[nid] = GraphNode(
                concept=nd["concept"], domain=nd.get("domain", ""),
                properties=nd.get("properties", {}),
                inputs=nd.get("inputs", []), outputs=nd.get("outputs", []),
                constraints=nd.get("constraints", []),
                fact_ids=nd.get("fact_ids", []),
            )
        for eid, ed in d.get("edges", {}).items():
            edge = GraphEdge(
                source=ed["source"], target=ed["target"],
                relation=RelationType(ed["relation"]),
                confidence=ed.get("confidence", 0.5),
                domain=ed.get("domain", ""),
                evidence=ed.get("evidence", ""),
                fact_id=ed.get("fact_id", ""),
                created_at=ed.get("created_at", time.time()),
                last_accessed=ed.get("last_accessed", time.time()),
                access_count=ed.get("access_count", 0),
                derived=ed.get("derived", False),
                provenance=ed.get("provenance", []),
            )
            g._edges[eid] = edge
            g._outgoing[edge.source].append(eid)
            g._incoming[edge.target].append(eid)
        return g


# ── Fact Extractor ───────────────────────────────────────────────────────────

_RELATION_PATTERNS: List[Tuple[str, RelationType]] = [
    (r"(.+?)\s+causes?\s+(.+)", RelationType.CAUSES),
    (r"(.+?)\s+leads?\s+to\s+(.+)", RelationType.CAUSES),
    (r"(.+?)\s+results?\s+in\s+(.+)", RelationType.CAUSES),
    (r"(.+?)\s+produces?\s+(.+)", RelationType.PRODUCES),
    (r"(.+?)\s+generates?\s+(.+)", RelationType.PRODUCES),
    (r"(.+?)\s+prevents?\s+(.+)", RelationType.PREVENTS),
    (r"(.+?)\s+blocks?\s+(.+)", RelationType.PREVENTS),
    (r"(.+?)\s+inhibits?\s+(.+)", RelationType.INHIBITS),
    (r"(.+?)\s+suppresses?\s+(.+)", RelationType.INHIBITS),
    (r"(.+?)\s+requires?\s+(.+)", RelationType.REQUIRES),
    (r"(.+?)\s+needs?\s+(.+)", RelationType.REQUIRES),
    (r"(.+?)\s+depends?\s+on\s+(.+)", RelationType.REQUIRES),
    (r"(.+?)\s+enables?\s+(.+)", RelationType.ENABLES),
    (r"(.+?)\s+allows?\s+(.+)", RelationType.ENABLES),
    (r"(.+?)\s+is\s+(?:a|an)\s+(?:type|kind|form)\s+of\s+(.+)", RelationType.IS_A),
    (r"(.+?)\s+is\s+(?:a|an)\s+(.+)", RelationType.IS_A),
    (r"(.+?)\s+is\s+part\s+of\s+(.+)", RelationType.PART_OF),
    (r"(.+?)\s+contains?\s+(.+)", RelationType.PART_OF),
    (r"(.+?)\s+is\s+used\s+(?:for|in|to)\s+(.+)", RelationType.USED_FOR),
    (r"(.+?)\s+is\s+located\s+in\s+(.+)", RelationType.LOCATED_IN),
    (r"(.+?)\s+(?:comes?|occurs?)\s+before\s+(.+)", RelationType.PRECEDES),
    (r"(.+?)\s+has\s+(?:the\s+)?property\s+(?:of\s+)?(.+)", RelationType.HAS_PROPERTY),
    (r"(.+?)\s+(?:is|are)\s+characterized\s+by\s+(.+)", RelationType.HAS_PROPERTY),
    (r"(.+?)\s+correlates?\s+with\s+(.+)", RelationType.CORRELATES),
    (r"(.+?)\s+is\s+associated\s+with\s+(.+)", RelationType.CORRELATES),
]

# Pre-compile relation patterns ONCE at module load. Re-parsing a regex
# source string per sentence per relation per fact dominates extraction
# cost when bootstrapping from large knowledge packs (~thousands of
# facts) and was the primary contributor to a >120s pytest-timeout
# observed in test_pipeline_has_cognitive (CI run 24876016853).
_COMPILED_RELATION_PATTERNS: List[Tuple["re.Pattern[str]", RelationType]] = [
    (re.compile(p, re.IGNORECASE), rel) for p, rel in _RELATION_PATTERNS
]

# Cap on per-sentence length passed to the regex engine. The relation
# patterns use the classic non-greedy-prefix + greedy-suffix shape
# `(.+?) keyword (.+)` which on multi-hundred-character sentences with
# many candidate split points (e.g. long encyclopedic prose like the
# Plantinga warrant-theory paragraph) drives the backtracker into
# super-linear behaviour. Sentences longer than this are extremely
# unlikely to yield a clean (subject, relation, object) triple anyway,
# so we skip them rather than gamble on the regex completing in time.
_MAX_EXTRACT_SENTENCE_CHARS = 240

_CAUSAL_KEYWORDS = {
    "because": RelationType.CAUSES,
    "therefore": RelationType.CAUSES,
    "thus": RelationType.CAUSES,
    "consequently": RelationType.CAUSES,
    "so that": RelationType.ENABLES,
    "in order to": RelationType.USED_FOR,
    "which causes": RelationType.CAUSES,
    "which prevents": RelationType.PREVENTS,
    "which enables": RelationType.ENABLES,
    "which requires": RelationType.REQUIRES,
    "which produces": RelationType.PRODUCES,
    "which inhibits": RelationType.INHIBITS,
    "leading to": RelationType.CAUSES,
    "resulting in": RelationType.CAUSES,
}


def _clean_concept(text: str) -> str:
    text = text.strip().strip(".,;:!?\"'()[]")
    text = re.sub(r"\s+", " ", text)
    if "," in text:
        text = text.split(",")[0].strip()
    if " such as " in text.lower():
        text = text.lower().split(" such as ")[0].strip()
    if " including " in text.lower():
        text = text.lower().split(" including ")[0].strip()
    words = text.split()
    cleaned = [w for w in words if w.lower() not in _STOP and len(w) > 1]
    if not cleaned:
        return ""
    return " ".join(cleaned[:4])


@dataclass
class ExtractedTriple:
    subject: str
    relation: RelationType
    obj: str
    confidence: float
    evidence: str
    fact_id: str = ""
    domain: str = ""


class FactExtractor:
    """Parse prose facts into (subject, relation, object) triples.

    Uses regex pattern matching over ~25 relation templates.
    No transformer, no LLM.  Precision-oriented: better to extract
    fewer high-quality triples than many noisy ones.
    """

    def extract_from_text(self, text: str, confidence: float = 0.5,
                          fact_id: str = "", domain: str = "") -> List[ExtractedTriple]:
        triples: List[ExtractedTriple] = []
        sentences = re.split(r"[.;]\s+", text)

        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 10:
                continue
            # Long sentences explode the (.+?)...(.+) regex backtracker;
            # skip them rather than time out the entire pipeline init.
            if len(sent) > _MAX_EXTRACT_SENTENCE_CHARS:
                continue

            sent_lower = sent.lower()

            for kw, rel in _CAUSAL_KEYWORDS.items():
                if kw in sent_lower:
                    parts = re.split(re.escape(kw), sent, flags=re.IGNORECASE, maxsplit=1)
                    if len(parts) == 2:
                        subj = _clean_concept(parts[0])
                        obj = _clean_concept(parts[1])
                        if subj and obj and subj != obj:
                            triples.append(ExtractedTriple(
                                subject=subj, relation=rel, obj=obj,
                                confidence=confidence * 0.85,
                                evidence=sent, fact_id=fact_id, domain=domain,
                            ))

            for pattern, rel in _COMPILED_RELATION_PATTERNS:
                m = pattern.search(sent)
                if m:
                    subj = _clean_concept(m.group(1))
                    obj = _clean_concept(m.group(2))
                    if subj and obj and len(subj) > 2 and len(obj) > 2 and subj != obj:
                        already = any(t.subject == subj and t.obj == obj
                                      and t.relation == rel for t in triples)
                        if not already:
                            triples.append(ExtractedTriple(
                                subject=subj, relation=rel, obj=obj,
                                confidence=confidence * 0.80,
                                evidence=sent, fact_id=fact_id, domain=domain,
                            ))

        return triples

    def extract_from_facts(self, facts: List[Dict[str, Any]],
                           domain: str = "") -> List[ExtractedTriple]:
        all_triples: List[ExtractedTriple] = []
        for fact in facts:
            text = fact.get("text", "")
            conf = fact.get("confidence", 0.5)
            fid = fact.get("id", "")
            d = domain or fact.get("domain", "")
            triples = self.extract_from_text(text, conf, fid, d)
            all_triples.extend(triples)
        return all_triples

    def populate_graph(self, graph: CausalGraph,
                       facts: List[Dict[str, Any]],
                       domain: str = "") -> int:
        triples = self.extract_from_facts(facts, domain)
        for t in triples:
            graph.add_edge(
                source=t.subject, target=t.obj, relation=t.relation,
                confidence=t.confidence, domain=t.domain,
                evidence=t.evidence, fact_id=t.fact_id,
            )
        return len(triples)
