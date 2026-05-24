"""NRS Causal Reasoning Engine — Why, What-If, and Counterfactual Analysis.

Answers questions like:
  - "Why did X happen?"        → backward causal chain from X to root causes
  - "What caused X?"           → find ALL contributing causes
  - "What if X hadn't happened?" → counterfactual: remove X, trace forward
  - "What would happen if we did X?" → intervention: inject X, trace forward
  - "Does X cause Y?"          → check causal path from X to Y

Uses a directed graph where edges represent causal relationships with
strengths.  Causal strength propagates as the product of edge strengths
along a chain; multiple paths aggregate via noisy-OR.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

__all__ = [
    "CausalNode",
    "CausalEdge",
    "CausalChain",
    "CounterfactualResult",
    "CausalResult",
    "CausalGraph",
    "CausalExtractor",
    "CausalReasoner",
]

_MAX_CHAINS = 500


def _normalize(name: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    return re.sub(r"\s+", " ", name.strip().lower())


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CausalNode:
    """A concept that participates in causal relationships."""

    name: str
    description: str = ""
    confidence: float = 1.0
    source: str = ""


@dataclass
class CausalEdge:
    """Directed causal link: *cause* produces (or inhibits) *effect*.

    ``inhibitory`` edges represent negative causation ("prevents", "blocks").
    ``strength`` is always 0–1 in magnitude; sign is encoded via
    ``effective_strength``.
    """

    cause: str
    effect: str
    strength: float  # 0.0–1.0 magnitude
    mechanism: str = ""
    confidence: float = 1.0
    source: str = ""
    inhibitory: bool = False

    @property
    def effective_strength(self) -> float:
        return -self.strength if self.inhibitory else self.strength


@dataclass
class CausalChain:
    """An ordered path through the causal graph."""

    nodes: List[str]
    edges: List[CausalEdge]
    total_strength: float
    explanation: str


@dataclass
class CounterfactualResult:
    """Result of a counterfactual or intervention analysis."""

    intervention: str
    affected_nodes: List[str]
    unaffected_nodes: List[str]
    explanation: str
    confidence: float


@dataclass
class CausalResult:
    """Top-level answer returned by ``CausalReasoner.query``."""

    query_type: str
    answered: bool
    explanation: str
    chains: List[CausalChain]
    counterfactual: Optional[CounterfactualResult] = None
    confidence: float = 0.0


def _product(iterable) -> float:
    """Multiply all values in iterable, returning 1.0 for empty."""
    result = 1.0
    for x in iterable:
        result *= x
    return result


# ---------------------------------------------------------------------------
# CausalGraph
# ---------------------------------------------------------------------------

class CausalGraph:
    """Directed graph of causal relationships.

    Nodes are concepts; edges carry strength, mechanism, and an inhibitory
    flag.  All traversals guard against cycles via visited sets.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, CausalNode] = {}
        self._forward: Dict[str, List[CausalEdge]] = defaultdict(list)
        self._backward: Dict[str, List[CausalEdge]] = defaultdict(list)

    # -- mutation --------------------------------------------------------

    def add_node(
        self,
        name: str,
        description: str = "",
        confidence: float = 1.0,
        source: str = "",
    ) -> CausalNode:
        key = _normalize(name)
        if key not in self._nodes:
            self._nodes[key] = CausalNode(
                name=key, description=description,
                confidence=confidence, source=source,
            )
        return self._nodes[key]

    def add_edge(
        self,
        cause: str,
        effect: str,
        strength: float = 0.7,
        mechanism: str = "",
        confidence: float = 1.0,
        source: str = "",
        inhibitory: bool = False,
    ) -> CausalEdge:
        c, e = _normalize(cause), _normalize(effect)
        if c == e:
            return CausalEdge(
                cause=c, effect=e, strength=0.0,
                mechanism=mechanism, confidence=0.0,
                source=source, inhibitory=inhibitory,
            )
        self.add_node(c)
        self.add_node(e)
        edge = CausalEdge(
            cause=c, effect=e,
            strength=max(0.0, min(1.0, abs(strength))),
            mechanism=mechanism, confidence=confidence,
            source=source, inhibitory=inhibitory,
        )
        self._forward[c].append(edge)
        self._backward[e].append(edge)
        return edge

    # -- queries ---------------------------------------------------------

    def has_node(self, name: str) -> bool:
        return _normalize(name) in self._nodes

    def get_node(self, name: str) -> Optional[CausalNode]:
        return self._nodes.get(_normalize(name))

    @property
    def roots(self) -> List[str]:
        """Nodes with no incoming causal edges (original / root causes)."""
        return [n for n in self._nodes if not self._backward.get(n)]

    @property
    def leaves(self) -> List[str]:
        """Nodes with no outgoing causal edges (terminal effects)."""
        return [n for n in self._nodes if not self._forward.get(n)]

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return sum(len(edges) for edges in self._forward.values())

    def __contains__(self, name: str) -> bool:
        return self.has_node(name)

    def __len__(self) -> int:
        return self.node_count

    # -- forward / backward chain (DFS, all paths) ----------------------

    def forward_chain(self, start: str, max_depth: int = 15) -> List[CausalChain]:
        """Follow causal chain forward: what does *start* ultimately cause?

        Returns all acyclic paths from *start* to leaves or *max_depth*,
        sorted by descending total strength.
        """
        start = _normalize(start)
        if start not in self._nodes:
            return []
        chains: List[CausalChain] = []
        self._dfs_forward(start, [start], [], 1.0, max_depth, set(), chains)
        chains.sort(key=lambda c: abs(c.total_strength), reverse=True)
        return chains

    def _dfs_forward(
        self,
        current: str,
        path_nodes: List[str],
        path_edges: List[CausalEdge],
        cumulative: float,
        remaining: int,
        visited: Set[str],
        out: List[CausalChain],
    ) -> None:
        if len(out) >= _MAX_CHAINS:
            return
        if remaining <= 0 or current in visited:
            if len(path_nodes) > 1:
                out.append(_make_chain(path_nodes, path_edges, cumulative))
            return
        visited_here = visited | {current}
        edges = self._forward.get(current, [])
        if not edges:
            if len(path_nodes) > 1:
                out.append(_make_chain(path_nodes, path_edges, cumulative))
            return
        for edge in edges:
            nxt = edge.effect
            new_cum = cumulative * edge.effective_strength
            self._dfs_forward(
                nxt,
                path_nodes + [nxt],
                path_edges + [edge],
                new_cum,
                remaining - 1,
                visited_here,
                out,
            )

    def backward_chain(self, target: str, max_depth: int = 15) -> List[CausalChain]:
        """Trace backward from *target* to root causes.

        Returns all acyclic paths from root causes to *target*, sorted by
        descending total strength.
        """
        target = _normalize(target)
        if target not in self._nodes:
            return []
        chains: List[CausalChain] = []
        self._dfs_backward(target, [target], [], 1.0, max_depth, set(), chains)
        for c in chains:
            c.nodes.reverse()
            c.edges.reverse()
        chains.sort(key=lambda c: abs(c.total_strength), reverse=True)
        return chains

    def _dfs_backward(
        self,
        current: str,
        path_nodes: List[str],
        path_edges: List[CausalEdge],
        cumulative: float,
        remaining: int,
        visited: Set[str],
        out: List[CausalChain],
    ) -> None:
        if len(out) >= _MAX_CHAINS:
            return
        if remaining <= 0 or current in visited:
            if len(path_nodes) > 1:
                out.append(_make_chain(list(path_nodes), list(path_edges), cumulative))
            return
        visited_here = visited | {current}
        edges = self._backward.get(current, [])
        if not edges:
            if len(path_nodes) > 1:
                out.append(_make_chain(list(path_nodes), list(path_edges), cumulative))
            return
        for edge in edges:
            prev = edge.cause
            new_cum = cumulative * edge.effective_strength
            self._dfs_backward(
                prev,
                path_nodes + [prev],
                path_edges + [edge],
                new_cum,
                remaining - 1,
                visited_here,
                out,
            )

    # -- shortest causal path (BFS) -------------------------------------

    def find_path(self, cause: str, effect: str) -> Optional[CausalChain]:
        """BFS shortest causal path from *cause* to *effect*."""
        cause_k, effect_k = _normalize(cause), _normalize(effect)
        if cause_k not in self._nodes or effect_k not in self._nodes:
            return None
        if cause_k == effect_k:
            return _make_chain([cause_k], [], 1.0)

        queue: deque[Tuple[str, List[str], List[CausalEdge]]] = deque()
        queue.append((cause_k, [cause_k], []))
        visited: Set[str] = {cause_k}

        while queue:
            current, path_nodes, path_edges = queue.popleft()
            for edge in self._forward.get(current, []):
                nxt = edge.effect
                if nxt in visited:
                    continue
                new_nodes = path_nodes + [nxt]
                new_edges = path_edges + [edge]
                if nxt == effect_k:
                    strength = 1.0
                    for e in new_edges:
                        strength *= e.effective_strength
                    return _make_chain(new_nodes, new_edges, strength)
                visited.add(nxt)
                queue.append((nxt, new_nodes, new_edges))
        return None

    # -- aggregated cause / effect queries -------------------------------

    def all_causes(
        self, target: str, min_strength: float = 0.3,
    ) -> List[Tuple[str, float]]:
        """All contributing causes using noisy-OR aggregation.

        For each ancestor, collects ALL paths and combines them via noisy-OR:
            P(effect) = 1 - prod(1 - p_i * strength_i)
        This correctly handles multiple independent contributing causes —
        each additional cause increases the probability.
        """
        target_k = _normalize(target)
        if target_k not in self._nodes:
            return []

        path_strengths: Dict[str, List[float]] = defaultdict(list)
        visited: set = set()
        queue: deque[Tuple[str, float]] = deque([(target_k, 1.0)])

        while queue:
            current, cum = queue.popleft()
            for edge in self._backward.get(current, []):
                prev = edge.cause
                path_str = cum * abs(edge.effective_strength)
                if edge.inhibitory:
                    path_str = -path_str
                path_strengths[prev].append(min(abs(path_str), 0.999))
                visit_key = (prev, round(path_str, 6))
                if visit_key not in visited:
                    visited.add(visit_key)
                    queue.append((prev, path_str))

        results = []
        for node, strengths in path_strengths.items():
            pos = [s for s in strengths if s > 0]
            neg = [abs(s) for s in strengths if s < 0]
            if pos:
                combined = 1.0 - _product(1.0 - s for s in pos)
            else:
                combined = 0.0
            if neg:
                inhibition = 1.0 - _product(1.0 - s for s in neg)
                combined = max(0.0, combined - inhibition * 0.5)
            if combined >= min_strength:
                results.append((node, round(combined, 4)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def all_effects(
        self, source: str, min_strength: float = 0.3,
    ) -> List[Tuple[str, float]]:
        """All downstream effects using noisy-OR aggregation."""
        source_k = _normalize(source)
        if source_k not in self._nodes:
            return []

        path_strengths: Dict[str, List[float]] = defaultdict(list)
        visited: set = set()
        queue: deque[Tuple[str, float]] = deque([(source_k, 1.0)])

        while queue:
            current, cum = queue.popleft()
            for edge in self._forward.get(current, []):
                nxt = edge.effect
                path_str = cum * abs(edge.effective_strength)
                if edge.inhibitory:
                    path_str = -path_str
                path_strengths[nxt].append(min(abs(path_str), 0.999))
                visit_key = (nxt, round(path_str, 6))
                if visit_key not in visited:
                    visited.add(visit_key)
                    queue.append((nxt, path_str))

        results = []
        for node, strengths in path_strengths.items():
            pos = [s for s in strengths if s > 0]
            neg = [abs(s) for s in strengths if s < 0]
            if pos:
                combined = 1.0 - _product(1.0 - s for s in pos)
            else:
                combined = 0.0
            if neg:
                inhibition = 1.0 - _product(1.0 - s for s in neg)
                combined = max(0.0, combined - inhibition * 0.5)
            if combined >= min_strength:
                results.append((node, round(combined, 4)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    # -- counterfactual / intervention -----------------------------------

    def counterfactual(self, removed_node: str) -> CounterfactualResult:
        """What would change if *removed_node* had never occurred?

        Algorithm:
        1. Find all downstream nodes of the removed node.
        2. Identify original root causes (excluding the removed node).
        3. BFS from those roots in a graph that omits the removed node.
        4. Any downstream node no longer reachable is *affected*.
        """
        removed = _normalize(removed_node)
        if removed not in self._nodes:
            return CounterfactualResult(
                intervention=f"remove {removed_node}",
                affected_nodes=[], unaffected_nodes=[],
                explanation=f"Node '{removed_node}' not found in causal graph.",
                confidence=0.0,
            )

        downstream = self._bfs_reachable_forward(removed) - {removed}
        if not downstream:
            return CounterfactualResult(
                intervention=f"remove {removed}",
                affected_nodes=[], unaffected_nodes=[],
                explanation=f"'{removed}' has no downstream effects.",
                confidence=1.0,
            )

        original_roots = (
            {n for n in self._nodes if not self._backward.get(n)} - {removed}
        )
        non_downstream = set(self._nodes.keys()) - downstream - {removed}
        sources = original_roots | non_downstream

        reachable_without = self._bfs_forward_excluding(sources, removed)

        affected = sorted(downstream - reachable_without)
        unaffected = sorted(downstream & reachable_without)

        conf = len(affected) / len(downstream) if downstream else 1.0
        explanation = self._build_counterfactual_text(
            removed, affected, unaffected,
        )
        return CounterfactualResult(
            intervention=f"remove {removed}",
            affected_nodes=affected,
            unaffected_nodes=unaffected,
            explanation=explanation,
            confidence=round(conf, 4),
        )

    def intervene(
        self, node: str, new_state: str = "active",
    ) -> CounterfactualResult:
        """Trace downstream effects of forcing *node* to *new_state*."""
        node_key = _normalize(node)
        if node_key not in self._nodes:
            self.add_node(node_key)

        effects = self.all_effects(node_key, min_strength=0.1)
        affected = [name for name, _ in effects]
        remaining = set(self._nodes.keys()) - {node_key} - set(affected)
        unaffected = sorted(remaining)

        parts = [f"Intervening on '{node_key}' (setting to {new_state}):"]
        if affected:
            parts.append(f"  Downstream effects ({len(affected)}):")
            for name, strength in effects[:15]:
                parts.append(f"    - {name} (strength {strength:.2f})")
            if len(effects) > 15:
                parts.append(f"    … and {len(effects) - 15} more")
        else:
            parts.append("  No downstream effects found.")

        return CounterfactualResult(
            intervention=f"set {node_key} = {new_state}",
            affected_nodes=affected,
            unaffected_nodes=unaffected,
            explanation="\n".join(parts),
            confidence=0.8 if affected else 0.5,
        )

    # -- internal helpers ------------------------------------------------

    def _bfs_reachable_forward(self, start: str) -> Set[str]:
        """All nodes reachable from *start* via forward edges."""
        visited: Set[str] = set()
        queue: deque[str] = deque([start])
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            for edge in self._forward.get(node, []):
                if edge.effect not in visited:
                    queue.append(edge.effect)
        return visited

    def _bfs_forward_excluding(
        self, sources: Set[str], excluded: str,
    ) -> Set[str]:
        """BFS forward from *sources*, never visiting *excluded*."""
        visited: Set[str] = set()
        queue: deque[str] = deque(sources - {excluded})
        while queue:
            node = queue.popleft()
            if node in visited or node == excluded:
                continue
            visited.add(node)
            for edge in self._forward.get(node, []):
                nxt = edge.effect
                if nxt not in visited and nxt != excluded:
                    queue.append(nxt)
        return visited

    def _build_counterfactual_text(
        self,
        removed: str,
        affected: List[str],
        unaffected: List[str],
    ) -> str:
        parts = [f"If '{removed}' had not occurred:"]
        if affected:
            parts.append(
                f"  These {len(affected)} effect(s) would NOT have happened:"
            )
            for n in affected[:15]:
                parts.append(f"    - {n}")
            if len(affected) > 15:
                parts.append(f"    … and {len(affected) - 15} more")
        if unaffected:
            parts.append(
                f"  These {len(unaffected)} effect(s) would STILL have "
                f"happened (alternative causes exist):"
            )
            for n in unaffected[:15]:
                parts.append(f"    - {n}")
            if len(unaffected) > 15:
                parts.append(f"    … and {len(unaffected) - 15} more")
        if not affected and not unaffected:
            parts.append("  No downstream effects found.")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Free helper
# ---------------------------------------------------------------------------

def _make_chain(
    nodes: List[str],
    edges: List[CausalEdge],
    strength: float,
) -> CausalChain:
    parts: List[str] = []
    for i, n in enumerate(nodes):
        parts.append(n)
        if i < len(edges):
            arrow = " -X-> " if edges[i].inhibitory else " -> "
            parts.append(arrow)
    return CausalChain(
        nodes=list(nodes),
        edges=list(edges),
        total_strength=round(strength, 4),
        explanation="".join(parts),
    )


# ---------------------------------------------------------------------------
# CausalExtractor — NLP pattern matching
# ---------------------------------------------------------------------------

class CausalExtractor:
    """Extract causal relationships from natural language.

    Covers direct, inverse, conditional, contributory, inhibitory, and
    connective causal constructions (38+ patterns).
    """

    # (compiled_regex, default_strength, inhibitory_flag[, fixed_cause])
    # Regexes expose ``cause`` and ``effect`` unless fixed_cause is
    # ``unknown_cause`` (why-questions): only ``effect`` is captured.
    _PATTERNS: List[Tuple[Any, ...]] = [
        # ── direct forward causation ──────────────────────────────────
        (re.compile(r"(?P<cause>.+?)\s+causes?\s+(?P<effect>.+)", re.I), 0.9, False),
        (re.compile(r"(?P<cause>.+?)\s+leads?\s+to\s+(?P<effect>.+)", re.I), 0.8, False),
        (re.compile(r"(?P<cause>.+?)\s+results?\s+in\s+(?P<effect>.+)", re.I), 0.8, False),
        (re.compile(r"(?P<cause>.+?)\s+produces?\s+(?P<effect>.+)", re.I), 0.8, False),
        (re.compile(r"(?P<cause>.+?)\s+triggers?\s+(?P<effect>.+)", re.I), 0.85, False),
        (re.compile(r"(?P<cause>.+?)\s+brings?\s+about\s+(?P<effect>.+)", re.I), 0.75, False),
        (re.compile(r"(?P<cause>.+?)\s+gives?\s+rise\s+to\s+(?P<effect>.+)", re.I), 0.75, False),
        (re.compile(r"(?P<cause>.+?)\s+generates?\s+(?P<effect>.+)", re.I), 0.75, False),
        # ── backward (effect mentioned first) ─────────────────────────
        (re.compile(r"(?P<effect>.+?)\s+is\s+caused\s+by\s+(?P<cause>.+)", re.I), 0.9, False),
        (re.compile(r"(?P<effect>.+?)\s+is\s+due\s+to\s+(?P<cause>.+)", re.I), 0.8, False),
        (re.compile(r"(?P<effect>.+?)\s+happens?\s+because\s+of\s+(?P<cause>.+)", re.I), 0.8, False),
        (
            re.compile(
                r"(?P<effect>.+?)\s+because\s+(?P<cause>.+?)(?:[.!?]|$)",
                re.I,
            ),
            0.8,
            False,
        ),
        (re.compile(r"(?P<effect>.+?)\s+results?\s+from\s+(?P<cause>.+)", re.I), 0.8, False),
        (re.compile(r"(?P<effect>.+?)\s+stems?\s+from\s+(?P<cause>.+)", re.I), 0.75, False),
        (re.compile(r"(?P<effect>.+?)\s+arises?\s+from\s+(?P<cause>.+)", re.I), 0.75, False),
        (re.compile(r"(?P<effect>.+?)\s+is\s+(?:a\s+)?(?:result|consequence)\s+of\s+(?P<cause>.+)", re.I), 0.8, False),
        (
            re.compile(
                r"(?P<effect>.+?)\s+owing\s+to\s+(?P<cause>.+?)(?:[.!?]|$)",
                re.I,
            ),
            0.8,
            False,
        ),
        # ── conditional ───────────────────────────────────────────────
        (re.compile(r"if\s+(?P<cause>.+?)\s*,?\s+then\s+(?P<effect>.+)", re.I), 0.7, False),
        (re.compile(r"when\s+(?P<cause>.+?)\s*,\s+(?P<effect>.+)", re.I), 0.65, False),
        (re.compile(r"whenever\s+(?P<cause>.+?)\s*,\s+(?P<effect>.+)", re.I), 0.7, False),
        # ── contribution ──────────────────────────────────────────────
        (re.compile(r"(?P<cause>.+?)\s+contributes?\s+to\s+(?P<effect>.+)", re.I), 0.6, False),
        (re.compile(r"(?P<cause>.+?)\s+is\s+a\s+factor\s+in\s+(?P<effect>.+)", re.I), 0.5, False),
        (re.compile(r"(?P<cause>.+?)\s+plays?\s+a\s+role\s+in\s+(?P<effect>.+)", re.I), 0.5, False),
        # ── negative / inhibitory ─────────────────────────────────────
        (re.compile(r"(?P<cause>.+?)\s+prevents?\s+(?P<effect>.+)", re.I), 0.8, True),
        (re.compile(r"(?P<cause>.+?)\s+inhibits?\s+(?P<effect>.+)", re.I), 0.75, True),
        (re.compile(r"(?P<cause>.+?)\s+blocks?\s+(?P<effect>.+)", re.I), 0.8, True),
        (re.compile(r"(?P<cause>.+?)\s+stops?\s+(?P<effect>.+)", re.I), 0.8, True),
        # ── positive modulation ───────────────────────────────────────
        (re.compile(r"(?P<cause>.+?)\s+increases?\s+(?P<effect>.+)", re.I), 0.6, False),
        (re.compile(r"(?P<cause>.+?)\s+raises?\s+(?P<effect>.+)", re.I), 0.6, False),
        (re.compile(r"(?P<cause>.+?)\s+boosts?\s+(?P<effect>.+)", re.I), 0.6, False),
        (re.compile(r"(?P<cause>.+?)\s+promotes?\s+(?P<effect>.+)", re.I), 0.6, False),
        (re.compile(r"(?P<cause>.+?)\s+enhances?\s+(?P<effect>.+)", re.I), 0.6, False),
        # ── negative modulation ───────────────────────────────────────
        (re.compile(r"(?P<cause>.+?)\s+decreases?\s+(?P<effect>.+)", re.I), 0.6, True),
        (re.compile(r"(?P<cause>.+?)\s+lowers?\s+(?P<effect>.+)", re.I), 0.6, True),
        (re.compile(r"(?P<cause>.+?)\s+diminishes?\s+(?P<effect>.+)", re.I), 0.6, True),
        (re.compile(r"(?P<cause>.+?)\s+reduces?\s+(?P<effect>.+)", re.I), 0.6, True),
        # ── connective / discourse ────────────────────────────────────
        (re.compile(r"because\s+of\s+(?P<cause>.+?)\s*,\s+(?P<effect>.+)", re.I), 0.8, False),
        (re.compile(r"due\s+to\s+(?P<cause>.+?)\s*,\s+(?P<effect>.+)", re.I), 0.8, False),
        (re.compile(r"(?P<cause>.+?)\s*,?\s+therefore\s+(?P<effect>.+)", re.I), 0.75, False),
        (re.compile(r"(?P<cause>.+?)\s*,?\s+consequently\s+(?P<effect>.+)", re.I), 0.75, False),
        (re.compile(r"(?P<cause>.+?)\s*,?\s+thus\s+(?P<effect>.+)", re.I), 0.7, False),
        (re.compile(r"(?P<cause>.+?)\s*,?\s+so\s+(?P<effect>.+)", re.I), 0.65, False),
        (re.compile(r"(?P<cause>.+?)\s+(?:and\s+)?(?:thereby|hence)\s+(?P<effect>.+)", re.I), 0.7, False),
        # ── interrogative (implicit causal query) ─────────────────────
        (
            re.compile(
                r"[Ww]hy\s+(?:does|do|did|is|are|was|were|would|could|should|might)\s+"
                r"(?P<effect>.+?)(?:\?|$)",
                re.I,
            ),
            0.75,
            False,
            "unknown_cause",
        ),
    ]

    _CROSS_SENTENCE: List["re.Pattern[str]"] = [
        re.compile(
            r"^(?:this|that|it)\s+(?:led\s+to|caused|resulted\s+in|"
            r"produced|triggered|meant)\s+(?P<effect>.+)", re.I,
        ),
        re.compile(r"^as\s+a\s+result\s*,\s*(?P<effect>.+)", re.I),
        re.compile(r"^consequently\s*,\s*(?P<effect>.+)", re.I),
        re.compile(r"^therefore\s*,\s*(?P<effect>.+)", re.I),
        re.compile(r"^thus\s*,\s*(?P<effect>.+)", re.I),
        re.compile(r"^hence\s*,\s*(?P<effect>.+)", re.I),
    ]

    # ----------------------------------------------------------------

    def extract(self, text: str, source: str = "") -> List[CausalEdge]:
        """Extract causal edges from free text."""
        edges: List[CausalEdge] = []
        sentences = self._split_sentences(text)
        prev_subject = ""

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            candidates: List[Tuple[int, int, CausalEdge]] = []
            for item in self._PATTERNS:
                pattern, strength, inhibitory = item[0], item[1], item[2]
                fixed_cause = item[3] if len(item) == 4 else None
                for m in pattern.finditer(sent):
                    if fixed_cause == "unknown_cause":
                        cause = self._clean_entity("unknown_cause")
                        effect = self._clean_entity(m.group("effect"))
                    else:
                        cause = self._clean_entity(m.group("cause"))
                        effect = self._clean_entity(m.group("effect"))
                    if cause and effect and cause != effect:
                        candidates.append(
                            (
                                m.start(),
                                m.end(),
                                CausalEdge(
                                    cause=cause,
                                    effect=effect,
                                    strength=strength,
                                    inhibitory=inhibitory,
                                    source=source,
                                ),
                            )
                        )

            candidates.sort(key=lambda x: (-x[2].strength, x[0]))
            chosen: List[Tuple[int, int, CausalEdge]] = []
            for start, end, edge in candidates:
                if any(
                    not (end <= os or start >= oe)
                    for os, oe, _ in chosen
                ):
                    continue
                chosen.append((start, end, edge))
            chosen.sort(key=lambda x: x[0])

            matched = bool(chosen)
            if matched:
                for _, _, edge in chosen:
                    edges.append(edge)
                first = chosen[0][2]
                prev_subject = (
                    first.effect if first.cause == "unknown_cause" else first.cause
                )

            if not matched and prev_subject:
                for ref_pat in self._CROSS_SENTENCE:
                    ref_m = ref_pat.search(sent)
                    if ref_m:
                        effect = self._clean_entity(ref_m.group("effect"))
                        if effect and effect != prev_subject:
                            edges.append(CausalEdge(
                                cause=prev_subject, effect=effect,
                                strength=0.6, source=source,
                            ))
                            matched = True
                        break

            if not matched:
                prev_subject = self._extract_subject(sent) or prev_subject

        return edges

    def extract_from_conversation(
        self, history: List[Dict[str, Any]],
    ) -> List[CausalEdge]:
        """Extract causal edges from a conversation turn list.

        Each entry should have ``role`` and ``content`` keys.
        """
        edges: List[CausalEdge] = []
        for entry in history:
            content = entry.get("content", "")
            role = entry.get("role", "unknown")
            if content:
                edges.extend(
                    self.extract(content, source=f"conversation:{role}")
                )
        return edges

    # -- text helpers ----------------------------------------------------

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        return re.split(r"(?<=[.!?])\s+", text.strip())

    @staticmethod
    def _clean_entity(text: str) -> str:
        text = text.strip().rstrip(".,;:!?")
        text = re.sub(r"^(?:the|a|an)\s+", "", text, flags=re.I)
        text = re.sub(r"\s+", " ", text)
        return text.strip().lower()

    @staticmethod
    def _extract_subject(sentence: str) -> str:
        """Rough heuristic to grab the first noun-like phrase."""
        m = re.match(
            r"^(?:the|a|an)?\s*(.+?)"
            r"(?:\s+(?:is|was|has|had|does|did|will|would|can|could|"
            r"may|might|should)\b)",
            sentence, re.I,
        )
        if m:
            return CausalExtractor._clean_entity(m.group(1))
        words = sentence.split()
        if words:
            return CausalExtractor._clean_entity(" ".join(words[:3]))
        return ""


# ---------------------------------------------------------------------------
# CausalReasoner — question answering
# ---------------------------------------------------------------------------

class CausalReasoner:
    """Answer causal questions using the causal graph.

    Query types detected automatically:
    - "Why X?"                  → backward_chain(X)
    - "What caused X?"          → all_causes(X)
    - "What if not X?"          → counterfactual(X)
    - "What would happen if X?" → intervene(X)
    - "Does X cause Y?"         → find_path(X, Y)
    - "What are the effects of X?" → forward_chain(X)
    """

    _QUERY_PATTERNS: List[Tuple["re.Pattern[str]", str]] = [
        # -- chain --
        (re.compile(
            r"identify\s+(?:the\s+)?(?:main\s+)?(?:a\s+)?(?:plausible\s+)?causal\s+chain\s*(?:leading\s+to\s+|that\s+leads?\s+to\s+|for\s+|of\s+)?(?P<target>.*?)\s*\??\s*$",
            re.I,
        ), "chain"),
        (re.compile(
            r"what\s+(?:is\s+the\s+)?causal\s+chain\s+(?:leading\s+to\s+|for\s+|of\s+)?(?P<target>.+?)\s*\??\s*$",
            re.I,
        ), "chain"),
        (re.compile(
            r"causal\s+chain\s+(?:that\s+)?(?:links?|leads?\s+to|connects?|explains?)\s+(?P<target>.+?)\s*\??\s*$",
            re.I,
        ), "chain"),
        (re.compile(
            r"trace\s+the\s+(?:causal\s+)?chain\s+(?:leading\s+to\s+|for\s+|of\s+)?(?P<target>.+?)\s*\??\s*$",
            re.I,
        ), "chain"),
        (re.compile(
            r"causal\s+chain\s+for\s+(?P<target>.+?)\s*\??\s*$",
            re.I,
        ), "chain"),
        (re.compile(
            r"(?:plausible|typical)\s+causal\s+chain\s*(?:for\s+|of\s+)?(?P<target>.*?)\s*\??\s*$",
            re.I,
        ), "chain"),
        (re.compile(
            r"(?:policy|reaction)\s+(?:chain|reaction)\s*(?:for\s+|of\s+)?(?P<target>.*?)\s*\??\s*$",
            re.I,
        ), "chain"),
        (re.compile(
            r"chain\s+(?:for|of|leading|from)\s+(?P<target>.+?)\s*\??\s*$",
            re.I,
        ), "chain"),

        # -- why --
        (re.compile(
            r"why\s+(?:did|does|do|is|was|were|has|had|have)\s+"
            r"(?P<target>.+?)(?:\s+happen(?:ed)?|\s+occur(?:red)?)?"
            r"\s*\??\s*$", re.I,
        ), "why"),
        (re.compile(r"why\s+(?P<target>.+?)\s*\??\s*$", re.I), "why"),

        # -- what caused --
        (re.compile(
            r"what\s+(?:caused|causes|has\s+caused)\s+"
            r"(?P<target>.+?)\s*\??\s*$", re.I,
        ), "what_caused"),

        # -- counterfactual --
        (re.compile(
            r"what\s+if\s+(?:there\s+(?:was|were)\s+no|not?|without)\s+"
            r"(?P<target>.+?)\s*\??\s*$", re.I,
        ), "counterfactual"),
        (re.compile(
            r"what\s+if\s+(?P<target>.+?)\s+"
            r"(?:hadn't|had\s+not|didn't|did\s+not)\s+"
            r"(?:happened?|occurred?|existed?)\s*\??\s*$", re.I,
        ), "counterfactual"),
        (re.compile(
            r"without\s+(?P<target>.+?)\s*,?\s*(?:what|how)",
            re.I,
        ), "counterfactual"),

        # -- intervention --
        (re.compile(
            r"what\s+(?:would|will)\s+happen\s+if\s+(?:we\s+)?"
            r"(?P<target>.+?)\s*\??\s*$", re.I,
        ), "intervention"),
        (re.compile(
            r"what\s+happens?\s+(?:if|when)\s+(?:we\s+)?"
            r"(?P<target>.+?)\s*\??\s*$", re.I,
        ), "intervention"),

        # -- path check --
        (re.compile(
            r"(?:does|do|did|can|could|would)\s+(?P<cause>.+?)\s+"
            r"(?:cause|lead\s+to|result\s+in|produce)\s+"
            r"(?P<effect>.+?)\s*\??\s*$", re.I,
        ), "path_check"),
        (re.compile(
            r"is\s+(?:there\s+)?(?:a\s+)?(?:causal\s+)?"
            r"(?:link|connection|relationship|path)\s+"
            r"(?:between|from)\s+(?P<cause>.+?)\s+(?:and|to)\s+"
            r"(?P<effect>.+?)\s*\??\s*$", re.I,
        ), "path_check"),

        # -- effects --
        (re.compile(
            r"(?:what\s+are\s+)?(?:the\s+)?effects?\s+of\s+"
            r"(?P<target>.+?)\s*\??\s*$", re.I,
        ), "effects"),
        (re.compile(
            r"what\s+does\s+(?P<target>.+?)\s+"
            r"(?:cause|lead\s+to|result\s+in|produce|affect)"
            r"\s*\??\s*$", re.I,
        ), "effects"),
    ]

    def __init__(self) -> None:
        self._graph = CausalGraph()
        self._extractor = CausalExtractor()
        self._query_count = 0
        self._seed_causal_knowledge()

    def _seed_causal_knowledge(self) -> None:
        """Seed fundamental causal relationships across domains."""
        causal_chains: Dict[str, List[Tuple[str, float]]] = {
            # Physics fundamentals
            "force": [("acceleration", 0.95), ("momentum_change", 0.9), ("deformation", 0.7)],
            "heat": [("temperature_rise", 0.9), ("expansion", 0.8), ("evaporation", 0.75)],
            "gravity": [("attraction", 0.99), ("orbital_motion", 0.85), ("weight", 0.95), ("tides", 0.8)],
            "pressure": [("flow", 0.85), ("deformation", 0.7), ("boiling_point_change", 0.75)],
            "friction": [("heat", 0.85), ("wear", 0.8), ("resistance", 0.9)],
            "voltage": [("current", 0.9), ("electric_field", 0.85)],
            "current": [("magnetic_field", 0.85), ("heating", 0.8)],
            "nuclear_fission": [("energy", 0.95), ("radiation", 0.9), ("heat", 0.9)],
            "combustion": [("carbon_dioxide", 0.9), ("heat", 0.95), ("water_vapor", 0.85)],

            # Chemistry
            "oxidation": [("rust", 0.85), ("energy_release", 0.7)],
            "acid": [("corrosion", 0.8), ("ph_decrease", 0.95)],
            "catalyst": [("reaction_speed_increase", 0.9)],

            # Biology — health and disease
            "smoking": [("lung_cancer", 0.85), ("heart_disease", 0.8), ("emphysema", 0.8), ("stroke", 0.7)],
            "obesity": [("diabetes", 0.75), ("heart_disease", 0.75), ("joint_problems", 0.7)],
            "high_blood_pressure": [("stroke", 0.8), ("heart_attack", 0.75), ("kidney_damage", 0.7)],
            "high_cholesterol": [("atherosclerosis", 0.8)],
            "atherosclerosis": [("heart_attack", 0.85), ("stroke", 0.8)],
            "bacteria": [("infection", 0.85)],
            "virus": [("infection", 0.85)],
            "infection": [("immune_response", 0.95), ("inflammation", 0.85), ("fever", 0.8)],
            "inflammation": [("pain", 0.8), ("tissue_damage", 0.75), ("swelling", 0.85)],
            "mutation": [("genetic_variation", 0.9), ("evolution", 0.7), ("cancer_risk", 0.5)],
            "dehydration": [("fatigue", 0.8), ("organ_failure", 0.6), ("confusion", 0.7)],
            "malnutrition": [("immune_weakness", 0.8), ("growth_stunting", 0.75)],
            "radiation_exposure": [("dna_damage", 0.85), ("cancer", 0.7)],
            "sleep_deprivation": [("cognitive_impairment", 0.85), ("immune_weakness", 0.75)],
            "chronic_stress": [("immune_suppression", 0.75), ("depression", 0.65), ("heart_disease", 0.6)],
            "vaccination": [("immunity", 0.85), ("disease_prevention", 0.8)],
            "exercise": [("fitness", 0.8), ("weight_loss", 0.7), ("muscle_growth", 0.75), ("endorphin_release", 0.8)],
            "alcohol": [("liver_damage", 0.75), ("impaired_judgment", 0.8)],
            "aging": [("cell_deterioration", 0.8), ("cognitive_decline", 0.6), ("bone_density_loss", 0.7)],

            # Biology — processes
            "photosynthesis": [("glucose_production", 0.9), ("oxygen_release", 0.9)],
            "respiration": [("energy", 0.9), ("carbon_dioxide", 0.85)],
            "dna_replication": [("cell_division", 0.9)],
            "natural_selection": [("evolution", 0.9), ("adaptation", 0.85)],
            "pollination": [("fruit_production", 0.9), ("seed_formation", 0.85)],

            # Nutrition
            "protein": [("muscle_repair", 0.85), ("cell_growth", 0.8)],
            "calcium": [("bone_strength", 0.85)],
            "iron_deficiency": [("anemia", 0.85), ("fatigue", 0.8)],
            "vitamin_c": [("immune_function", 0.8), ("collagen_production", 0.75)],
            "vitamin_d": [("bone_health", 0.85), ("immune_function", 0.75)],

            # Environmental
            "deforestation": [("habitat_loss", 0.85), ("soil_erosion", 0.8), ("carbon_increase", 0.8)],
            "carbon_increase": [("greenhouse_effect", 0.85)],
            "greenhouse_effect": [("global_warming", 0.85)],
            "global_warming": [("ice_melting", 0.8), ("sea_level_rise", 0.8), ("extreme_weather", 0.75)],
            "sea_level_rise": [("coastal_flooding", 0.85), ("habitat_loss", 0.7)],
            "pollution": [("disease", 0.7), ("ecosystem_damage", 0.8), ("water_contamination", 0.75)],
            "drought": [("crop_failure", 0.8), ("water_shortage", 0.9), ("famine", 0.65)],
            "overfishing": [("species_decline", 0.8), ("ecosystem_collapse", 0.65)],
            "urbanization": [("habitat_loss", 0.75), ("air_pollution", 0.7)],

            # Earth science
            "tectonic_movement": [("earthquake", 0.85), ("mountain_formation", 0.8)],
            "earthquake": [("tsunami", 0.6), ("structural_damage", 0.85)],
            "volcanic_eruption": [("ash_cloud", 0.9), ("lava_flow", 0.9), ("climate_cooling", 0.6)],

            # Economics
            "inflation": [("purchasing_power_decrease", 0.9), ("interest_rate_rise", 0.7)],
            "unemployment": [("poverty", 0.7), ("crime_increase", 0.5)],
            "investment": [("economic_growth", 0.75), ("job_creation", 0.65)],
            "supply_increase": [("price_decrease", 0.8)],
            "demand_increase": [("price_increase", 0.8)],
            "interest_rate_increase": [("borrowing_decrease", 0.8), ("saving_increase", 0.7)],
            "money_printing": [("inflation", 0.75)],
            "trade": [("economic_growth", 0.7), ("specialization", 0.75)],
            "war": [("destruction", 0.9), ("displacement", 0.85), ("economic_decline", 0.8)],
            "innovation": [("economic_growth", 0.75), ("job_creation", 0.6), ("productivity_increase", 0.8)],
            "automation": [("job_displacement", 0.7), ("productivity_increase", 0.8)],
            "corruption": [("economic_inequality", 0.7), ("institutional_erosion", 0.65)],

            # Psychology & cognition
            "stress": [("anxiety", 0.8), ("health_decline", 0.65), ("cortisol_release", 0.85)],
            "fear": [("adrenaline_release", 0.85), ("fight_or_flight", 0.9)],
            "reward": [("dopamine_release", 0.85), ("motivation", 0.75)],
            "isolation": [("depression", 0.65), ("loneliness", 0.8)],
            "trauma": [("ptsd", 0.6), ("anxiety", 0.7)],
            "learning": [("neural_pathway_formation", 0.85), ("skill_acquisition", 0.8)],
            "repetition": [("memory_consolidation", 0.8), ("habit_formation", 0.75)],
            "sleep": [("memory_consolidation", 0.8), ("tissue_repair", 0.8), ("rest", 0.9)],

            # Technology
            "bandwidth_increase": [("latency_decrease", 0.8), ("throughput_increase", 0.9)],
            "cache_miss": [("latency_increase", 0.85), ("load_increase", 0.7)],
            "encryption": [("data_security", 0.9)],
            "parallel_processing": [("speed_improvement", 0.8)],

            # Social
            "education": [("income_increase", 0.7), ("health_improvement", 0.6), ("knowledge", 0.85)],
            "poverty": [("limited_healthcare_access", 0.75), ("food_insecurity", 0.7)],
            "inequality": [("social_unrest", 0.6), ("reduced_mobility", 0.65)],
            "cooperation": [("success", 0.7), ("trust_building", 0.75)],
            "practice": [("skill_improvement", 0.85)],
        }
        for cause, effects in causal_chains.items():
            for effect, strength in effects:
                self._graph.add_edge(cause, effect, strength=strength, source="common_knowledge")

    @property
    def graph(self) -> CausalGraph:
        return self._graph

    # -- ingestion -------------------------------------------------------

    def ingest(self, text: str, source: str = "") -> int:
        """Extract and add causal relationships from text.

        Returns the number of edges added.
        """
        edges = self._extractor.extract(text, source=source)
        for e in edges:
            self._graph.add_edge(
                e.cause, e.effect, e.strength,
                mechanism=e.mechanism, confidence=e.confidence,
                source=e.source, inhibitory=e.inhibitory,
            )
        return len(edges)

    def ingest_conversation(self, history: List[Dict[str, Any]]) -> int:
        """Extract causal relationships from conversation turns."""
        edges = self._extractor.extract_from_conversation(history)
        for e in edges:
            self._graph.add_edge(
                e.cause, e.effect, e.strength,
                mechanism=e.mechanism, confidence=e.confidence,
                source=e.source, inhibitory=e.inhibitory,
            )
        return len(edges)

    def add_claim(
        self,
        cause: str,
        effect: str,
        strength: float = 0.7,
        mechanism: str = "",
        inhibitory: bool = False,
    ) -> None:
        """Explicitly add a single causal relationship."""
        self._graph.add_edge(
            cause, effect, strength,
            mechanism=mechanism, inhibitory=inhibitory,
        )

    # -- querying --------------------------------------------------------

    def query(self, question: str) -> CausalResult:
        """Answer a causal question.

        Detects query type, runs the appropriate graph analysis, and
        returns a structured ``CausalResult`` with an explanation.
        """
        self._query_count += 1
        qtype, entities = self._classify_query(question)

        handlers = {
            "chain": lambda: self._handle_chain(entities.get("target", "")),
            "why": lambda: self._handle_why(entities.get("target", "")),
            "what_caused": lambda: self._handle_what_caused(entities.get("target", "")),
            "counterfactual": lambda: self._handle_counterfactual(entities.get("target", "")),
            "intervention": lambda: self._handle_intervention(entities.get("target", "")),
            "path_check": lambda: self._handle_path_check(
                entities.get("cause", ""), entities.get("effect", ""),
            ),
            "effects": lambda: self._handle_effects(entities.get("target", "")),
        }
        handler = handlers.get(qtype)
        if handler:
            return handler()

        return CausalResult(
            query_type="unknown", answered=False,
            explanation=(
                f"Could not determine the type of causal question: "
                f"'{question}'"
            ),
            chains=[], confidence=0.0,
        )

    def intervene(self, do_variable: str, value: Any = True,
                  observe: Optional[str] = None, max_depth: int = 15) -> Dict[str, Any]:
        """
        Approximate do-calculus: P(Y | do(X=v)).
        Cuts all incoming edges to X, sets X=v, propagates effects.
        """
        do_key = _normalize(do_variable)
        resolved = self._resolve_node(do_key) or do_key

        saved_incoming: List[Tuple[str, CausalEdge]] = []
        for parent, edges in list(self._graph._forward.items()):
            removed = [e for e in edges if e.effect == resolved]
            if removed:
                self._graph._forward[parent] = [e for e in edges if e.effect != resolved]
                saved_incoming.extend((parent, e) for e in removed)
        saved_backward = list(self._graph._backward.get(resolved, []))
        self._graph._backward[resolved] = []

        effects = self._propagate_from(resolved, max_depth=max_depth)

        for parent, edge in saved_incoming:
            self._graph._forward[parent].append(edge)
        self._graph._backward[resolved] = saved_backward

        observe_key = _normalize(observe) if observe else None
        result: Dict[str, Any] = {
            "intervention": f"do({do_variable}={value})",
            "direct_effects": [],
            "indirect_effects": [],
            "total_effect_on_target": 0.0,
        }

        for node, info in effects.items():
            entry = {"variable": node, "strength": info["strength"], "path": info.get("path", [])}
            if info.get("depth", 0) <= 1:
                result["direct_effects"].append(entry)
            else:
                result["indirect_effects"].append(entry)
            if observe_key and node == observe_key:
                result["total_effect_on_target"] = info["strength"]

        return result

    def _propagate_from(self, source: str, max_depth: int = 15) -> Dict[str, Any]:
        """BFS propagation of causal effects from source node."""
        effects: Dict[str, Any] = {}
        queue: deque[Tuple[str, float, int, List[str]]] = deque()
        queue.append((source, 1.0, 0, [source]))
        visited: Set[str] = {source}

        while queue:
            node, strength, depth, path = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in self._graph._forward.get(node, []):
                child = edge.effect
                if child in visited:
                    continue
                visited.add(child)
                edge_strength = abs(edge.effective_strength)
                propagated = strength * edge_strength
                if propagated > 0.01:
                    new_path = path + [child]
                    effects[child] = {
                        "strength": round(propagated, 4),
                        "depth": depth + 1,
                        "path": new_path,
                    }
                    queue.append((child, propagated, depth + 1, new_path))

        return effects

    def counterfactual(self, premise: str, condition: str,
                       max_depth: int = 15) -> Dict[str, Any]:
        """
        What would happen if <condition> were different?
        Compares actual world vs counterfactual world.

        Resolution strategy:
        1. Try to resolve premise/condition as graph nodes directly.
        2. If premise doesn't resolve, find the best root node in the graph
           (the node with the most downstream reach) as the propagation source.
        3. If condition doesn't resolve, find the node whose removal causes
           the most disruption among the graph's interior nodes.
        """
        premise_key = _normalize(premise)
        condition_key = _normalize(condition)
        resolved_premise = self._resolve_node(premise_key)
        resolved_condition = self._resolve_node(condition_key)

        all_nodes = list(self._graph._nodes.keys())

        if not resolved_premise:
            best_root, best_reach = None, -1
            for n in all_nodes:
                reach = len(self._graph._bfs_reachable_forward(n))
                if reach > best_reach:
                    best_root, best_reach = n, reach
            resolved_premise = best_root or (all_nodes[0] if all_nodes else premise_key)

        if not resolved_condition:
            interior = [
                n for n in all_nodes
                if self._graph._forward.get(n) and self._graph._backward.get(n)
            ]
            candidates = interior or [
                n for n in all_nodes if n != resolved_premise
            ]
            if candidates:
                best_cond, best_disruption = candidates[0], -1.0
                for n in candidates:
                    downstream = self._graph._bfs_reachable_forward(n) - {n}
                    if len(downstream) > best_disruption:
                        best_cond, best_disruption = n, len(downstream)
                resolved_condition = best_cond
            else:
                resolved_condition = condition_key

        actual = self._propagate_from(resolved_premise, max_depth=max_depth)

        cf_effects: Dict[str, Any] = {}
        saved_forward = list(self._graph._forward.get(resolved_condition, []))
        saved_backward_refs: List[Tuple[str, CausalEdge]] = []
        for parent, edges in self._graph._forward.items():
            for e in edges:
                if e.effect == resolved_condition:
                    saved_backward_refs.append((parent, e))

        self._graph._forward[resolved_condition] = []
        for parent, edge in saved_backward_refs:
            self._graph._forward[parent] = [
                e for e in self._graph._forward[parent] if e.effect != resolved_condition
            ]

        cf_effects = self._propagate_from(resolved_premise, max_depth=max_depth)

        self._graph._forward[resolved_condition] = saved_forward
        for parent, edge in saved_backward_refs:
            self._graph._forward[parent].append(edge)

        differences: Dict[str, Dict[str, float]] = {}
        all_effect_nodes = set(list(actual.keys()) + list(cf_effects.keys()))
        for node in all_effect_nodes:
            actual_str = actual.get(node, {}).get("strength", 0.0)
            cf_str = cf_effects.get(node, {}).get("strength", 0.0)
            if abs(actual_str - cf_str) > 0.001:
                differences[node] = {
                    "actual": actual_str,
                    "counterfactual": cf_str,
                    "difference": round(actual_str - cf_str, 4),
                }

        if not differences and resolved_condition in actual:
            downstream = self._graph._bfs_reachable_forward(resolved_condition) - {resolved_condition}
            for dn in downstream:
                if dn in actual:
                    differences[dn] = {
                        "actual": actual[dn]["strength"],
                        "counterfactual": 0.0,
                        "difference": round(actual[dn]["strength"], 4),
                    }
            if resolved_condition in actual:
                differences[resolved_condition] = {
                    "actual": actual[resolved_condition]["strength"],
                    "counterfactual": 0.0,
                    "difference": round(actual[resolved_condition]["strength"], 4),
                }

        return {
            "premise": resolved_premise,
            "condition_removed": resolved_condition,
            "affected_variables": differences,
            "total_disruption": round(
                sum(abs(d["difference"]) for d in differences.values()), 4
            ),
        }

    def explain_why(self, target: str) -> str:
        """Natural-language explanation of why *target* happened."""
        return self._handle_why(target).explanation

    def explain_what_if(self, condition: str) -> str:
        """Natural-language counterfactual analysis."""
        return self._handle_counterfactual(condition).explanation

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "nodes": self._graph.node_count,
            "edges": self._graph.edge_count,
            "roots": len(self._graph.roots),
            "leaves": len(self._graph.leaves),
            "queries_answered": self._query_count,
        }

    # -- query classification --------------------------------------------

    def _classify_query(
        self, question: str,
    ) -> Tuple[str, Dict[str, str]]:
        question = question.strip()
        for pattern, qtype in self._QUERY_PATTERNS:
            m = pattern.search(question)
            if m:
                entities: Dict[str, str] = {}
                gd = m.groupdict()
                for key in ("target", "cause", "effect"):
                    if key in gd and gd[key]:
                        entities[key] = CausalExtractor._clean_entity(gd[key])
                return qtype, entities
        if re.search(r"\bchain\b", question, re.I):
            target = re.sub(
                r"(?i)^.*?chain\s*(?:for|of|leading\s+to)?\s*", "", question,
            ).strip().rstrip("?").strip()
            if not target:
                target = re.sub(r"(?i)\s*\(?simplified\)?\s*\??$", "", question).strip()
            return "chain", {"target": CausalExtractor._clean_entity(target) if target else "general"}
        return "unknown", {}

    # -- fuzzy node resolution -------------------------------------------

    @staticmethod
    def _word_overlap_score(
        query_tokens: Set[str], node_name: str,
    ) -> float:
        node_tokens = set(node_name.replace("_", " ").lower().split())
        if not node_tokens or not query_tokens:
            return 0.0
        overlap = len(query_tokens & node_tokens)
        return overlap / min(len(query_tokens), len(node_tokens))

    def _resolve_node(
        self,
        name: str,
        prefer_effects: bool = False,
        query_verbs: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Match *name* to an existing graph node, with fuzzy fallback.

        Parameters
        ----------
        prefer_effects:
            When ``True`` (used for "why" questions), nodes that have
            incoming edges (i.e. they are *effects*) receive a scoring
            bonus so the resolver picks the effect-end of a causal chain.
        query_verbs:
            Verbs extracted from the question (e.g. {"melt", "worsen"}).
            Nodes whose name contains one of these verbs get a bonus.
        """
        key = _normalize(name)
        if self._graph.has_node(key):
            return key

        for n in self._graph._nodes:
            if key in n or n in key:
                return n

        query_tokens = set(key.replace("_", " ").split())
        verbs = query_verbs or set()

        best: Optional[str] = None
        best_score = 0.0
        for n in self._graph._nodes:
            base_score = self._word_overlap_score(query_tokens, n)

            score = base_score
            if base_score > 0:
                if prefer_effects and self._graph._backward.get(n):
                    score += 0.25
                if prefer_effects and not self._graph._forward.get(n):
                    score += 0.15

                if verbs:
                    n_words = set(n.replace("_", " ").lower().split())
                    if verbs & n_words:
                        score += 0.20

            if score > best_score:
                best, best_score = n, score

        return best if best_score > 0 else None

    # -- handler implementations -----------------------------------------

    @staticmethod
    def _extract_verbs(text: str) -> Set[str]:
        """Pull likely verbs from a short question fragment."""
        _COMMON_VERBS = {
            "melt", "form", "decline", "worsen", "rise", "fall", "grow",
            "shrink", "increase", "decrease", "change", "spread", "fail",
            "break", "burn", "freeze", "evaporate", "collapse", "expand",
            "flow", "heat", "cool", "rust", "erode", "flood", "dry",
        }
        words = set(re.sub(r"[^a-z\s]", "", text.lower()).split())
        return words & _COMMON_VERBS

    def _resolve_why_target(self, target: str) -> Optional[str]:
        """Try multiple search strategies to resolve a 'why' question target.

        Strategy order:
        1. Direct resolution with effect-preference.
        2. Individual significant words from the target.
        3. Last noun+verb bigram (e.g. "ice melt" → "ice_melt").
        """
        _STOP = {
            "the", "a", "an", "is", "are", "was", "were", "do", "does",
            "did", "has", "have", "had", "it", "its", "this", "that",
            "be", "been", "being", "so", "to", "of", "in", "on", "for",
            "and", "or", "not", "no", "but", "if", "then", "than",
        }
        verbs = self._extract_verbs(target)

        node = self._resolve_node(
            target, prefer_effects=True, query_verbs=verbs,
        )
        if node:
            return node

        words = [
            w for w in re.sub(r"[^a-z\s]", "", target.lower()).split()
            if w not in _STOP and len(w) > 2
        ]

        for word in words:
            node = self._resolve_node(
                word, prefer_effects=True, query_verbs=verbs,
            )
            if node:
                return node

        if len(words) >= 2:
            bigram = f"{words[-2]}_{words[-1]}"
            node = self._resolve_node(
                bigram, prefer_effects=True, query_verbs=verbs,
            )
            if node:
                return node

        return None

    def _handle_chain(self, target: str) -> CausalResult:
        """Handle 'identify the causal chain leading to X' questions.

        Tries backward chain first (root causes → target), then forward
        chain from the resolved node if no backward chains exist.
        """
        node = self._resolve_why_target(target)
        if not node:
            return CausalResult(
                query_type="chain", answered=False,
                explanation=f"No causal information found for '{target}'.",
                chains=[], confidence=0.0,
            )

        chains = self._graph.backward_chain(node, max_depth=15)
        if chains:
            parts = [f"Causal chain leading to '{node}':"]
            for idx, chain in enumerate(chains[:10], 1):
                chain_desc = " → ".join(chain.nodes)
                parts.append(
                    f"\n  {idx}. {chain_desc} "
                    f"(strength {abs(chain.total_strength):.2f})"
                )
            if len(chains) > 10:
                parts.append(f"\n  … and {len(chains) - 10} more chain(s).")
            best_conf = max(abs(c.total_strength) for c in chains)
            return CausalResult(
                query_type="chain", answered=True,
                explanation="\n".join(parts), chains=chains,
                confidence=round(best_conf, 4),
            )

        chains = self._graph.forward_chain(node, max_depth=15)
        if chains:
            parts = [f"Causal chain from '{node}':"]
            for idx, chain in enumerate(chains[:10], 1):
                chain_desc = " → ".join(chain.nodes)
                parts.append(
                    f"\n  {idx}. {chain_desc} "
                    f"(strength {abs(chain.total_strength):.2f})"
                )
            if len(chains) > 10:
                parts.append(f"\n  … and {len(chains) - 10} more chain(s).")
            best_conf = max(abs(c.total_strength) for c in chains)
            return CausalResult(
                query_type="chain", answered=True,
                explanation="\n".join(parts), chains=chains,
                confidence=round(best_conf * 0.8, 4),
            )

        return CausalResult(
            query_type="chain", answered=False,
            explanation=(
                f"'{node}' exists in the causal graph but has no "
                f"connected causal chains."
            ),
            chains=[], confidence=0.3,
        )

    def _handle_why(self, target: str) -> CausalResult:
        node = self._resolve_why_target(target)
        if not node:
            return CausalResult(
                query_type="why", answered=False,
                explanation=f"No causal information found for '{target}'.",
                chains=[], confidence=0.0,
            )

        chains = self._graph.backward_chain(node, max_depth=15)
        if chains:
            explanation = self._prose_why(node, chains)
            best_conf = max(abs(c.total_strength) for c in chains)
            return CausalResult(
                query_type="why", answered=True,
                explanation=explanation, chains=chains,
                confidence=round(best_conf, 4),
            )

        chains = self._graph.forward_chain(node, max_depth=15)
        if chains:
            explanation = self._prose_why_forward(node, chains)
            best_conf = max(abs(c.total_strength) for c in chains)
            return CausalResult(
                query_type="why", answered=True,
                explanation=explanation, chains=chains,
                confidence=round(best_conf * 0.8, 4),
            )

        return CausalResult(
            query_type="why", answered=False,
            explanation=(
                f"'{node}' exists in the causal graph but has no "
                f"connected causal chains."
            ),
            chains=[], confidence=0.3,
        )

    def _handle_what_caused(self, target: str) -> CausalResult:
        node = self._resolve_node(target)
        if not node:
            return CausalResult(
                query_type="what_caused", answered=False,
                explanation=f"No causal information found for '{target}'.",
                chains=[], confidence=0.0,
            )
        causes = self._graph.all_causes(node, min_strength=0.1)
        chains = self._graph.backward_chain(node, max_depth=15)
        if not causes:
            return CausalResult(
                query_type="what_caused", answered=False,
                explanation=f"'{node}' has no known causes in the causal graph.",
                chains=[], confidence=0.5,
            )
        parts = [f"The causes of '{node}' (ranked by causal strength):"]
        for cause_name, strength in causes:
            parts.append(f"  - {cause_name}: strength {strength:.2f}")
        return CausalResult(
            query_type="what_caused", answered=True,
            explanation="\n".join(parts), chains=chains,
            confidence=round(causes[0][1] if causes else 0.0, 4),
        )

    def _handle_counterfactual(self, target: str) -> CausalResult:
        node = self._resolve_node(target)
        if not node:
            return CausalResult(
                query_type="counterfactual", answered=False,
                explanation=f"No causal information found for '{target}'.",
                chains=[], counterfactual=None, confidence=0.0,
            )
        cf = self._graph.counterfactual(node)
        return CausalResult(
            query_type="counterfactual", answered=True,
            explanation=cf.explanation, chains=[],
            counterfactual=cf, confidence=cf.confidence,
        )

    def _handle_intervention(self, target: str) -> CausalResult:
        node = self._resolve_node(target)
        if not node:
            node = _normalize(target)
        iv = self._graph.intervene(node)
        chains = self._graph.forward_chain(node, max_depth=15)
        return CausalResult(
            query_type="intervention", answered=True,
            explanation=iv.explanation, chains=chains,
            counterfactual=iv, confidence=iv.confidence,
        )

    def _handle_path_check(self, cause: str, effect: str) -> CausalResult:
        c_node = self._resolve_node(cause)
        e_node = self._resolve_node(effect)
        if not c_node or not e_node:
            missing = cause if not c_node else effect
            return CausalResult(
                query_type="path_check", answered=False,
                explanation=f"Node '{missing}' not found in causal graph.",
                chains=[], confidence=0.0,
            )
        path = self._graph.find_path(c_node, e_node)
        if path:
            return CausalResult(
                query_type="path_check", answered=True,
                explanation=(
                    f"Yes, '{c_node}' causes '{e_node}' via: "
                    f"{path.explanation} "
                    f"(strength {path.total_strength:.2f})"
                ),
                chains=[path],
                confidence=abs(path.total_strength),
            )
        return CausalResult(
            query_type="path_check", answered=True,
            explanation=(
                f"No causal path found from '{c_node}' to '{e_node}'."
            ),
            chains=[], confidence=0.8,
        )

    def _handle_effects(self, target: str) -> CausalResult:
        node = self._resolve_node(target)
        if not node:
            return CausalResult(
                query_type="effects", answered=False,
                explanation=f"No causal information found for '{target}'.",
                chains=[], confidence=0.0,
            )
        effects = self._graph.all_effects(node, min_strength=0.1)
        chains = self._graph.forward_chain(node, max_depth=15)
        if not effects:
            return CausalResult(
                query_type="effects", answered=False,
                explanation=f"'{node}' has no known downstream effects.",
                chains=[], confidence=0.5,
            )
        parts = [f"Effects of '{node}' (ranked by causal strength):"]
        for eff_name, strength in effects:
            parts.append(f"  - {eff_name}: strength {strength:.2f}")
        return CausalResult(
            query_type="effects", answered=True,
            explanation="\n".join(parts), chains=chains,
            confidence=round(effects[0][1] if effects else 0.0, 4),
        )

    # -- prose generation ------------------------------------------------

    @staticmethod
    def _prose_why(target: str, chains: List[CausalChain]) -> str:
        """Readable multi-paragraph explanation for 'why' queries."""
        if not chains:
            return f"No causal explanation found for '{target}'."

        parts = [f"'{target}' occurred because:"]

        root_map: Dict[str, List[CausalChain]] = defaultdict(list)
        for chain in chains:
            root = chain.nodes[0] if chain.nodes else "unknown"
            root_map[root].append(chain)

        ranked = sorted(
            root_map.items(),
            key=lambda kv: max(abs(c.total_strength) for c in kv[1]),
            reverse=True,
        )

        for idx, (root, root_chains) in enumerate(ranked, 1):
            best = max(root_chains, key=lambda c: abs(c.total_strength))
            strength_str = f"{abs(best.total_strength):.2f}"

            if len(best.nodes) == 2:
                parts.append(
                    f"\n  {idx}. '{root}' directly caused '{target}' "
                    f"(strength {strength_str})."
                )
            else:
                chain_desc = " → ".join(best.nodes)
                steps = len(best.nodes) - 1
                parts.append(
                    f"\n  {idx}. Root cause '{root}' led to '{target}' "
                    f"through {steps} step(s):"
                )
                parts.append(f"     {chain_desc}")
                parts.append(f"     Overall causal strength: {strength_str}")

            if len(root_chains) > 1:
                parts.append(
                    f"     ({len(root_chains)} distinct path(s) from "
                    f"this root cause)"
                )

        total_roots = len(root_map)
        if total_roots > 1:
            parts.append(
                f"\nIn total, {total_roots} independent root cause(s) "
                f"contribute to '{target}'."
            )

        return "\n".join(parts)

    @staticmethod
    def _prose_why_forward(source: str, chains: List[CausalChain]) -> str:
        """Explanation when the matched node is a root cause itself.

        Falls back to describing what *source* causes, since there are
        no backward chains to trace.
        """
        if not chains:
            return f"No causal explanation found for '{source}'."

        parts = [
            f"'{source}' is itself a root cause. "
            f"It leads to the following effects:"
        ]
        for idx, chain in enumerate(chains[:10], 1):
            chain_desc = " → ".join(chain.nodes)
            parts.append(
                f"\n  {idx}. {chain_desc} "
                f"(strength {abs(chain.total_strength):.2f})"
            )
        if len(chains) > 10:
            parts.append(f"\n  … and {len(chains) - 10} more chain(s).")
        return "\n".join(parts)
