"""NRS Reasoning — Inference Engine.

Forward chaining, backward chaining, and multi-hop path finding over the
CausalGraph with confidence propagation and provenance trails.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType

logger = logging.getLogger("nrs.reasoning-inference")

# Relations that propagate causally in forward direction
_FORWARD_RELATIONS = frozenset({
    RelationType.CAUSES, RelationType.PRODUCES, RelationType.ENABLES,
    RelationType.PRECEDES,
})

# Relations that propagate causally in backward direction (reverse of forward)
_BACKWARD_RELATIONS = frozenset({
    RelationType.CAUSES, RelationType.PRODUCES, RelationType.ENABLES,
    RelationType.REQUIRES,
})

# Inverse mapping for backward chaining
_INVERSE_RELATION: Dict[RelationType, RelationType] = {
    RelationType.CAUSES: RelationType.CAUSES,
    RelationType.PREVENTS: RelationType.PREVENTS,
    RelationType.REQUIRES: RelationType.REQUIRES,
    RelationType.ENABLES: RelationType.ENABLES,
    RelationType.PRODUCES: RelationType.PRODUCES,
    RelationType.INHIBITS: RelationType.INHIBITS,
}


@dataclass
class InferenceResult:
    """A single derived conclusion with full provenance."""
    conclusion: str
    confidence: float
    depth: int
    path: List[str]
    edges: List[GraphEdge]
    explanation: str = ""
    derived: bool = True

    def provenance_trail(self) -> List[str]:
        return [e.edge_id for e in self.edges]

    def natural_language(self) -> str:
        if not self.edges:
            return self.conclusion
        parts = []
        for e in self.edges:
            parts.append(f"{e.source} {e.relation.value} {e.target}")
        chain = " → ".join(parts)
        return f"{chain} (confidence: {self.confidence:.2f}, depth: {self.depth})"


@dataclass
class ChainStep:
    concept: str
    confidence: float
    depth: int
    path: List[str]
    edges: List[GraphEdge]


# ── Forward Chainer ──────────────────────────────────────────────────────────

class ForwardChainer:
    """Given a starting concept, derive all reachable conclusions via
    forward-propagating relations (causes, produces, enables, precedes).

    Confidence degrades multiplicatively along chains.
    """

    def __init__(self, graph: CausalGraph, max_depth: int = 5,
                 min_confidence: float = 0.1,
                 relations: Optional[Set[RelationType]] = None) -> None:
        self._graph = graph
        self._max_depth = max_depth
        self._min_confidence = min_confidence
        self._relations = relations or _FORWARD_RELATIONS

    def chain(self, start: str, max_results: int = 50) -> List[InferenceResult]:
        start = start.lower().strip()
        if not self._graph.has_node(start):
            return []

        results: List[InferenceResult] = []
        visited: Set[str] = {start}
        queue: deque[ChainStep] = deque()
        queue.append(ChainStep(
            concept=start, confidence=1.0, depth=0,
            path=[start], edges=[],
        ))

        while queue and len(results) < max_results:
            step = queue.popleft()
            if step.depth >= self._max_depth:
                continue

            for edge in self._graph.outgoing(step.concept):
                if edge.relation not in self._relations:
                    continue
                if edge.target in visited:
                    continue

                new_conf = step.confidence * edge.confidence
                if new_conf < self._min_confidence:
                    continue

                visited.add(edge.target)
                new_path = step.path + [edge.target]
                new_edges = step.edges + [edge]

                result = InferenceResult(
                    conclusion=edge.target,
                    confidence=new_conf,
                    depth=step.depth + 1,
                    path=new_path,
                    edges=new_edges,
                )
                results.append(result)

                queue.append(ChainStep(
                    concept=edge.target, confidence=new_conf,
                    depth=step.depth + 1, path=new_path, edges=new_edges,
                ))

        results.sort(key=lambda r: r.confidence, reverse=True)
        return results


# ── Backward Chainer ─────────────────────────────────────────────────────────

class BackwardChainer:
    """Given an effect, find all possible causes by traversing incoming edges.

    Answers: "What could cause X?" or "Why does X happen?"
    """

    def __init__(self, graph: CausalGraph, max_depth: int = 5,
                 min_confidence: float = 0.1,
                 relations: Optional[Set[RelationType]] = None) -> None:
        self._graph = graph
        self._max_depth = max_depth
        self._min_confidence = min_confidence
        self._relations = relations or _BACKWARD_RELATIONS

    def chain(self, goal: str, max_results: int = 50) -> List[InferenceResult]:
        goal = goal.lower().strip()
        if not self._graph.has_node(goal):
            return []

        results: List[InferenceResult] = []
        visited: Set[str] = {goal}
        queue: deque[ChainStep] = deque()
        queue.append(ChainStep(
            concept=goal, confidence=1.0, depth=0,
            path=[goal], edges=[],
        ))

        while queue and len(results) < max_results:
            step = queue.popleft()
            if step.depth >= self._max_depth:
                continue

            for edge in self._graph.incoming(step.concept):
                if edge.relation not in self._relations:
                    continue
                if edge.source in visited:
                    continue

                new_conf = step.confidence * edge.confidence
                if new_conf < self._min_confidence:
                    continue

                visited.add(edge.source)
                new_path = [edge.source] + step.path
                new_edges = [edge] + step.edges

                result = InferenceResult(
                    conclusion=edge.source,
                    confidence=new_conf,
                    depth=step.depth + 1,
                    path=new_path,
                    edges=new_edges,
                )
                results.append(result)

                queue.append(ChainStep(
                    concept=edge.source, confidence=new_conf,
                    depth=step.depth + 1, path=new_path, edges=new_edges,
                ))

        results.sort(key=lambda r: r.confidence, reverse=True)
        return results


# ── Path Finder ──────────────────────────────────────────────────────────────

class PathFinder:
    """Find reasoning paths between two concepts with confidence propagation.

    Uses BFS to find all paths up to max_depth, then ranks by confidence.
    """

    def __init__(self, graph: CausalGraph, max_depth: int = 6,
                 min_confidence: float = 0.05) -> None:
        self._graph = graph
        self._max_depth = max_depth
        self._min_confidence = min_confidence

    def find_paths(self, source: str, target: str,
                   max_paths: int = 10) -> List[InferenceResult]:
        source = source.lower().strip()
        target = target.lower().strip()

        if not self._graph.has_node(source) or not self._graph.has_node(target):
            return []
        if source == target:
            return [InferenceResult(
                conclusion=target, confidence=1.0, depth=0,
                path=[source], edges=[], explanation="Source equals target.",
            )]

        results: List[InferenceResult] = []
        queue: deque[ChainStep] = deque()
        queue.append(ChainStep(
            concept=source, confidence=1.0, depth=0,
            path=[source], edges=[],
        ))

        while queue and len(results) < max_paths:
            step = queue.popleft()
            if step.depth >= self._max_depth:
                continue

            for edge in self._graph.outgoing(step.concept):
                if edge.target in step.path:
                    continue

                new_conf = step.confidence * edge.confidence
                if new_conf < self._min_confidence:
                    continue

                new_path = step.path + [edge.target]
                new_edges = step.edges + [edge]

                if edge.target == target:
                    results.append(InferenceResult(
                        conclusion=target,
                        confidence=new_conf,
                        depth=step.depth + 1,
                        path=new_path,
                        edges=new_edges,
                    ))
                else:
                    queue.append(ChainStep(
                        concept=edge.target, confidence=new_conf,
                        depth=step.depth + 1, path=new_path, edges=new_edges,
                    ))

        results.sort(key=lambda r: r.confidence, reverse=True)
        return results

    def explain(self, source: str, target: str) -> str:
        paths = self.find_paths(source, target, max_paths=3)
        if not paths:
            return f"No reasoning path found between '{source}' and '{target}'."

        lines = [f"Found {len(paths)} path(s) from '{source}' to '{target}':"]
        for i, p in enumerate(paths):
            steps = []
            for e in p.edges:
                steps.append(f"{e.source} --[{e.relation.value}]--> {e.target}")
            chain_str = " → ".join(steps) if steps else "(direct)"
            lines.append(f"  Path {i+1} (confidence {p.confidence:.3f}): {chain_str}")
        return "\n".join(lines)


# ── Unified Inference API ────────────────────────────────────────────────────

class InferenceEngine:
    """Facade that combines forward chaining, backward chaining, and path
    finding into a single API.

    Supports:
    - forward(concept): what follows from this?
    - backward(concept): what could cause this?
    - connect(A, B): how does A relate to B?
    - derive(A, B): store derived edges back into the graph
    """

    def __init__(self, graph: CausalGraph, max_depth: int = 5,
                 min_confidence: float = 0.1) -> None:
        self._graph = graph
        self._forward = ForwardChainer(graph, max_depth, min_confidence)
        self._backward = BackwardChainer(graph, max_depth, min_confidence)
        self._pathfinder = PathFinder(graph, max_depth + 1, min_confidence * 0.5)

    def forward(self, concept: str, max_results: int = 20) -> List[InferenceResult]:
        return self._forward.chain(concept, max_results)

    def backward(self, concept: str, max_results: int = 20) -> List[InferenceResult]:
        return self._backward.chain(concept, max_results)

    def connect(self, source: str, target: str,
                max_paths: int = 5) -> List[InferenceResult]:
        return self._pathfinder.find_paths(source, target, max_paths)

    def explain(self, source: str, target: str) -> str:
        return self._pathfinder.explain(source, target)

    def derive_and_store(self, concept: str,
                         max_depth: int = 3,
                         min_confidence: float = 0.2) -> int:
        """Run forward chaining and store derived conclusions as new edges."""
        fwd = ForwardChainer(
            self._graph, max_depth=max_depth, min_confidence=min_confidence,
        )
        results = fwd.chain(concept, max_results=100)
        count = 0
        for r in results:
            if r.depth < 2:
                continue
            existing = self._graph.get_edge(
                concept, RelationType.CAUSES, r.conclusion,
            )
            if existing:
                continue
            self._graph.add_edge(
                source=concept, target=r.conclusion,
                relation=RelationType.CAUSES,
                confidence=r.confidence,
                domain=r.edges[0].domain if r.edges else "",
                evidence=f"Derived: {' → '.join(r.path)}",
                derived=True,
                provenance=r.provenance_trail(),
            )
            count += 1
        return count
