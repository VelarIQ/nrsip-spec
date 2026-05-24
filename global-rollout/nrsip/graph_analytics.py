"""NRS Graph Analytics — PageRank, community detection, and graph metrics.

Operates on the CausalGraph structure to compute:
- PageRank for fact importance scoring
- Community detection via label propagation (Louvain-like)
- Graph centrality metrics for identifying critical knowledge nodes
- Automatic topic/domain discovery from graph structure

All algorithms are implemented from scratch — no external graph libraries.
"""

from __future__ import annotations

import logging
import math
import random
from collections import Counter, defaultdict
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

logger = logging.getLogger("nrs.graph-analytics")

__all__ = [
    "GraphPageRank",
    "CommunityDetector",
    "GraphMetrics",
]


class GraphPageRank:
    """PageRank on a knowledge/causal graph.

    Nodes with many incoming edges from other high-rank nodes get higher scores.
    Used as a prior when multiple facts conflict — higher-rank facts win.
    """

    def __init__(self, damping: float = 0.85, max_iterations: int = 100,
                 tolerance: float = 1e-6):
        self.damping = damping
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self._scores: Dict[str, float] = {}
        self._converged_at: int = 0

    def compute(self, graph) -> Dict[str, float]:
        """Compute PageRank scores from a CausalGraph.

        Args:
            graph: Object with _nodes dict and _forward/_backward edge lists

        Returns:
            Dict mapping node name -> PageRank score (0-1, sums to ~1)
        """
        nodes = set(graph._nodes.keys())
        if not nodes:
            self._scores = {}
            return {}

        n = len(nodes)
        scores = {node: 1.0 / n for node in nodes}

        forward = getattr(graph, "_forward", {})
        backward = getattr(graph, "_backward", {})

        out_degree: Dict[str, int] = {}
        for node in nodes:
            out_degree[node] = len(forward.get(node, []))

        for iteration in range(self.max_iterations):
            new_scores: Dict[str, float] = {}
            dangling_sum = sum(scores[n] for n in nodes if out_degree.get(n, 0) == 0)

            for node in nodes:
                rank_sum = 0.0
                for edge in backward.get(node, []):
                    src = edge.cause if hasattr(edge, "cause") else edge
                    if isinstance(src, str) and src in scores:
                        od = out_degree.get(src, 1)
                        rank_sum += scores[src] / max(od, 1)
                        weight = getattr(edge, "effective_strength", None)
                        if weight is not None:
                            rank_sum += scores[src] * abs(weight) / max(od, 1) * 0.5

                new_scores[node] = (
                    (1.0 - self.damping) / n
                    + self.damping * (rank_sum + dangling_sum / n)
                )

            total = sum(new_scores.values())
            if total > 0:
                new_scores = {k: v / total for k, v in new_scores.items()}

            diff = sum(abs(new_scores[n] - scores[n]) for n in nodes)
            scores = new_scores

            if diff < self.tolerance:
                self._converged_at = iteration + 1
                break

        self._scores = scores
        return scores

    def top_k(self, k: int = 20) -> List[Tuple[str, float]]:
        ranked = sorted(self._scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def score(self, node: str) -> float:
        return self._scores.get(node, 0.0)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "node_count": len(self._scores),
            "converged_at_iteration": self._converged_at,
            "max_score": max(self._scores.values()) if self._scores else 0,
            "min_score": min(self._scores.values()) if self._scores else 0,
        }


class CommunityDetector:
    """Community detection via label propagation algorithm.

    Finds clusters of related facts in the knowledge graph — used as
    topic boundaries for automatic domain detection.

    Algorithm: each node starts with its own label, then iteratively
    adopts the most common label among its neighbors, weighted by
    edge strength. Converges when no labels change.
    """

    def __init__(self, max_iterations: int = 50, seed: int = 42):
        self.max_iterations = max_iterations
        self._rng = random.Random(seed)
        self._communities: Dict[str, int] = {}
        self._community_members: Dict[int, Set[str]] = {}

    def detect(self, graph) -> Dict[int, Set[str]]:
        """Run label propagation on the graph.

        Returns:
            Dict mapping community_id -> set of node names
        """
        nodes = list(graph._nodes.keys())
        if not nodes:
            self._communities = {}
            self._community_members = {}
            return {}

        labels = {node: i for i, node in enumerate(nodes)}

        forward = getattr(graph, "_forward", {})
        backward = getattr(graph, "_backward", {})

        def neighbors_weighted(node: str) -> List[Tuple[str, float]]:
            result = []
            for edge in forward.get(node, []):
                target = edge.effect if hasattr(edge, "effect") else edge
                if isinstance(target, str):
                    w = abs(getattr(edge, "effective_strength", 0.5))
                    result.append((target, w))
            for edge in backward.get(node, []):
                src = edge.cause if hasattr(edge, "cause") else edge
                if isinstance(src, str):
                    w = abs(getattr(edge, "effective_strength", 0.5))
                    result.append((src, w))
            return result

        for _iteration in range(self.max_iterations):
            changed = False
            order = list(nodes)
            self._rng.shuffle(order)

            for node in order:
                nbrs = neighbors_weighted(node)
                if not nbrs:
                    continue

                label_weights: Dict[int, float] = defaultdict(float)
                for nbr, weight in nbrs:
                    if nbr in labels:
                        label_weights[labels[nbr]] += weight

                if not label_weights:
                    continue

                max_weight = max(label_weights.values())
                best_labels = [l for l, w in label_weights.items()
                               if abs(w - max_weight) < 1e-9]
                chosen = min(best_labels)

                if chosen != labels[node]:
                    labels[node] = chosen
                    changed = True

            if not changed:
                break

        label_remap: Dict[int, int] = {}
        community_id = 0
        for old_label in sorted(set(labels.values())):
            label_remap[old_label] = community_id
            community_id += 1

        self._communities = {node: label_remap[label] for node, label in labels.items()}
        self._community_members = defaultdict(set)
        for node, cid in self._communities.items():
            self._community_members[cid].add(node)

        return dict(self._community_members)

    def community_of(self, node: str) -> Optional[int]:
        return self._communities.get(node)

    def community_topics(self, top_n: int = 5) -> Dict[int, List[str]]:
        """Return top-N representative nodes per community."""
        topics = {}
        for cid, members in self._community_members.items():
            sorted_members = sorted(members)[:top_n]
            topics[cid] = sorted_members
        return topics

    @property
    def stats(self) -> Dict[str, Any]:
        sizes = [len(m) for m in self._community_members.values()]
        return {
            "num_communities": len(self._community_members),
            "avg_size": sum(sizes) / len(sizes) if sizes else 0,
            "max_size": max(sizes) if sizes else 0,
            "singleton_count": sum(1 for s in sizes if s == 1),
        }


class GraphMetrics:
    """Centrality and structural metrics on the knowledge graph."""

    @staticmethod
    def betweenness_centrality(graph, sample_size: int = 100) -> Dict[str, float]:
        """Approximate betweenness centrality via sampled BFS.

        Full betweenness is O(VE); we approximate by sampling source nodes.
        """
        nodes = list(graph._nodes.keys())
        if len(nodes) < 3:
            return {n: 0.0 for n in nodes}

        forward = getattr(graph, "_forward", {})
        centrality: Dict[str, float] = {n: 0.0 for n in nodes}

        rng = random.Random(42)
        sources = rng.sample(nodes, min(sample_size, len(nodes)))

        for src in sources:
            dist: Dict[str, int] = {src: 0}
            pred: Dict[str, List[str]] = defaultdict(list)
            sigma: Dict[str, int] = defaultdict(int)
            sigma[src] = 1
            queue = [src]
            order = []

            while queue:
                v = queue.pop(0)
                order.append(v)
                for edge in forward.get(v, []):
                    w = edge.effect if hasattr(edge, "effect") else edge
                    if not isinstance(w, str):
                        continue
                    if w not in dist:
                        dist[w] = dist[v] + 1
                        queue.append(w)
                    if dist.get(w, float("inf")) == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)

            delta: Dict[str, float] = defaultdict(float)
            for w in reversed(order):
                for v in pred[w]:
                    if sigma[w] > 0:
                        delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
                if w != src:
                    centrality[w] += delta[w]

        n = len(nodes)
        norm = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
        return {k: v * norm for k, v in centrality.items()}

    @staticmethod
    def degree_centrality(graph) -> Dict[str, Tuple[int, int, int]]:
        """Returns (in_degree, out_degree, total_degree) per node."""
        forward = getattr(graph, "_forward", {})
        backward = getattr(graph, "_backward", {})
        result = {}
        for node in graph._nodes:
            in_d = len(backward.get(node, []))
            out_d = len(forward.get(node, []))
            result[node] = (in_d, out_d, in_d + out_d)
        return result

    @staticmethod
    def clustering_coefficient(graph) -> Dict[str, float]:
        """Local clustering coefficient for each node."""
        forward = getattr(graph, "_forward", {})
        backward = getattr(graph, "_backward", {})
        result = {}

        for node in graph._nodes:
            neighbors: Set[str] = set()
            for edge in forward.get(node, []):
                t = edge.effect if hasattr(edge, "effect") else edge
                if isinstance(t, str):
                    neighbors.add(t)
            for edge in backward.get(node, []):
                t = edge.cause if hasattr(edge, "cause") else edge
                if isinstance(t, str):
                    neighbors.add(t)
            neighbors.discard(node)

            k = len(neighbors)
            if k < 2:
                result[node] = 0.0
                continue

            links = 0
            for n1 in neighbors:
                for edge in forward.get(n1, []):
                    t = edge.effect if hasattr(edge, "effect") else edge
                    if isinstance(t, str) and t in neighbors:
                        links += 1

            max_links = k * (k - 1)
            result[node] = links / max_links if max_links > 0 else 0.0

        return result
