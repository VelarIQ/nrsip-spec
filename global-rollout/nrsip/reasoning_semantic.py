"""NRS Reasoning — Semantic Understanding & Attention.

Real word vectors (spaCy 300d, 242K vocabulary) for concept matching,
concept normalization, spreading activation for subgraph focusing,
and semantic query-to-graph mapping.

Fixes the 'hearing' problem: the system can reason but couldn't
understand what you were asking.

All transformer-free.  No external ML dependencies beyond spaCy.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from .reasoning_graph import CausalGraph, GraphEdge, GraphNode, RelationType

try:
    from nrsip.unicode_tokenizer import tokenize as _utok, remove_stopwords as _usw
    _HAS_UTOK = True
except ImportError:
    _HAS_UTOK = False

_STOP = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "has",
    "have", "had", "do", "does", "did", "will", "can", "may", "in",
    "of", "to", "for", "on", "with", "at", "by", "from", "as", "or",
    "and", "but", "not", "it", "its", "this", "that", "so", "if",
    "they", "them", "their", "these", "those", "there", "here",
    "which", "what", "when", "where", "who", "how", "also", "very",
    "each", "both", "many", "such", "some", "other", "than",
    "would", "could", "should", "about", "between", "just",
})


def _tokenize(text: str) -> List[str]:
    """Unicode-aware tokenization with multilingual stop-word removal."""
    if _HAS_UTOK:
        tokens = _utok(text)
        return _usw(tokens)
    return [w for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
            if w not in _STOP and len(w) > 1]


# ── Embedding Engine (singleton, lazy) ───────────────────────────────────────

_shared_embedder = None


def _get_embedder():
    global _shared_embedder
    if _shared_embedder is None:
        try:
            from nrsi.core.neurons import NRSEmbeddingEngine
            _shared_embedder = NRSEmbeddingEngine(dim=300)
        except Exception:
            _shared_embedder = None
    return _shared_embedder


_VEC_DIM = 300


def _hash_vector(word: str) -> List[float]:
    """Hash fallback for when real embeddings are unavailable."""
    vec = [0.0] * _VEC_DIM
    wb = word.encode("utf-8")
    for d in range(_VEC_DIM):
        h = hashlib.sha256(wb + d.to_bytes(2, "little")).digest()
        val = int.from_bytes(h[:4], "little") / (2**32)
        sign = 1.0 if (h[4] & 1) else -1.0
        vec[d] = sign * val
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _phrase_vector(tokens: List[str]) -> List[float]:
    embedder = _get_embedder()
    if embedder is not None:
        text = " ".join(tokens)
        vec = embedder.embed(text)
        return vec.tolist()

    if not tokens:
        return [0.0] * _VEC_DIM
    acc = [0.0] * _VEC_DIM
    for tok in tokens:
        vec = _hash_vector(tok)
        for d in range(_VEC_DIM):
            acc[d] += vec[d]
    norm = math.sqrt(sum(v * v for v in acc)) or 1.0
    return [v / norm for v in acc]


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return max(min(dot, 1.0), -1.0)


# ── Concept Normalizer ───────────────────────────────────────────────────────

_SYNONYMS: Dict[str, str] = {
    "co2": "carbon dioxide",
    "temp": "temperature",
    "temps": "temperature",
    "h2o": "water",
    "o2": "oxygen",
    "n2": "nitrogen",
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "gdp": "gross domestic product",
    "dna": "deoxyribonucleic acid",
    "rna": "ribonucleic acid",
    "uv": "ultraviolet",
    "ir": "infrared",
    "ghg": "greenhouse gas",
    "ev": "electric vehicle",
    "iot": "internet of things",
}


def normalize_concept(text: str) -> str:
    text = text.lower().strip()
    if text in _SYNONYMS:
        return _SYNONYMS[text]
    tokens = _tokenize(text)
    for i, t in enumerate(tokens):
        if t in _SYNONYMS:
            tokens[i] = _SYNONYMS[t]
    return " ".join(tokens) if tokens else text


# ── Semantic Index ───────────────────────────────────────────────────────────

class SemanticIndex:
    """Index graph nodes by their semantic vectors for fuzzy concept matching.

    Given a query, finds the most semantically similar nodes in the graph
    even when the words don't exactly overlap.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._vectors: Dict[str, List[float]] = {}
        self._built = False

    def build(self) -> None:
        self._vectors.clear()
        for node in self._graph.all_nodes():
            tokens = _tokenize(node.concept)
            if tokens:
                self._vectors[node.node_id] = _phrase_vector(tokens)
        self._built = True

    def query(self, text: str, top_k: int = 10,
              min_similarity: float = 0.15) -> List[Tuple[str, float]]:
        if not self._built:
            self.build()

        tokens = _tokenize(normalize_concept(text))
        if not tokens:
            return []
        qvec = _phrase_vector(tokens)

        scored: List[Tuple[float, str]] = []
        for nid, nvec in self._vectors.items():
            sim = _cosine(qvec, nvec)
            if sim >= min_similarity:
                scored.append((sim, nid))

        scored.sort(reverse=True)
        return [(nid, sim) for sim, nid in scored[:top_k]]

    def most_similar_node(self, text: str) -> Optional[Tuple[str, float]]:
        results = self.query(text, top_k=1, min_similarity=0.1)
        return results[0] if results else None


# ── Spreading Activation ─────────────────────────────────────────────────────

@dataclass
class ActivationState:
    concept: str
    activation: float
    depth: int
    source: str


class SpreadingActivation:
    """Spread activation from seed concepts through the graph to find
    the relevant subgraph for a query.

    Models cognitive priming: concepts related to the query get activated
    proportional to their distance, creating a focused 'attention window'
    in the graph.
    """

    def __init__(self, graph: CausalGraph,
                 decay_factor: float = 0.6,
                 max_depth: int = 3,
                 min_activation: float = 0.05) -> None:
        self._graph = graph
        self._decay = decay_factor
        self._max_depth = max_depth
        self._min_activation = min_activation

    def activate(self, seeds: List[Tuple[str, float]]) -> Dict[str, float]:
        activations: Dict[str, float] = {}
        queue: List[ActivationState] = []

        for concept, strength in seeds:
            nid = concept.lower().strip()
            if self._graph.has_node(nid):
                activations[nid] = strength
                queue.append(ActivationState(nid, strength, 0, "seed"))

        idx = 0
        while idx < len(queue):
            state = queue[idx]
            idx += 1

            if state.depth >= self._max_depth:
                continue

            new_activation = state.activation * self._decay
            if new_activation < self._min_activation:
                continue

            neighbors: Set[str] = set()
            for edge in self._graph.outgoing(state.concept):
                neighbors.add(edge.target)
            for edge in self._graph.incoming(state.concept):
                neighbors.add(edge.source)

            for neighbor in neighbors:
                current = activations.get(neighbor, 0.0)
                boosted = current + new_activation
                if boosted > current:
                    activations[neighbor] = min(boosted, 1.0)
                    if boosted > current + 0.01:
                        queue.append(ActivationState(
                            neighbor, new_activation,
                            state.depth + 1, state.concept,
                        ))

        return activations

    def focused_subgraph(self, seeds: List[Tuple[str, float]],
                          top_k: int = 30) -> List[Tuple[str, float]]:
        activations = self.activate(seeds)
        ranked = sorted(activations.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# ── Semantic Query Understanding ─────────────────────────────────────────────

@dataclass
class QueryUnderstanding:
    """Parsed semantic representation of a user query."""
    original: str
    normalized: str
    key_concepts: List[Tuple[str, float]]
    intent_concepts: List[str]
    activated_subgraph: List[Tuple[str, float]]
    best_graph_matches: List[Tuple[str, float]]


class SemanticQueryParser:
    """Understand what the user is asking by:
    1. Normalizing the query (synonyms, abbreviation expansion)
    2. Extracting key concepts via noun-phrase detection
    3. Matching concepts to graph nodes via semantic similarity
    4. Spreading activation to find the relevant subgraph
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._index = SemanticIndex(graph)
        self._activation = SpreadingActivation(graph)
        self._index.build()

    def parse(self, query: str) -> QueryUnderstanding:
        normalized = normalize_concept(query)
        tokens = _tokenize(normalized)

        noun_phrases = self._extract_noun_phrases(query)
        key_concepts: List[Tuple[str, float]] = []

        for np in noun_phrases:
            matches = self._index.query(np, top_k=3, min_similarity=0.15)
            for nid, sim in matches:
                key_concepts.append((nid, sim))

        if not key_concepts:
            for token in tokens:
                matches = self._index.query(token, top_k=2, min_similarity=0.2)
                for nid, sim in matches:
                    key_concepts.append((nid, sim))

        seen: Set[str] = set()
        deduped: List[Tuple[str, float]] = []
        for nid, sim in sorted(key_concepts, key=lambda x: x[1], reverse=True):
            if nid not in seen:
                seen.add(nid)
                deduped.append((nid, sim))
        key_concepts = deduped[:15]

        seeds = [(nid, sim) for nid, sim in key_concepts[:5]]
        activated = self._activation.focused_subgraph(seeds, top_k=20)

        return QueryUnderstanding(
            original=query,
            normalized=normalized,
            key_concepts=key_concepts,
            intent_concepts=[nid for nid, _ in key_concepts[:5]],
            activated_subgraph=activated,
            best_graph_matches=key_concepts[:10],
        )

    def _extract_noun_phrases(self, text: str) -> List[str]:
        text = re.sub(r"[?!.,;:]", " ", text)
        chunks: List[str] = []

        pattern = re.compile(
            r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)"
            r"|(?:(?:the|a|an)\s+)?"
            r"(?:[a-z]+\s+){0,2}[a-z]+"
        )

        for m in pattern.finditer(text):
            phrase = m.group().strip()
            cleaned = normalize_concept(phrase)
            if cleaned and len(cleaned) > 2:
                chunks.append(cleaned)

        single_tokens = _tokenize(text)
        for t in single_tokens:
            if t not in [c.split()[0] if c.split() else "" for c in chunks]:
                chunks.append(t)

        return chunks
