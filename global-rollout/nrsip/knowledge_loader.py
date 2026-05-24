"""NRS Domain Crease Loader -- TF-IDF fuzzy matching on JSON knowledge packs.

Loads JSON fact files from the knowledge/ directory at startup and provides
fast fuzzy query matching using term frequency-inverse document frequency (TF-IDF)
without any external ML dependencies.

Patent-covered: NRS Domain Creases, knowledge ingestion, fact retrieval.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("nrs.knowledge-loader")

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "knowledge")
_STDLIB_KNOWLEDGE_DIR = os.path.join(
    os.path.dirname(__file__), os.pardir, "nrsi", "stdlib", "knowledge"
)

_QUERY_NOISE = [
    r"according\s+to\s+`?\w+\.json`?\s*,?\s*",
    r"what\s+does\s+the\s+knowledge\s+base\s+record\s+about\s*",
    r"what\s+is\s+recorded\s+about\s*",
    r"what\s+information\s+is\s+available\s+about\s*",
    r"based\s+on\s+the\s+knowledge\s+pack\s*,?\s*",
]

_FILENAME_IN_QUERY = re.compile(r"`?([a-zA-Z][a-zA-Z0-9_]*)\.json`?", re.IGNORECASE)


def _strip_query_noise(text: str) -> str:
    """Remove meta-phrases before TF-IDF tokenization."""
    cleaned = text
    for pat in _QUERY_NOISE:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _preprocess_query(text: str) -> Tuple[str, Optional[str]]:
    """Infer domain from pack filename on raw query, then strip noise for retrieval."""
    inferred: Optional[str] = None
    m = _FILENAME_IN_QUERY.search(text)
    if m:
        stem = m.group(1)
        inferred = stem.split("_", 1)[0].lower() if "_" in stem else stem.lower()
    cleaned = _strip_query_noise(text)
    return cleaned, inferred


_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "out", "off", "over",
    "under", "again", "further", "then", "once", "and", "but", "or",
    "nor", "not", "so", "yet", "both", "either", "neither", "each",
    "every", "all", "any", "few", "more", "most", "other", "some",
    "such", "no", "only", "own", "same", "than", "too", "very",
    "just", "about", "also", "it", "its", "this", "that", "these",
    "those", "i", "me", "my", "we", "our", "you", "your", "he", "she",
    "him", "her", "his", "they", "them", "their", "what", "which",
    "who", "whom", "when", "where", "why", "how", "if",
    "explain", "describe", "tell", "define", "compare",
    "discuss", "show", "give", "list", "name",
})


def _stem(word: str) -> str:
    for suffix in ('tion', 'sion', 'ment', 'ness', 'ing', 'ous', 'ive',
                   'ful', 'less', 'able', 'ible', 'ical', 'ence', 'ance',
                   'ity', 'ly', 'ed', 'er', 'es', 's'):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


def _tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?", text.lower())
    return [_stem(w) for w in words if w not in _STOP_WORDS and len(w) > 1]


@dataclass
class Fact:
    id: str
    text: str
    confidence: float
    domain: str
    tags: List[str] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.tokens:
            self.tokens = _tokenize(self.text)


@dataclass
class MatchResult:
    fact: Fact
    score: float
    matched_terms: List[str]


class TFIDFIndex:
    """Lightweight TF-IDF index for fuzzy fact matching."""

    def __init__(self):
        self._facts: List[Fact] = []
        self._idf: Dict[str, float] = {}
        self._tf_cache: Dict[int, Dict[str, float]] = {}
        self._built = False

    def add(self, fact: Fact) -> None:
        self._facts.append(fact)
        self._built = False

    def build(self) -> None:
        n = len(self._facts)
        if n == 0:
            self._built = True
            return

        doc_freq: Dict[str, int] = {}
        for fact in self._facts:
            unique_tokens = set(fact.tokens)
            for token in unique_tokens:
                doc_freq[token] = doc_freq.get(token, 0) + 1

        self._idf = {}
        for token, df in doc_freq.items():
            self._idf[token] = math.log((n + 1) / (df + 1)) + 1.0

        self._tf_cache = {}
        for idx, fact in enumerate(self._facts):
            tf: Dict[str, float] = {}
            total = len(fact.tokens) or 1
            for token in fact.tokens:
                tf[token] = tf.get(token, 0) + 1.0
            for token in tf:
                tf[token] /= total
            self._tf_cache[idx] = tf

        self._built = True

    def query(self, text: str, top_k: int = 5, min_score: float = 0.005) -> List[MatchResult]:
        if not self._built:
            self.build()

        text = _strip_query_noise(text)
        query_tokens = _tokenize(text)
        if not query_tokens:
            return []

        query_tf: Dict[str, float] = {}
        for t in query_tokens:
            query_tf[t] = query_tf.get(t, 0) + 1.0
        q_total = len(query_tokens)
        for t in query_tf:
            query_tf[t] /= q_total

        query_vec: Dict[str, float] = {}
        for t, tf in query_tf.items():
            idf = self._idf.get(t, 1.0)
            query_vec[t] = tf * idf

        results: List[MatchResult] = []
        for idx, fact in enumerate(self._facts):
            doc_tf = self._tf_cache.get(idx, {})
            dot = 0.0
            matched_terms = []
            for t, q_weight in query_vec.items():
                if t in doc_tf:
                    d_weight = doc_tf[t] * self._idf.get(t, 1.0)
                    dot += q_weight * d_weight
                    matched_terms.append(t)

            tag_bonus = 0.0
            query_set = set(query_tokens)
            for tag in fact.tags:
                tag_lower = tag.lower().replace("-", "")
                for qt in query_set:
                    if qt == tag_lower:
                        tag_bonus += 2.0
                    elif qt in tag_lower or tag_lower in qt:
                        tag_bonus += 0.15

            # Strong tag matches must survive min_score filtering (otherwise "Italy" misses
            # Italian Renaissance facts whose body tokens do not overlap the query stem).
            if dot < min_score and tag_bonus >= 1.5:
                dot = min_score

            if dot < min_score:
                continue

            multi_match_boost = 0.0
            if len(matched_terms) >= 2:
                multi_match_boost = len(matched_terms) * 0.3
            elif len(matched_terms) == 1:
                single_term = matched_terms[0]
                if len(single_term) < 4 or single_term in (
                    "work", "works", "make", "makes", "run", "runs",
                    "set", "sets", "use", "used", "uses", "get", "gets",
                    "take", "time", "part", "like", "just", "know", "good", "give",
                    "theory", "model", "system", "systems", "data", "machine",
                    "learning", "process", "network", "based", "provides",
                    "support", "supports", "control", "structure", "type",
                    "level", "value", "state", "point", "method",
                ):
                    dot *= 0.3

            score = dot + tag_bonus + multi_match_boost
            results.append(MatchResult(fact=fact, score=score, matched_terms=matched_terms))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    @property
    def fact_count(self) -> int:
        return len(self._facts)


class CreaseLoader:
    """Load JSON knowledge packs from disk and index them for fuzzy retrieval."""

    def __init__(self, knowledge_dir: str = KNOWLEDGE_DIR):
        self._knowledge_dir = knowledge_dir
        self._indices: Dict[str, TFIDFIndex] = {}
        self._global_index = TFIDFIndex()
        self._facts_loaded = 0
        self._domains_loaded: List[str] = []

    def load_all(self) -> int:
        dirs_to_scan = [self._knowledge_dir]
        stdlib_dir = os.path.normpath(_STDLIB_KNOWLEDGE_DIR)
        if os.path.isdir(stdlib_dir) and stdlib_dir != os.path.normpath(self._knowledge_dir):
            dirs_to_scan.append(stdlib_dir)

        total = 0
        _seen_files: Set[str] = set()
        for kdir in dirs_to_scan:
            if not os.path.isdir(kdir):
                logger.warning("Knowledge directory not found: %s", kdir)
                continue
            for filename in sorted(os.listdir(kdir)):
                if not filename.endswith(".json") or filename in _seen_files:
                    continue
                _seen_files.add(filename)
                filepath = os.path.join(kdir, filename)
                count = self._load_file(filepath)
                total += count

        for idx in self._indices.values():
            idx.build()
        self._global_index.build()

        # ── PageRank importance scoring ──
        # Build a citation graph between facts: if fact A's text mentions a key
        # term from fact B, that's a directional edge A→B. Then run PageRank to
        # compute per-fact importance. High-PageRank facts are those referenced
        # by many other facts and should be preferred when multiple results tie.
        #
        # Skip the O(N²) edge build above ~5000 facts — it stalls startup.
        # The semantic-cosine filter does most of the relevance work anyway.
        self._pagerank: Dict[str, float] = {}
        if len(self._global_index._facts) <= 5000:
            try:
                import networkx as nx
                G = nx.DiGraph()
                all_facts = list(self._global_index._facts)
                fact_tokens_map: Dict[int, Set[str]] = {}
                for i, f in enumerate(all_facts):
                    G.add_node(i)
                    fact_tokens_map[i] = set(f.tokens)
                for i, fi in enumerate(all_facts):
                    fi_text_lower = fi.text.lower()
                    for j, fj in enumerate(all_facts):
                        if i == j:
                            continue
                        overlap = fact_tokens_map[j] & set(fi_text_lower.split())
                        if len(overlap) >= 3:
                            G.add_edge(i, j, weight=len(overlap))
                if G.number_of_edges() > 0:
                    pr = nx.pagerank(G, alpha=0.85, max_iter=50, tol=1e-4)
                    for node_id, rank in pr.items():
                        fid = all_facts[node_id].id or all_facts[node_id].text[:48]
                        self._pagerank[fid] = rank
                    logger.info("PageRank computed over %d facts, %d edges",
                                G.number_of_nodes(), G.number_of_edges())
            except ImportError:
                logger.debug("networkx not available — PageRank disabled")
            except Exception as _pr_err:
                logger.debug("PageRank computation skipped: %s", _pr_err)
        else:
            logger.info(
                "PageRank skipped: %d facts exceeds 5000 threshold (O(N^2) build cost). "
                "Relying on semantic cosine filter for relevance ranking.",
                len(self._global_index._facts),
            )

        self._facts_loaded = total
        logger.info("Loaded %d facts across %d domains from %d dirs: %s",
                     total, len(self._domains_loaded), len(dirs_to_scan),
                     self._domains_loaded)
        return total

    def _load_file(self, filepath: str) -> int:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load %s: %s", filepath, e)
            return 0

        domain = data.get("domain", "unknown")
        facts_raw = data.get("facts", [])
        if domain not in self._indices:
            self._indices[domain] = TFIDFIndex()
            self._domains_loaded.append(domain)

        idx = self._indices[domain]
        count = 0
        for entry in facts_raw:
            fact = Fact(
                id=entry.get("id", ""),
                text=entry.get("text", ""),
                confidence=entry.get("confidence", 0.5),
                domain=domain,
                tags=entry.get("tags", []),
            )
            if fact.text:
                idx.add(fact)
                self._global_index.add(fact)
                count += 1

        return count

    def _expand_query(self, query: str, domain: str = "") -> List[str]:
        """Generate multiple query variants for better recall."""
        queries = [query]
        stripped = _strip_query_noise(query)
        if stripped != query:
            queries.append(stripped)
        words = [w for w in stripped.lower().split()
                 if len(w) > 3 and w not in _STOP_WORDS]
        if words:
            queries.append(" ".join(words[:5]))
        # Intentionally do not prefix the raw domain token (e.g. "art italy") — it creates
        # spurious hits on common substrings like "art" inside unrelated facts.
        return list(dict.fromkeys(queries))

    def query(self, text: str, domain: Optional[str] = None,
              top_k: int = 5) -> List[MatchResult]:
        text, inferred_domain = _preprocess_query(text)
        # Pack filename in the query (e.g. According to `geography.json`) is authoritative
        # over a generic benchmark `domain` label that may disagree with the cited pack.
        effective_domain = inferred_domain if inferred_domain else domain

        query_variants = self._expand_query(text, effective_domain or "")

        seen_ids: Set[str] = set()
        merged: List[MatchResult] = []

        _pack_scoped = bool(
            inferred_domain
            and inferred_domain in self._indices
            and inferred_domain not in ("general", "unknown")
        )
        for variant in query_variants:
            if effective_domain and effective_domain in self._indices and effective_domain != "general":
                for r in self._indices[effective_domain].query(variant, top_k=top_k):
                    fid = r.fact.id or r.fact.text[:48]
                    if fid not in seen_ids:
                        seen_ids.add(fid)
                        merged.append(r)
            # Pack-scoped questions (`According to art.json`) should not pull unrelated
            # high-tag hits from the global corpus (e.g. history facts tagged "italy").
            if not _pack_scoped:
                for r in self._global_index.query(variant, top_k=top_k):
                    fid = r.fact.id or r.fact.text[:48]
                    if fid not in seen_ids:
                        seen_ids.add(fid)
                        merged.append(r)

        def _rank_key(r: MatchResult) -> float:
            base = r.score
            # PageRank boost: facts referenced by many others rank higher
            fid = r.fact.id or r.fact.text[:48]
            pr_boost = self._pagerank.get(fid, 0.0) * 10.0
            if (
                effective_domain
                and effective_domain in self._indices
                and effective_domain not in ("general", "unknown")
            ):
                if r.fact.domain == effective_domain:
                    return base + 4.0 + pr_boost
                return base * 0.22 + pr_boost * 0.5
            return base + pr_boost

        merged.sort(key=_rank_key, reverse=True)

        # ── Semantic relevance filter ──
        # TF-IDF keyword overlap pulls topic-adjacent but question-irrelevant
        # facts (e.g. "boiling point of water" → fluoridation facts because
        # both contain "water"). When spaCy vectors are loaded, re-score with
        # cosine similarity and drop anything below the threshold. This is the
        # Phase-2 upgrade from the transformer-free intelligence plan.
        skip_semantic_filter = os.environ.get(
            "NRS_SKIP_SEMANTIC_FILTER", ""
        ).lower() in ("1", "true", "yes") or os.environ.get(
            "NRS_BENCHMARK_LIGHTWEIGHT", ""
        ).lower() in ("1", "true", "yes")

        if merged and not skip_semantic_filter:
            try:
                from nrsi.core.neurons import NRSEmbeddingEngine
                _emb = NRSEmbeddingEngine(dim=300)
                if _emb._external_loaded:
                    import numpy as _np
                    q_vec = _emb.embed(text)
                    q_norm = _np.linalg.norm(q_vec)
                    if q_norm > 1e-8:
                        q_unit = q_vec / q_norm
                        filtered: List[MatchResult] = []
                        for r in merged:
                            f_vec = _emb.embed(r.fact.text[:256])
                            f_norm = _np.linalg.norm(f_vec)
                            if f_norm < 1e-8:
                                continue
                            cos = float(_np.dot(q_unit, f_vec / f_norm))
                            if cos >= 0.50:
                                filtered.append(r)
                        if filtered:
                            merged = filtered
            except Exception:
                pass

        return merged[:top_k]

    def get_facts_for_domain(self, domain: str) -> List[Fact]:
        idx = self._indices.get(domain)
        if idx is None:
            return []
        return list(idx._facts)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_facts": self._facts_loaded,
            "domains": self._domains_loaded,
            "per_domain": {d: idx.fact_count for d, idx in self._indices.items()},
        }
