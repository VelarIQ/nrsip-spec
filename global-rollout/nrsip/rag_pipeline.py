"""RAG pipeline over VLT Qdrant using NRS-native embedding engine.

Uses NRSEmbeddingEngine (TF-IDF weighted word vectors, subword hashing,
optional spaCy/GloVe — all transformer-free) for dense retrieval, and
SemanticEngine (BM25 + ConceptNetwork) for re-ranking.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from nrsip import vlt_qdrant

logger = logging.getLogger("nrsip.rag_pipeline")

_CHUNK_CHARS = 800
_CHUNK_OVERLAP = 100

_embedder = None
_semantic = None
_load_attempted = False


def _load_engines():
    """Lazy-load the NRS-native embedding and semantic engines."""
    global _embedder, _semantic, _load_attempted
    if _load_attempted:
        return
    _load_attempted = True
    try:
        from nrsi.core.neurons import NRSEmbeddingEngine
        _embedder = NRSEmbeddingEngine(dim=vlt_qdrant.expected_vector_dim())
        logger.info(
            "NRSEmbeddingEngine loaded (dim=%d, external_vectors=%s)",
            _embedder.dim,
            _embedder._external_loaded,
        )
    except Exception as exc:
        logger.warning("NRSEmbeddingEngine unavailable: %s", exc)

    try:
        from nrsip.semantic_engine import SemanticEngine
        _semantic = SemanticEngine()
        logger.info("SemanticEngine loaded (BM25 + ConceptNetwork)")
    except Exception as exc:
        logger.debug("SemanticEngine unavailable: %s", exc)


def generate_query_embedding(text: str) -> List[float]:
    """Generate a dense embedding using the NRS-native engine.

    Falls back to the SemanticEngine's TF-IDF sparse-to-dense path if
    the neural embedder is unavailable.
    """
    _load_engines()
    if _embedder is not None:
        try:
            vec = _embedder.embed(text)
            return vec.tolist()
        except Exception as exc:
            logger.debug("NRSEmbeddingEngine.embed failed: %s", exc)

    if _semantic is not None:
        try:
            import numpy as np
            tokens = _semantic.processor.normalize(text)
            from collections import Counter
            tf = Counter(tokens)
            total = len(tokens) or 1
            dim = vlt_qdrant.expected_vector_dim()
            import hashlib, math
            vec = [0.0] * dim
            for word, count in tf.items():
                w = count / total
                h = hashlib.sha256(word.encode("utf-8")).digest()
                for d in range(dim):
                    byte_idx = d % 32
                    sign = 1.0 if (h[byte_idx] & (1 << (d % 8))) else -1.0
                    vec[d] += sign * w * (h[(byte_idx + 1) % 32] / 255.0)
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            return [v / norm for v in vec]
        except Exception as exc:
            logger.debug("SemanticEngine sparse fallback failed: %s", exc)

    import hashlib, math
    dim = vlt_qdrant.expected_vector_dim()
    buf = bytearray()
    salt = 0
    base = text.encode("utf-8", errors="replace")
    while len(buf) < dim * 2:
        buf.extend(hashlib.sha256(base + b"\x00" + str(salt).encode("ascii")).digest())
        salt += 1
    sl = bytes(buf[: dim * 2])
    floats = [((sl[2 * i] | (sl[2 * i + 1] << 8)) / 32767.5) - 1.0 for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in floats)) or 1.0
    return [x / norm for x in floats]


def generate_batch_embeddings(texts: List[str]) -> List[List[float]]:
    """Batch-embed using NRSEmbeddingEngine.embed_batch when available."""
    _load_engines()
    if _embedder is not None:
        try:
            vecs = _embedder.embed_batch(texts)
            return [v.tolist() for v in vecs]
        except Exception:
            pass
    return [generate_query_embedding(t) for t in texts]


def rerank_results(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Re-rank Qdrant hits using the SemanticEngine's multi-signal scorer."""
    _load_engines()
    if _semantic is None or not candidates:
        return candidates[:top_k]

    texts = [c.get("value", c.get("text", "")) for c in candidates]
    scored = _semantic.best_match(query, texts, top_k=top_k)
    reranked = []
    for text, score, idx in scored:
        entry = dict(candidates[idx])
        entry["rerank_score"] = score
        reranked.append(entry)
    return reranked


def _chunk_text(text: str, size: int = _CHUNK_CHARS, overlap: int = _CHUNK_OVERLAP) -> List[str]:
    t = text.strip()
    if not t:
        return []
    if len(t) <= size:
        return [t]
    chunks: List[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(t):
        chunks.append(t[start : start + size])
        start += step
    return chunks


def retrieve_context(
    query: str,
    domain: Optional[str] = None,
    user_id: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Embed query via NRSEmbeddingEngine and run Qdrant similarity search."""
    if not (query or "").strip():
        return []
    try:
        vector = generate_query_embedding(query)
        hits = vlt_qdrant.search_similar(
            query_vector=vector,
            top_k=top_k * 2,
            min_score=0.0,
            domain=domain or None,
            user_id=user_id or None,
            tags=None,
        )
        results = list(hits)
        return rerank_results(query, results, top_k=top_k)
    except Exception as exc:
        logger.debug("retrieve_context failed: %s", exc)
        return []


def ingest_text(
    text: str,
    key: str,
    domain: str,
    user_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
) -> bool:
    """Chunk text, embed via NRSEmbeddingEngine, upsert into Qdrant."""
    chunks = _chunk_text(text)
    if not chunks:
        return False
    tag_list = list(tags) if tags else []
    vectors = generate_batch_embeddings(chunks)
    all_ok = True
    for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
        chunk_key = f"{key}#c{i}" if len(chunks) > 1 else key
        ok = vlt_qdrant.store_embedding(
            key=chunk_key,
            vector=vec,
            value=chunk,
            confidence=0.75,
            domain=domain,
            source="rag_pipeline.ingest_text",
            tags=tag_list,
            user_id=user_id,
        )
        if not ok:
            all_ok = False
    return all_ok
