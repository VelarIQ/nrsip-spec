"""VLT Qdrant backend — L4 Knowledge Vault vector similarity search.

Provides:
  - Auto-collection creation on first connect
  - Store/retrieve/search NRS embedding profiles
  - Metadata filtering by domain, user_id, tags, confidence
  - Batch upsert and scroll/pagination support
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("nrsip.vlt_qdrant")

_client = None
_COLLECTION = None
_client_lock = threading.Lock()


def _get_config() -> Tuple[str, int, str]:
    host = os.environ.get("QDRANT_HOST", "localhost")
    port = int(os.environ.get("QDRANT_PORT", "6333"))
    collection = os.environ.get("QDRANT_COLLECTION", "nrs_knowledge")
    return host, port, collection


def embedding_profile() -> str:
    """Name the active proprietary embedding profile for observability."""
    return os.environ.get("NRS_EMBEDDING_PROFILE", "nrs-multimodal-fusion")


def expected_vector_dim() -> int:
    """Configured vector size for the active NRS embedding profile.

    Defaults to the current deployed multimodal fusion width. Text/RAG or
    future proprietary profiles can opt into another collection size via env.
    """
    return int(
        os.environ.get("NRS_QDRANT_VECTOR_SIZE")
        or os.environ.get("NRS_EMBEDDING_DIM")
        or "768"
    )


def get_client():
    """Return (and lazily create) a Qdrant client with auto-collection init.

    Thread-safe: uses a lock to prevent double initialization.
    Validates existing collection dimensions match expected config.
    """
    global _client, _COLLECTION
    if os.environ.get("NRS_OFFLINE", "").lower() in ("1", "true", "yes") or os.environ.get(
        "NRS_DISABLE_QDRANT", ""
    ).lower() in ("1", "true", "yes"):
        logger.debug("VLT Qdrant backend disabled by environment")
        return None

    if _client is not None:
        return _client

    with _client_lock:
        if _client is not None:
            return _client

        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import (
                Distance, PayloadSchemaType, VectorParams,
            )
        except ImportError:
            logger.warning("qdrant-client not installed — Qdrant backend unavailable")
            return None

        host, port, collection = _get_config()
        expected_dim = expected_vector_dim()
        _COLLECTION = collection

        try:
            new_client = QdrantClient(host=host, port=port, timeout=10)

            collections = [c.name for c in new_client.get_collections().collections]
            if collection not in collections:
                new_client.create_collection(
                    collection_name=collection,
                    vectors_config=VectorParams(
                        size=expected_dim, distance=Distance.COSINE,
                    ),
                )
                logger.info(
                    "Created Qdrant collection '%s' (%s, %d-d cosine)",
                    collection, embedding_profile(), expected_dim,
                )
            else:
                info = new_client.get_collection(collection_name=collection)
                vec_cfg = info.config.params.vectors
                actual_size = getattr(vec_cfg, "size", None)
                if actual_size and actual_size != expected_dim:
                    logger.error(
                        "Qdrant collection '%s' has dimension %d but active profile '%s' expects %d",
                        collection, actual_size, embedding_profile(), expected_dim,
                    )
                    return None
                logger.info(
                    "Qdrant collection '%s' already exists (%s, %d-d)",
                    collection, embedding_profile(), actual_size or expected_dim,
                )

            for field_name, field_type in [
                ("domain", PayloadSchemaType.KEYWORD),
                ("user_id", PayloadSchemaType.KEYWORD),
                ("tags", PayloadSchemaType.KEYWORD),
                ("confidence", PayloadSchemaType.FLOAT),
            ]:
                try:
                    new_client.create_payload_index(
                        collection_name=collection,
                        field_name=field_name,
                        field_schema=field_type,
                    )
                except Exception:
                    pass

            _client = new_client
            return _client
        except Exception as exc:
            logger.error("Qdrant connection failed (%s:%s): %s", host, port, exc)
            return None


def close_client():
    """Close the Qdrant client."""
    global _client
    with _client_lock:
        if _client is not None:
            try:
                _client.close()
            except Exception:
                pass
            _client = None


def _key_to_id(key: str) -> str:
    """Deterministic UUID from a string key (Qdrant accepts UUID strings)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def store_embedding(
    key: str,
    vector: List[float],
    value: Any = None,
    confidence: float = 0.0,
    domain: str | None = None,
    source: str | None = None,
    tags: list | None = None,
    user_id: str | None = None,
) -> bool:
    """Store an embedding with metadata in Qdrant."""
    expected_dim = expected_vector_dim()
    if len(vector) != expected_dim:
        logger.warning(
            "Dimension mismatch for key '%s': got %d, expected %d for profile '%s'",
            key, len(vector), expected_dim, embedding_profile(),
        )
        return False

    client = get_client()
    if client is None:
        return False

    try:
        from qdrant_client.models import PointStruct

        point_id = _key_to_id(key)
        payload = {
            "key": key,
            "confidence": confidence,
            "domain": domain or "",
            "source": source or "",
            "tags": tags or [],
            "user_id": user_id or "",
            "stored_at": time.time(),
        }
        if value is not None:
            payload["value"] = json.dumps(value) if not isinstance(value, str) else value

        client.upsert(
            collection_name=_COLLECTION,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)],
        )
        return True
    except Exception as exc:
        logger.warning("Qdrant store failed for key '%s': %s", key, exc)
        return False


def store_embeddings_batch(
    items: List[Dict[str, Any]],
) -> int:
    """Batch upsert embeddings. Each item needs 'key', 'vector', and optional metadata.

    Returns the count of successfully stored items.
    """
    client = get_client()
    if client is None:
        return 0

    try:
        from qdrant_client.models import PointStruct

        points = []
        expected_dim = expected_vector_dim()
        for item in items:
            vec = item.get("vector", [])
            if len(vec) != expected_dim:
                continue
            key = item["key"]
            payload = {
                "key": key,
                "confidence": item.get("confidence", 0.0),
                "domain": item.get("domain", ""),
                "source": item.get("source", ""),
                "tags": item.get("tags", []),
                "user_id": item.get("user_id", ""),
                "stored_at": time.time(),
            }
            val = item.get("value")
            if val is not None:
                payload["value"] = json.dumps(val) if not isinstance(val, str) else val
            points.append(PointStruct(id=_key_to_id(key), vector=vec, payload=payload))

        if not points:
            return 0

        client.upsert(collection_name=_COLLECTION, points=points)
        return len(points)
    except Exception as exc:
        logger.warning("Qdrant batch store failed: %s", exc)
        return 0


def search_similar(
    query_vector: List[float],
    top_k: int = 20,
    min_score: float = 0.5,
    domain: str | None = None,
    user_id: str | None = None,
    tags: list | None = None,
) -> List[Dict[str, Any]]:
    """Search for similar vectors in the knowledge vault."""
    client = get_client()
    if client is None:
        return []

    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

        conditions = []
        if domain:
            conditions.append(FieldCondition(key="domain", match=MatchValue(value=domain)))
        if user_id:
            conditions.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
        if tags:
            conditions.append(FieldCondition(key="tags", match=MatchAny(any=tags)))

        query_filter = Filter(must=conditions) if conditions else None

        results = client.search(
            collection_name=_COLLECTION,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=min_score,
            query_filter=query_filter,
        )

        return [
            {
                "key": hit.payload.get("key", ""),
                "score": hit.score,
                "value": hit.payload.get("value"),
                "confidence": hit.payload.get("confidence", 0.0),
                "domain": hit.payload.get("domain", ""),
                "source": hit.payload.get("source", ""),
                "tags": hit.payload.get("tags", []),
                "user_id": hit.payload.get("user_id", ""),
            }
            for hit in results
        ]
    except Exception as exc:
        logger.warning("Qdrant search failed: %s", exc)
        return []


def scroll_points(
    domain: str | None = None,
    user_id: str | None = None,
    limit: int = 100,
    offset: str | None = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Paginated scroll through points. Returns (items, next_offset)."""
    client = get_client()
    if client is None:
        return [], None

    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        conditions = []
        if domain:
            conditions.append(FieldCondition(key="domain", match=MatchValue(value=domain)))
        if user_id:
            conditions.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))

        query_filter = Filter(must=conditions) if conditions else None

        records, next_offset = client.scroll(
            collection_name=_COLLECTION,
            scroll_filter=query_filter,
            limit=limit,
            offset=offset,
            with_vectors=False,
        )

        items = [
            {
                "key": r.payload.get("key", ""),
                "value": r.payload.get("value"),
                "confidence": r.payload.get("confidence", 0.0),
                "domain": r.payload.get("domain", ""),
                "source": r.payload.get("source", ""),
                "tags": r.payload.get("tags", []),
                "user_id": r.payload.get("user_id", ""),
                "stored_at": r.payload.get("stored_at"),
            }
            for r in records
        ]
        return items, str(next_offset) if next_offset else None
    except Exception as exc:
        logger.warning("Qdrant scroll failed: %s", exc)
        return [], None


def retrieve_by_key(key: str, with_vector: bool = False) -> Optional[Dict[str, Any]]:
    """Retrieve a single point by its key."""
    client = get_client()
    if client is None:
        return None

    try:
        point_id = _key_to_id(key)
        results = client.retrieve(
            collection_name=_COLLECTION,
            ids=[point_id],
            with_vectors=with_vector,
        )
        if not results:
            return None
        point = results[0]
        result = {
            "key": point.payload.get("key", key),
            "value": point.payload.get("value"),
            "confidence": point.payload.get("confidence", 0.0),
            "domain": point.payload.get("domain", ""),
            "source": point.payload.get("source", ""),
            "tags": point.payload.get("tags", []),
            "user_id": point.payload.get("user_id", ""),
        }
        if with_vector and point.vector:
            result["vector"] = point.vector
        return result
    except Exception as exc:
        logger.warning("Qdrant retrieve failed for '%s': %s", key, exc)
        return None


def delete_by_key(key: str) -> bool:
    """Delete a point by key."""
    client = get_client()
    if client is None:
        return False

    try:
        from qdrant_client.models import PointIdsList
        point_id = _key_to_id(key)
        client.delete(
            collection_name=_COLLECTION,
            points_selector=PointIdsList(points=[point_id]),
        )
        return True
    except Exception as exc:
        logger.warning("Qdrant delete failed for '%s': %s", key, exc)
        return False


def collection_info() -> Dict[str, Any]:
    """Get collection stats."""
    client = get_client()
    if client is None:
        return {"status": "unavailable"}

    try:
        info = client.get_collection(collection_name=_COLLECTION)
        return {
            "collection": _COLLECTION,
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": info.status.value if hasattr(info.status, "value") else str(info.status),
        }
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
