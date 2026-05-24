"""Persistent storage backend for IP Credit Score ledgers.

Supports two backends:
  - RedisStore  — production store backed by Redis (Memorystore)
  - MemoryStore — in-process dict store for tests and local dev

Ledgers are serialized as JSON and keyed by entity_id.
Score history is capped to the most recent 1000 entries to bound memory.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from nrsip.ip_credit_score import (
    CreditLedger,
    CreditTier,
    EntityType,
    FactorScores,
    IncidentRecord,
    IncidentType,
    TrustLevel,
)

logger = logging.getLogger("nrsip.credit_store")

HISTORY_CAP = 1000


def _ledger_to_dict(ledger: CreditLedger) -> Dict[str, Any]:
    return {
        "entity_id": ledger.entity_id,
        "entity_type": ledger.entity_type.value,
        "nrsip_address": ledger.nrsip_address,
        "trust_level": ledger.trust_level.value,
        "enrolled_at_ms": ledger.enrolled_at_ms,
        "last_seen_ms": ledger.last_seen_ms,
        "uptime_pct": ledger.uptime_pct,
        "total_interactions": ledger.total_interactions,
        "validated_interactions": ledger.validated_interactions,
        "positive_feedback_count": ledger.positive_feedback_count,
        "prism_score_sum": ledger.prism_score_sum,
        "prism_score_count": ledger.prism_score_count,
        "incidents": [
            {
                "timestamp_ms": inc.timestamp_ms,
                "incident_type": inc.incident_type.value,
                "severity": inc.severity,
                "description": inc.description,
                "resolved": inc.resolved,
            }
            for inc in ledger.incidents
        ],
        "domain_certifications": ledger.domain_certifications,
        "current_score": ledger.current_score,
        "current_tier": ledger.current_tier.value,
        "factor_scores": {
            "response_quality": ledger.factor_scores.response_quality,
            "incident_rate": ledger.factor_scores.incident_rate,
            "interaction_count": ledger.factor_scores.interaction_count,
            "node_liveness": ledger.factor_scores.node_liveness,
            "verification_level": ledger.factor_scores.verification_level,
        },
        "suspended": ledger.suspended,
        "banned": ledger.banned,
        "score_history": ledger.score_history[-HISTORY_CAP:],
    }


def _dict_to_ledger(data: Dict[str, Any]) -> CreditLedger:
    incidents = [
        IncidentRecord(
            timestamp_ms=inc["timestamp_ms"],
            incident_type=IncidentType(inc["incident_type"]),
            severity=inc["severity"],
            description=inc.get("description", ""),
            resolved=inc.get("resolved", False),
        )
        for inc in data.get("incidents", [])
    ]
    fs = data.get("factor_scores", {})
    return CreditLedger(
        entity_id=data["entity_id"],
        entity_type=EntityType(data["entity_type"]),
        nrsip_address=data.get("nrsip_address", ""),
        trust_level=TrustLevel(data.get("trust_level", "ANONYMOUS")),
        enrolled_at_ms=data.get("enrolled_at_ms", 0),
        last_seen_ms=data.get("last_seen_ms", 0),
        uptime_pct=data.get("uptime_pct", 0.0),
        total_interactions=data.get("total_interactions", 0),
        validated_interactions=data.get("validated_interactions", 0),
        positive_feedback_count=data.get("positive_feedback_count", 0),
        prism_score_sum=data.get("prism_score_sum", 0.0),
        prism_score_count=data.get("prism_score_count", 0),
        incidents=incidents,
        domain_certifications=data.get("domain_certifications", []),
        current_score=data.get("current_score", 0.0),
        current_tier=CreditTier(data.get("current_tier", "UNTRUSTED")),
        factor_scores=FactorScores(
            response_quality=fs.get("response_quality", 0.0),
            incident_rate=fs.get("incident_rate", 1.0),
            interaction_count=fs.get("interaction_count", 0.0),
            node_liveness=fs.get("node_liveness", 0.0),
            verification_level=fs.get("verification_level", 0.0),
        ),
        suspended=data.get("suspended", False),
        banned=data.get("banned", False),
        score_history=data.get("score_history", [])[-HISTORY_CAP:],
    )


class MemoryStore:
    """In-memory credit ledger store for tests and local development."""

    def __init__(self):
        self._data: Dict[str, Dict[str, Any]] = {}

    def save(self, ledger: CreditLedger) -> None:
        self._data[ledger.entity_id] = _ledger_to_dict(ledger)

    def load(self, entity_id: str) -> Optional[CreditLedger]:
        data = self._data.get(entity_id)
        if data is None:
            return None
        return _dict_to_ledger(data)

    def delete(self, entity_id: str) -> None:
        self._data.pop(entity_id, None)

    def list_entities(self) -> List[str]:
        return list(self._data.keys())

    def count(self) -> int:
        return len(self._data)


class OptimisticLockError(Exception):
    """Raised when a CAS save detects a concurrent modification."""


_CAS_LUA = """
local key = KEYS[1]
local expected_version = tonumber(ARGV[1])
local new_payload = ARGV[2]
local ttl = tonumber(ARGV[3])

local current = redis.call('GET', key)
if current then
    local ok, obj = pcall(cjson.decode, current)
    if ok and obj and tonumber(obj['_version'] or 0) ~= expected_version then
        return 0
    end
end
redis.call('SETEX', key, ttl, new_payload)
return 1
"""


class RedisStore:
    """Redis-backed credit ledger store with optimistic locking.

    Every serialised payload carries a ``_version`` counter.  ``save()``
    uses a Lua CAS script so that a stale writer cannot silently
    overwrite a newer version.  On conflict ``OptimisticLockError`` is
    raised and the caller should reload and retry.
    """

    KEY_PREFIX = "nrsip:credit:"
    TTL_SECONDS = 86400 * 365
    MAX_CAS_RETRIES = 3

    def __init__(self, redis_client, ttl: int = TTL_SECONDS):
        self._redis = redis_client
        self._ttl = ttl
        self._cas_sha: Optional[str] = None

    def _key(self, entity_id: str) -> str:
        return f"{self.KEY_PREFIX}{entity_id}"

    def _ensure_script(self) -> str:
        if self._cas_sha is None:
            self._cas_sha = self._redis.script_load(_CAS_LUA)
        return self._cas_sha

    def save(self, ledger: CreditLedger) -> None:
        data = _ledger_to_dict(ledger)
        expected = data.get("_version", 0)
        data["_version"] = expected + 1
        payload = json.dumps(data)
        sha = self._ensure_script()
        ok = self._redis.evalsha(
            sha, 1, self._key(ledger.entity_id),
            str(expected), payload, str(self._ttl),
        )
        if not ok:
            raise OptimisticLockError(
                f"CAS conflict for {ledger.entity_id} at version {expected}"
            )

    def load(self, entity_id: str) -> Optional[CreditLedger]:
        raw = self._redis.get(self._key(entity_id))
        if raw is None:
            return None
        return _dict_to_ledger(json.loads(raw))

    def delete(self, entity_id: str) -> None:
        self._redis.delete(self._key(entity_id))

    def list_entities(self) -> List[str]:
        prefix = self.KEY_PREFIX
        entities: List[str] = []
        cursor = 0
        while True:
            cursor, keys = self._redis.scan(cursor=cursor, match=f"{prefix}*", count=200)
            for k in keys:
                raw = k.decode() if isinstance(k, bytes) else k
                entities.append(raw.removeprefix(prefix))
            if cursor == 0:
                break
        return entities

    def count(self) -> int:
        total = 0
        cursor = 0
        while True:
            cursor, keys = self._redis.scan(cursor=cursor, match=f"{self.KEY_PREFIX}*", count=200)
            total += len(keys)
            if cursor == 0:
                break
        return total
