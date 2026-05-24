"""Session and replay store abstractions for distributed NRSIP deployments.

Provides pluggable backends for Redis (production) and in-memory (testing).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class SessionStore(ABC):
    """Abstract session/replay store consumed by integrity gates and gateways."""

    @abstractmethod
    def register_nonce(self, nonce: bytes, ttl_seconds: float) -> bool:
        """Return True if nonce is new (first seen), False if replay."""
        ...

    @abstractmethod
    def store_session(self, session_id: str, data: Dict[str, str], ttl_seconds: int) -> None:
        ...

    @abstractmethod
    def get_session(self, session_id: str) -> Optional[Dict[str, str]]:
        ...

    @abstractmethod
    def delete_session(self, session_id: str) -> None:
        ...

    @abstractmethod
    def update_session_field(self, session_id: str, field: str, value: str) -> None:
        ...


class InMemorySessionStore(SessionStore):
    """Process-local store for testing and single-node development."""

    def __init__(self):
        self._nonces: Dict[str, float] = {}
        self._sessions: Dict[str, Dict[str, str]] = {}
        self._ttls: Dict[str, float] = {}

    def _purge(self, now: float) -> None:
        expired_nonces = [k for k, ts in self._nonces.items() if now - ts > 300]
        for k in expired_nonces:
            del self._nonces[k]
        expired_sessions = [
            k for k, exp in self._ttls.items() if now > exp
        ]
        for k in expired_sessions:
            self._sessions.pop(k, None)
            del self._ttls[k]

    def register_nonce(self, nonce: bytes, ttl_seconds: float) -> bool:
        now = time.time()
        self._purge(now)
        key = nonce.hex()
        if key in self._nonces:
            return False
        self._nonces[key] = now
        return True

    def register(self, nonce: bytes, now: float, ttl_seconds: float) -> bool:
        """Compatibility method for ReplayStore protocol."""
        key = nonce.hex() if isinstance(nonce, bytes) else str(nonce)
        if key in self._nonces:
            return False
        self._nonces[key] = now
        return True

    def store_session(self, session_id: str, data: Dict[str, str], ttl_seconds: int) -> None:
        self._sessions[session_id] = dict(data)
        self._ttls[session_id] = time.time() + ttl_seconds

    def get_session(self, session_id: str) -> Optional[Dict[str, str]]:
        now = time.time()
        exp = self._ttls.get(session_id)
        if exp and now > exp:
            self._sessions.pop(session_id, None)
            self._ttls.pop(session_id, None)
            return None
        return self._sessions.get(session_id)

    def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._ttls.pop(session_id, None)

    def update_session_field(self, session_id: str, field: str, value: str) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            session[field] = value


class RedisSessionStore(SessionStore):
    """Redis-backed distributed session/replay store.

    Uses SET NX EX for nonce registration (atomic replay protection).
    Uses HSET/HGETALL for session data with TTL via EXPIRE.
    """

    def __init__(self, redis_client: Any, namespace: str = "nrsip"):
        self._redis = redis_client
        self._ns = namespace

    def register_nonce(self, nonce: bytes, ttl_seconds: float) -> bool:
        key = f"{self._ns}:nonce:{nonce.hex()}"
        ttl = max(1, int(ttl_seconds))
        result = self._redis.set(key, "1", nx=True, ex=ttl)
        return bool(result)

    def register(self, nonce: bytes, now: float, ttl_seconds: float) -> bool:
        return self.register_nonce(nonce, ttl_seconds)

    def store_session(self, session_id: str, data: Dict[str, str], ttl_seconds: int) -> None:
        key = f"{self._ns}:session:{session_id}"
        self._redis.hset(key, mapping=data)
        self._redis.expire(key, ttl_seconds)

    def get_session(self, session_id: str) -> Optional[Dict[str, str]]:
        key = f"{self._ns}:session:{session_id}"
        data = self._redis.hgetall(key)
        return data if data else None

    def delete_session(self, session_id: str) -> None:
        key = f"{self._ns}:session:{session_id}"
        self._redis.delete(key)

    def update_session_field(self, session_id: str, field: str, value: str) -> None:
        key = f"{self._ns}:session:{session_id}"
        self._redis.hset(key, field, value)
