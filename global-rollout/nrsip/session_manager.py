"""Conversation session persistence for request/response turn replay."""

from __future__ import annotations

import json
import secrets
import time
from typing import Any, List, Optional

from .metacognition_types import ConversationTurn


def _now_ms() -> int:
    return int(time.time() * 1000)


class SessionManager:
    """Small async/session-store abstraction used by API and orchestration layers."""

    def __init__(self, redis_client: Optional[Any], ttl_seconds: int = 1800,
                 namespace: str = "nrs:sess") -> None:
        self._redis = redis_client
        self._ttl = int(max(1, ttl_seconds))
        self._ns = namespace

    @staticmethod
    def generate_session_id() -> str:
        return f"sess-{secrets.token_hex(8)}"

    def _key(self, session_id: str) -> str:
        return f"{self._ns}:{session_id}"

    async def store_turn(self, session_id: str, turn: ConversationTurn) -> None:
        if not self._redis:
            return
        history = await self.load(session_id)
        history.append(
            turn
            if isinstance(turn, ConversationTurn)
            else ConversationTurn(**turn)
        )
        payload = self.to_history_dicts(history)
        await self._redis.set(self._key(session_id), json.dumps(payload), ex=self._ttl)

    async def store_exchange(self, session_id: str, user_text: str,
                            assistant_text: str) -> None:
        await self.store_turn(session_id, ConversationTurn(role="user", content=user_text, timestamp_ms=_now_ms()))
        await self.store_turn(session_id, ConversationTurn(role="assistant", content=assistant_text, timestamp_ms=_now_ms()))

    async def load(self, session_id: str) -> List[ConversationTurn]:
        if not self._redis:
            return []
        raw = await self._redis.get(self._key(session_id))
        if raw is None:
            return []
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            data = json.loads(raw) if isinstance(raw, str) else raw
            turns: List[ConversationTurn] = []
            for row in data or []:
                if isinstance(row, dict):
                    turns.append(
                        ConversationTurn(
                            role=row.get("role", "user"),
                            content=row.get("content", ""),
                            timestamp_ms=int(row.get("timestamp_ms", _now_ms())),
                            metadata=row.get("metadata", {}),
                        )
                    )
            return turns
        except Exception:
            return []

    async def delete(self, session_id: str) -> None:
        if not self._redis:
            return
        try:
            await self._redis.delete(self._key(session_id))
        except Exception:
            return

    @staticmethod
    def to_history_dicts(history: List[ConversationTurn]) -> List[dict]:
        return [{"role": turn.role, "content": turn.content} for turn in history]

    async def append(self, session_id: str, turns: List[ConversationTurn]) -> None:
        if not turns:
            return
        history = await self.load(session_id)
        history.extend(turns)
        payload = self.to_history_dicts(history)
        if self._redis:
            await self._redis.set(self._key(session_id), json.dumps(payload), ex=self._ttl)
