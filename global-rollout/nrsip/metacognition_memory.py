"""NRS Metacognition — Memory Stack.

Provides the persistence and retrieval layer for all metacognitive
state: sessions, user models, episodic memory with semantic recall,
goal state, lessons, and strategy snapshots.

Storage backends are pluggable.  The default ``InMemoryMetaStore``
works without infrastructure for development and testing.
``RedisMetaStore`` wraps an ``aioredis`` pool for production.

Retention and scoping rules
---------------------------
- L1 (Ephemeral/Session): TTL = session duration, max 50 turns.
- L2 (User Model): TTL = 365 days from last interaction, versioned.
- L3 (Episodic): TTL = 90 days, max 500 episodes per user.
- L4 (Lessons): TTL = none (permanent until invalidated), max 1000.
- L5 (Strategy Snapshots): TTL = none, max 100 per user.
- Goal State: TTL = session duration + 24 h grace.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from nrsip.metacognition_types import (
    ConversationEpisode,
    GoalState,
    LessonRecord,
    StrategyPolicySnapshot,
    UserModel,
    _now_ms,
    _uid,
)

logger = logging.getLogger("nrs.metacognition.memory")


# ── Abstract store ───────────────────────────────────────────────────────────

class MetaStore(ABC):
    """Backend-agnostic persistence interface for metacognitive objects."""

    # -- Session / Episode --------------------------------------------------

    @abstractmethod
    async def save_episode(self, episode: ConversationEpisode) -> None: ...

    @abstractmethod
    async def load_episode(self, episode_id: str) -> Optional[ConversationEpisode]: ...

    @abstractmethod
    async def list_episodes(self, user_id: str, limit: int = 20) -> List[ConversationEpisode]: ...

    @abstractmethod
    async def search_episodes_semantic(
        self, user_id: str, query: str, top_k: int = 5,
    ) -> List[Tuple[ConversationEpisode, float]]: ...

    # -- User Model ---------------------------------------------------------

    @abstractmethod
    async def save_user_model(self, model: UserModel) -> None: ...

    @abstractmethod
    async def load_user_model(self, user_id: str) -> Optional[UserModel]: ...

    # -- Goal State ---------------------------------------------------------

    @abstractmethod
    async def save_goal(self, goal: GoalState) -> None: ...

    @abstractmethod
    async def load_active_goal(self, session_id: str) -> Optional[GoalState]: ...

    # -- Lessons ------------------------------------------------------------

    @abstractmethod
    async def save_lesson(self, lesson: LessonRecord) -> None: ...

    @abstractmethod
    async def load_lessons(
        self, user_id: str, domain: str = "", limit: int = 50,
    ) -> List[LessonRecord]: ...

    @abstractmethod
    async def search_lessons_semantic(
        self, user_id: str, query: str, top_k: int = 5,
    ) -> List[Tuple[LessonRecord, float]]: ...

    # -- Strategy Snapshot --------------------------------------------------

    @abstractmethod
    async def save_snapshot(self, snapshot: StrategyPolicySnapshot) -> None: ...

    @abstractmethod
    async def load_latest_snapshot(self, user_id: str) -> Optional[StrategyPolicySnapshot]: ...


# ── Semantic similarity (TF-IDF word-overlap) ────────────────────────────────

_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "has",
    "have", "had", "do", "does", "did", "will", "can", "may", "in",
    "of", "to", "for", "on", "with", "at", "by", "from", "as", "or",
    "and", "but", "not", "it", "its", "this", "that", "i", "you", "we",
    "they", "my", "your", "me", "so", "if", "all", "no", "any", "up",
    "out", "about", "what", "which", "how", "when", "where", "who",
})


def _tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, remove stop words."""
    tokens: List[str] = []
    for w in text.lower().split():
        w = w.strip(".,!?;:\"'()-[]{}/*")
        if len(w) > 2 and w not in _STOP_WORDS:
            tokens.append(w)
    return tokens


class _TFIDFIndex:
    """Lightweight TF-IDF index for semantic recall without external deps.

    Unlike the previous SHA-256 hash approach, this produces real
    term-frequency vectors so that "speed of light" and "how fast does
    light travel" share vocabulary and score high similarity.
    """

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}
        self._doc_count: int = 0
        self._doc_freq: Dict[str, int] = {}
        self._vectors: Dict[str, Dict[str, float]] = {}

    def add(self, doc_id: str, text: str) -> None:
        tokens = _tokenize(text)
        if not tokens:
            return
        tf: Dict[str, float] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0.0) + 1.0
        max_tf = max(tf.values()) if tf else 1.0
        for t in tf:
            tf[t] = 0.5 + 0.5 * (tf[t] / max_tf)

        old_tokens = set()
        if doc_id in self._vectors:
            old_tokens = set(self._vectors[doc_id].keys())
            for ot in old_tokens:
                self._doc_freq[ot] = max(0, self._doc_freq.get(ot, 1) - 1)
        else:
            self._doc_count += 1

        for t in tf:
            self._doc_freq[t] = self._doc_freq.get(t, 0) + 1
            if t not in self._vocab:
                self._vocab[t] = len(self._vocab)

        self._vectors[doc_id] = tf
        self._recompute_idf()

    def remove(self, doc_id: str) -> None:
        vec = self._vectors.pop(doc_id, None)
        if vec:
            self._doc_count = max(0, self._doc_count - 1)
            for t in vec:
                self._doc_freq[t] = max(0, self._doc_freq.get(t, 1) - 1)
            self._recompute_idf()

    def query(self, text: str, doc_ids: Optional[List[str]] = None,
              top_k: int = 5) -> List[Tuple[str, float]]:
        tokens = _tokenize(text)
        if not tokens:
            return []
        q_tf: Dict[str, float] = {}
        for t in tokens:
            q_tf[t] = q_tf.get(t, 0.0) + 1.0
        max_tf = max(q_tf.values()) if q_tf else 1.0
        for t in q_tf:
            q_tf[t] = 0.5 + 0.5 * (q_tf[t] / max_tf)

        q_vec = {t: tf * self._idf.get(t, 0.0) for t, tf in q_tf.items()}

        candidates = doc_ids if doc_ids is not None else list(self._vectors.keys())
        scored: List[Tuple[str, float]] = []
        for did in candidates:
            d_tf = self._vectors.get(did)
            if not d_tf:
                continue
            d_vec = {t: tf * self._idf.get(t, 0.0) for t, tf in d_tf.items()}
            score = _cosine_sparse(q_vec, d_vec)
            if score > 0.01:
                scored.append((did, score))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    def _recompute_idf(self) -> None:
        n = max(self._doc_count, 1)
        self._idf = {}
        for term, df in self._doc_freq.items():
            self._idf[term] = math.log((n + 1) / (df + 1)) + 1.0


def _cosine_sparse(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Cosine similarity over sparse term-weight dicts."""
    shared = set(a.keys()) & set(b.keys())
    if not shared:
        return 0.0
    dot = sum(a[k] * b[k] for k in shared)
    norm_a = math.sqrt(sum(v * v for v in a.values())) or 1e-9
    norm_b = math.sqrt(sum(v * v for v in b.values())) or 1e-9
    return dot / (norm_a * norm_b)


def _text_signature(text: str, dim: int = 128) -> List[float]:
    """Legacy hash-based signature (kept for RedisMetaStore compatibility)."""
    h = hashlib.sha256(text.lower().encode("utf-8")).digest()
    expanded = h
    while len(expanded) < dim * 4:
        h = hashlib.sha256(h).digest()
        expanded += h
    sig: List[float] = []
    for i in range(dim):
        byte_val = expanded[i % len(expanded)]
        sig.append((byte_val / 127.5) - 1.0)
    return sig


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1e-9
    norm_b = math.sqrt(sum(y * y for y in b)) or 1e-9
    return dot / (norm_a * norm_b)


# ── In-memory implementation ─────────────────────────────────────────────────

class InMemoryMetaStore(MetaStore):
    """Development/test store.  No durability, no external deps."""

    EPISODE_LIMIT = 500
    LESSON_LIMIT = 1000
    SNAPSHOT_LIMIT = 100

    def __init__(self) -> None:
        self._episodes: Dict[str, ConversationEpisode] = OrderedDict()
        self._user_models: Dict[str, UserModel] = {}
        self._goals: Dict[str, GoalState] = {}
        self._lessons: Dict[str, LessonRecord] = OrderedDict()
        self._snapshots: Dict[str, StrategyPolicySnapshot] = OrderedDict()

        self._episode_index = _TFIDFIndex()
        self._lesson_index = _TFIDFIndex()

    # -- Episodes -----------------------------------------------------------

    async def save_episode(self, episode: ConversationEpisode) -> None:
        self._episodes[episode.episode_id] = episode
        sig_text = f"{episode.summary} {' '.join(episode.running_themes)} {' '.join(episode.entities)}"
        turn_text = " ".join(t.content for t in episode.turns[-6:])
        self._episode_index.add(episode.episode_id, f"{sig_text} {turn_text}")
        self._enforce_episode_limit(episode.user_id)

    async def load_episode(self, episode_id: str) -> Optional[ConversationEpisode]:
        return self._episodes.get(episode_id)

    async def list_episodes(self, user_id: str, limit: int = 20) -> List[ConversationEpisode]:
        matches = [e for e in self._episodes.values() if e.user_id == user_id]
        matches.sort(key=lambda e: e.updated_at_ms, reverse=True)
        return matches[:limit]

    async def search_episodes_semantic(
        self, user_id: str, query: str, top_k: int = 5,
    ) -> List[Tuple[ConversationEpisode, float]]:
        user_eids = [eid for eid, ep in self._episodes.items()
                     if ep.user_id == user_id]
        if not user_eids:
            return []
        hits = self._episode_index.query(query, doc_ids=user_eids, top_k=top_k)
        results: List[Tuple[ConversationEpisode, float]] = []
        for eid, score in hits:
            ep = self._episodes.get(eid)
            if ep:
                results.append((ep, score))
        return results

    def _enforce_episode_limit(self, user_id: str) -> None:
        user_eps = [eid for eid, ep in self._episodes.items()
                    if ep.user_id == user_id]
        while len(user_eps) > self.EPISODE_LIMIT:
            oldest = user_eps.pop(0)
            self._episodes.pop(oldest, None)
            self._episode_index.remove(oldest)

    # -- User Model ---------------------------------------------------------

    async def save_user_model(self, model: UserModel) -> None:
        self._user_models[model.user_id] = model

    async def load_user_model(self, user_id: str) -> Optional[UserModel]:
        return self._user_models.get(user_id)

    # -- Goal ---------------------------------------------------------------

    async def save_goal(self, goal: GoalState) -> None:
        self._goals[goal.session_id] = goal

    async def load_active_goal(self, session_id: str) -> Optional[GoalState]:
        goal = self._goals.get(session_id)
        if goal and goal.status == "active":
            return goal
        return None

    # -- Lessons ------------------------------------------------------------

    async def save_lesson(self, lesson: LessonRecord) -> None:
        self._lessons[lesson.lesson_id] = lesson
        self._lesson_index.add(
            lesson.lesson_id,
            f"{lesson.description} {lesson.domain} {lesson.lesson_type} {' '.join(lesson.reuse_conditions)}")
        self._enforce_lesson_limit(lesson.user_id)

    async def load_lessons(
        self, user_id: str, domain: str = "", limit: int = 50,
    ) -> List[LessonRecord]:
        matches = [l for l in self._lessons.values()
                   if l.user_id == user_id and not l.invalidated
                   and (not domain or l.domain == domain)]
        matches.sort(key=lambda l: l.created_at_ms, reverse=True)
        return matches[:limit]

    async def search_lessons_semantic(
        self, user_id: str, query: str, top_k: int = 5,
    ) -> List[Tuple[LessonRecord, float]]:
        user_lids = [lid for lid, les in self._lessons.items()
                     if les.user_id == user_id and not les.invalidated]
        if not user_lids:
            return []
        hits = self._lesson_index.query(query, doc_ids=user_lids, top_k=top_k)
        results: List[Tuple[LessonRecord, float]] = []
        for lid, score in hits:
            les = self._lessons.get(lid)
            if les:
                results.append((les, score))
        return results

    def _enforce_lesson_limit(self, user_id: str) -> None:
        user_lessons = [lid for lid, l in self._lessons.items()
                        if l.user_id == user_id]
        while len(user_lessons) > self.LESSON_LIMIT:
            oldest = user_lessons.pop(0)
            self._lessons.pop(oldest, None)
            self._lesson_index.remove(oldest)

    # -- Strategy Snapshot --------------------------------------------------

    async def save_snapshot(self, snapshot: StrategyPolicySnapshot) -> None:
        self._snapshots[snapshot.snapshot_id] = snapshot
        user_snaps = [sid for sid, s in self._snapshots.items()
                      if s.user_id == snapshot.user_id]
        while len(user_snaps) > self.SNAPSHOT_LIMIT:
            oldest = user_snaps.pop(0)
            self._snapshots.pop(oldest, None)

    async def load_latest_snapshot(self, user_id: str) -> Optional[StrategyPolicySnapshot]:
        candidates = [s for s in self._snapshots.values()
                      if s.user_id == user_id]
        if not candidates:
            return None
        return max(candidates, key=lambda s: s.version)


# ── Redis-backed implementation ──────────────────────────────────────────────

class RedisMetaStore(MetaStore):
    """Production store backed by an aioredis connection pool.

    Key schema:
        meta:ep:{episode_id}            -> JSON(ConversationEpisode)
        meta:ep_idx:{user_id}           -> sorted set (episode_id, updated_at_ms)
        meta:user:{user_id}             -> JSON(UserModel)
        meta:goal:{session_id}          -> JSON(GoalState)
        meta:les:{lesson_id}            -> JSON(LessonRecord)
        meta:les_idx:{user_id}          -> sorted set (lesson_id, created_at_ms)
        meta:snap:{snapshot_id}         -> JSON(StrategyPolicySnapshot)
        meta:snap_latest:{user_id}      -> snapshot_id of latest version
    """

    EPISODE_TTL = 90 * 86400       # 90 days
    USER_MODEL_TTL = 365 * 86400   # 1 year
    GOAL_TTL = 25 * 3600           # session + 24 h grace

    def __init__(self, redis_pool) -> None:  # type: ignore[type-arg]
        self._r = redis_pool

    async def save_episode(self, episode: ConversationEpisode) -> None:
        key = f"meta:ep:{episode.episode_id}"
        await self._r.set(key, json.dumps(episode.to_dict()), ex=self.EPISODE_TTL)
        idx_key = f"meta:ep_idx:{episode.user_id}"
        await self._r.zadd(idx_key, {episode.episode_id: episode.updated_at_ms})
        await self._r.zremrangebyrank(idx_key, 0, -501)

    async def load_episode(self, episode_id: str) -> Optional[ConversationEpisode]:
        raw = await self._r.get(f"meta:ep:{episode_id}")
        if not raw:
            return None
        return ConversationEpisode.from_dict(json.loads(raw))

    async def list_episodes(self, user_id: str, limit: int = 20) -> List[ConversationEpisode]:
        idx_key = f"meta:ep_idx:{user_id}"
        ids = await self._r.zrevrange(idx_key, 0, limit - 1)
        episodes: List[ConversationEpisode] = []
        for eid in ids:
            ep = await self.load_episode(eid if isinstance(eid, str) else eid.decode())
            if ep:
                episodes.append(ep)
        return episodes

    async def search_episodes_semantic(
        self, user_id: str, query: str, top_k: int = 5,
    ) -> List[Tuple[ConversationEpisode, float]]:
        episodes = await self.list_episodes(user_id, limit=100)
        q_sig = _text_signature(query)
        scored: List[Tuple[ConversationEpisode, float]] = []
        for ep in episodes:
            sig_text = f"{ep.summary} {' '.join(ep.running_themes)}"
            ep_sig = _text_signature(sig_text)
            score = _cosine(q_sig, ep_sig)
            scored.append((ep, score))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    async def save_user_model(self, model: UserModel) -> None:
        key = f"meta:user:{model.user_id}"
        await self._r.set(key, json.dumps(model.to_dict()), ex=self.USER_MODEL_TTL)

    async def load_user_model(self, user_id: str) -> Optional[UserModel]:
        raw = await self._r.get(f"meta:user:{user_id}")
        if not raw:
            return None
        return UserModel.from_dict(json.loads(raw))

    async def save_goal(self, goal: GoalState) -> None:
        key = f"meta:goal:{goal.session_id}"
        await self._r.set(key, json.dumps(goal.to_dict()), ex=self.GOAL_TTL)

    async def load_active_goal(self, session_id: str) -> Optional[GoalState]:
        raw = await self._r.get(f"meta:goal:{session_id}")
        if not raw:
            return None
        goal = GoalState.from_dict(json.loads(raw))
        if goal.status == "active":
            return goal
        return None

    async def save_lesson(self, lesson: LessonRecord) -> None:
        key = f"meta:les:{lesson.lesson_id}"
        await self._r.set(key, json.dumps(lesson.to_dict()))
        idx_key = f"meta:les_idx:{lesson.user_id}"
        await self._r.zadd(idx_key, {lesson.lesson_id: lesson.created_at_ms})
        await self._r.zremrangebyrank(idx_key, 0, -1001)

    async def load_lessons(
        self, user_id: str, domain: str = "", limit: int = 50,
    ) -> List[LessonRecord]:
        idx_key = f"meta:les_idx:{user_id}"
        ids = await self._r.zrevrange(idx_key, 0, limit * 2)
        lessons: List[LessonRecord] = []
        for lid in ids:
            raw = await self._r.get(f"meta:les:{lid if isinstance(lid, str) else lid.decode()}")
            if not raw:
                continue
            les = LessonRecord.from_dict(json.loads(raw))
            if les.invalidated:
                continue
            if domain and les.domain != domain:
                continue
            lessons.append(les)
            if len(lessons) >= limit:
                break
        return lessons

    async def search_lessons_semantic(
        self, user_id: str, query: str, top_k: int = 5,
    ) -> List[Tuple[LessonRecord, float]]:
        lessons = await self.load_lessons(user_id, limit=200)
        q_sig = _text_signature(query)
        scored: List[Tuple[LessonRecord, float]] = []
        for les in lessons:
            ls = _text_signature(f"{les.description} {les.domain}")
            score = _cosine(q_sig, ls)
            scored.append((les, score))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    async def save_snapshot(self, snapshot: StrategyPolicySnapshot) -> None:
        key = f"meta:snap:{snapshot.snapshot_id}"
        await self._r.set(key, json.dumps(snapshot.to_dict()))
        await self._r.set(f"meta:snap_latest:{snapshot.user_id}", snapshot.snapshot_id)

    async def load_latest_snapshot(self, user_id: str) -> Optional[StrategyPolicySnapshot]:
        sid = await self._r.get(f"meta:snap_latest:{user_id}")
        if not sid:
            return None
        raw = await self._r.get(f"meta:snap:{sid if isinstance(sid, str) else sid.decode()}")
        if not raw:
            return None
        return StrategyPolicySnapshot.from_dict(json.loads(raw))


# ── Unified Memory Facade ────────────────────────────────────────────────────

class MetacognitionMemory:
    """High-level facade used by the metacognition engine.

    Coordinates loading/saving across all object types, applies retention
    rules, and provides a single entry point for the rest of the system.
    """

    def __init__(self, store: Optional[MetaStore] = None) -> None:
        self.store = store or InMemoryMetaStore()

    # -- Episode lifecycle --------------------------------------------------

    async def start_episode(self, session_id: str,
                            user_id: str) -> ConversationEpisode:
        ep = ConversationEpisode(session_id=session_id, user_id=user_id)
        await self.store.save_episode(ep)
        return ep

    async def record_turn(self, episode_id: str, role: str, content: str,
                          metadata: Optional[Dict[str, Any]] = None) -> None:
        ep = await self.store.load_episode(episode_id)
        if not ep:
            logger.warning("Episode %s not found for turn recording", episode_id)
            return
        ep.append_turn(role, content, metadata)
        await self.store.save_episode(ep)

    async def finalize_episode(self, episode_id: str, summary: str,
                               entities: List[str], claims: List[str],
                               themes: List[str],
                               outcome: str = "unknown") -> None:
        ep = await self.store.load_episode(episode_id)
        if not ep:
            return
        ep.summary = summary
        ep.entities = entities
        ep.claims = claims
        ep.running_themes = themes
        ep.outcome = __import__("nrsip.metacognition_types",
                                fromlist=["EpisodeOutcome"]).EpisodeOutcome(outcome)
        ep.updated_at_ms = _now_ms()
        await self.store.save_episode(ep)

    async def recall_similar_episodes(
        self, user_id: str, query: str, top_k: int = 5,
    ) -> List[ConversationEpisode]:
        results = await self.store.search_episodes_semantic(user_id, query, top_k)
        return [ep for ep, _score in results]

    # -- User model ---------------------------------------------------------

    async def get_or_create_user(self, user_id: str) -> UserModel:
        model = await self.store.load_user_model(user_id)
        if model is None:
            model = UserModel(user_id=user_id)
            await self.store.save_user_model(model)
        return model

    async def update_user(self, model: UserModel) -> None:
        model.touch()
        await self.store.save_user_model(model)

    # -- Goal state ---------------------------------------------------------

    async def get_or_create_goal(self, session_id: str) -> GoalState:
        goal = await self.store.load_active_goal(session_id)
        if goal is None:
            goal = GoalState(session_id=session_id)
            await self.store.save_goal(goal)
        return goal

    async def update_goal(self, goal: GoalState) -> None:
        goal.updated_at_ms = _now_ms()
        await self.store.save_goal(goal)

    # -- Lessons ------------------------------------------------------------

    async def store_lesson(self, lesson: LessonRecord) -> None:
        await self.store.save_lesson(lesson)

    async def recall_relevant_lessons(
        self, user_id: str, query: str, top_k: int = 5,
    ) -> List[LessonRecord]:
        results = await self.store.search_lessons_semantic(user_id, query, top_k)
        return [les for les, _score in results]

    # -- Strategy snapshot --------------------------------------------------

    async def get_or_create_strategy(
        self, user_id: str,
    ) -> StrategyPolicySnapshot:
        snap = await self.store.load_latest_snapshot(user_id)
        if snap is None:
            snap = StrategyPolicySnapshot(user_id=user_id)
            await self.store.save_snapshot(snap)
        return snap

    async def save_strategy(self, snapshot: StrategyPolicySnapshot) -> None:
        await self.store.save_snapshot(snapshot)
