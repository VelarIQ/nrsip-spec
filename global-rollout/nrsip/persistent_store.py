"""NRS Persistent Knowledge Store — Redis-backed durable storage.

Uses the same Redis infrastructure deployed across every NRS service
(docker-compose, GKE Memorystore, Cloud Run env vars).

Persists:
  - CausalGraph (nodes + edges as hash maps)
  - Bayesian belief states per edge
  - Web-learned knowledge provenance
  - Source credibility history
  - Coherence commitments
  - User profiles and cross-session memory

Key namespace: nrs:knowledge:{table}:{id}
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("nrs.persistent-store")

REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD", "") or None
REDIS_DB = int(os.environ.get("NRS_KNOWLEDGE_REDIS_DB", "2"))
KEY_PREFIX = "nrs:knowledge"


def _redis_client():
    """Create a synchronous Redis client matching the project's standard pattern."""
    try:
        import redis
        return redis.Redis(
            host=REDIS_HOST, port=REDIS_PORT,
            password=REDIS_PASSWORD, db=REDIS_DB,
            decode_responses=True, socket_connect_timeout=3,
        )
    except ImportError:
        return None


class KnowledgeStore:
    """Redis-backed durable knowledge store.

    Falls back to in-memory dicts when Redis is unavailable (dev/testing).
    """

    def __init__(self, redis_client=None) -> None:
        self._redis = redis_client or _redis_client()
        self._fallback = self._redis is None
        self._mem: Dict[str, Dict[str, str]] = {}

        if not self._fallback:
            try:
                self._redis.ping()
                logger.info("Knowledge store connected to Redis %s:%d db=%d",
                            REDIS_HOST, REDIS_PORT, REDIS_DB)
            except Exception as e:
                logger.warning("Redis unavailable (%s) — using in-memory fallback", e)
                self._fallback = True
                self._redis = None

    def _key(self, table: str, item_id: str) -> str:
        return f"{KEY_PREFIX}:{table}:{item_id}"

    def _hset(self, table: str, item_id: str, data: Dict[str, str],
              ttl: Optional[int] = None) -> None:
        key = self._key(table, item_id)
        if self._fallback:
            self._mem[key] = data
        else:
            pipe = self._redis.pipeline()
            pipe.hset(key, mapping=data)
            if ttl:
                pipe.expire(key, ttl)
            pipe.execute()

    def _hget(self, table: str, item_id: str) -> Optional[Dict[str, str]]:
        key = self._key(table, item_id)
        if self._fallback:
            return self._mem.get(key)
        data = self._redis.hgetall(key)
        return data if data else None

    def _hdel(self, table: str, item_id: str) -> None:
        key = self._key(table, item_id)
        if self._fallback:
            self._mem.pop(key, None)
        else:
            self._redis.delete(key)

    def _scan_table(self, table: str, count: int = 500) -> List[str]:
        pattern = f"{KEY_PREFIX}:{table}:*"
        prefix_len = len(f"{KEY_PREFIX}:{table}:")
        if self._fallback:
            return [k[prefix_len:] for k in self._mem if k.startswith(f"{KEY_PREFIX}:{table}:")][:count]
        keys = []
        cursor = 0
        while len(keys) < count:
            cursor, batch = self._redis.scan(cursor, match=pattern, count=200)
            keys.extend(k[prefix_len:] if isinstance(k, str) else k.decode()[prefix_len:] for k in batch)
            if cursor == 0:
                break
        return keys[:count]

    def _table_count(self, table: str) -> int:
        if self._fallback:
            prefix = f"{KEY_PREFIX}:{table}:"
            return sum(1 for k in self._mem if k.startswith(prefix))
        return len(self._scan_table(table, count=100000))

    # ── Graph Persistence ───────────────────────────────────────────────

    def save_graph(self, graph) -> Dict[str, int]:
        t0 = time.time()

        node_count = 0
        pipe = None if self._fallback else self._redis.pipeline()
        for nid, node in graph._nodes.items():
            data = {
                "label": getattr(node, "label", nid),
                "domain": getattr(node, "domain", "general"),
                "properties": json.dumps(getattr(node, "properties", {})),
            }
            if self._fallback:
                self._mem[self._key("node", nid)] = data
            else:
                pipe.hset(self._key("node", nid), mapping=data)
            node_count += 1
            if not self._fallback and node_count % 500 == 0:
                pipe.execute()
                pipe = self._redis.pipeline()
        if pipe and not self._fallback:
            pipe.execute()

        edge_count = 0
        pipe = None if self._fallback else self._redis.pipeline()
        for eid, edge in graph._edges.items():
            rel = edge.relation.value if hasattr(edge.relation, "value") else str(edge.relation)
            data = {
                "source": edge.source, "target": edge.target,
                "relation": rel, "confidence": str(edge.confidence),
                "domain": edge.domain, "evidence": edge.evidence,
                "fact_id": getattr(edge, "fact_id", ""),
            }
            if self._fallback:
                self._mem[self._key("edge", eid)] = data
            else:
                pipe.hset(self._key("edge", eid), mapping=data)
            edge_count += 1
            if not self._fallback and edge_count % 500 == 0:
                pipe.execute()
                pipe = self._redis.pipeline()
        if pipe and not self._fallback:
            pipe.execute()

        elapsed = time.time() - t0
        logger.info("Saved graph to Redis: %d nodes, %d edges in %.2fs", node_count, edge_count, elapsed)
        return {"nodes": node_count, "edges": edge_count, "elapsed_s": elapsed}

    def load_graph(self, graph) -> Dict[str, int]:
        from .reasoning_graph import RelationType

        node_ids = self._scan_table("node", count=50000)
        node_count = 0
        for nid in node_ids:
            data = self._hget("node", nid)
            if data and nid not in graph._nodes:
                graph.add_node(nid, domain=data.get("domain", "general"))
                node_count += 1

        edge_ids = self._scan_table("edge", count=50000)
        edge_count = 0
        for eid in edge_ids:
            data = self._hget("edge", eid)
            if not data:
                continue
            try:
                rel_type = RelationType(data["relation"])
            except (ValueError, KeyError):
                rel_type = RelationType.RELATED_TO
            source = data.get("source", "")
            target = data.get("target", "")
            if source and target and not graph.has_edge(source, target, rel_type):
                graph.add_edge(
                    source, target, rel_type,
                    float(data.get("confidence", "0.5")),
                    domain=data.get("domain", "general"),
                    evidence=data.get("evidence", ""),
                    fact_id=data.get("fact_id", ""),
                )
                edge_count += 1

        logger.info("Loaded graph from Redis: %d nodes, %d edges", node_count, edge_count)
        return {"nodes": node_count, "edges": edge_count}

    # ── Bayesian State Persistence ──────────────────────────────────────

    def save_bayesian_states(self, confidence_mgr) -> int:
        beliefs = confidence_mgr._updater._beliefs if hasattr(confidence_mgr, "_updater") else {}
        count = 0
        pipe = None if self._fallback else self._redis.pipeline()
        for prop_id, state in beliefs.items():
            data = {
                "prior": str(state.prior),
                "posterior": str(state.posterior),
                "log_odds": str(getattr(state, "_log_odds", 0.0)),
                "uncertainty": str(state.uncertainty),
                "evidence_count": str(state.evidence_count),
            }
            if self._fallback:
                self._mem[self._key("bayesian", prop_id)] = data
            else:
                pipe.hset(self._key("bayesian", prop_id), mapping=data)
            count += 1
            if not self._fallback and count % 500 == 0:
                pipe.execute()
                pipe = self._redis.pipeline()
        if pipe and not self._fallback:
            pipe.execute()
        return count

    def load_bayesian_states(self, confidence_mgr) -> int:
        from .reasoning_bayesian import BeliefState as BayesianBelief

        beliefs = confidence_mgr._updater._beliefs if hasattr(confidence_mgr, "_updater") else {}
        state_ids = self._scan_table("bayesian", count=50000)
        count = 0
        for prop_id in state_ids:
            if prop_id in beliefs:
                continue
            data = self._hget("bayesian", prop_id)
            if not data:
                continue
            belief = BayesianBelief(
                proposition_id=prop_id,
                prior=float(data.get("prior", "0.5")),
                posterior=float(data.get("posterior", "0.5")),
            )
            if hasattr(belief, "_log_odds"):
                belief._log_odds = float(data.get("log_odds", "0.0"))
            beliefs[prop_id] = belief
            count += 1
        return count

    # ── Credibility Persistence ─────────────────────────────────────────

    def save_credibility(self, credibility_tracker) -> int:
        count = 0
        for domain, cred in getattr(credibility_tracker, "_domain_history", {}).items():
            data = {
                "trust_score": str(cred.get("trust_score", 0.5) if isinstance(cred, dict) else 0.5),
                "total": str(cred.get("total", 0) if isinstance(cred, dict) else 0),
                "accepted": str(cred.get("accepted", 0) if isinstance(cred, dict) else 0),
                "rejected": str(cred.get("rejected", 0) if isinstance(cred, dict) else 0),
            }
            self._hset("credibility", domain, data)
            count += 1
        return count

    # ── Web Knowledge Persistence ───────────────────────────────────────

    def save_web_fact(self, fact_id: str, subject: str, relation: str,
                       target: str, confidence: float, source_url: str = "",
                       source_domain: str = "", credibility: float = 0.5,
                       ingested: bool = False) -> None:
        self._hset("webfact", fact_id, {
            "subject": subject, "relation": relation, "target": target,
            "confidence": str(confidence), "source_url": source_url,
            "source_domain": source_domain, "credibility": str(credibility),
            "extracted_at": str(time.time()), "ingested": "1" if ingested else "0",
        })

    def get_web_facts(self, min_confidence: float = 0.0,
                       limit: int = 100) -> List[Dict[str, Any]]:
        fact_ids = self._scan_table("webfact", count=limit * 2)
        results = []
        for fid in fact_ids:
            data = self._hget("webfact", fid)
            if data and float(data.get("confidence", "0")) >= min_confidence:
                data["fact_id"] = fid
                results.append(data)
                if len(results) >= limit:
                    break
        return results

    # ── User Profile Persistence ────────────────────────────────────────

    def save_user_profile(self, user_id: str, profile: Dict[str, Any]) -> None:
        self._hset("user", user_id, {
            "display_name": str(profile.get("display_name", "")),
            "preferences": json.dumps(profile.get("preferences", {})),
            "belief_snapshot": json.dumps(profile.get("belief_snapshot", {})),
            "interaction_count": str(profile.get("interaction_count", 0)),
            "domains_of_interest": json.dumps(profile.get("domains_of_interest", [])),
            "first_seen": str(profile.get("first_seen", time.time())),
            "last_seen": str(time.time()),
            "credibility_score": str(profile.get("credibility_score", 0.5)),
        })

    def load_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        data = self._hget("user", user_id)
        if not data:
            return None
        return {
            "user_id": user_id,
            "display_name": data.get("display_name", ""),
            "preferences": json.loads(data.get("preferences", "{}")),
            "belief_snapshot": json.loads(data.get("belief_snapshot", "{}")),
            "interaction_count": int(data.get("interaction_count", "0")),
            "domains_of_interest": json.loads(data.get("domains_of_interest", "[]")),
            "first_seen": float(data.get("first_seen", "0")),
            "last_seen": float(data.get("last_seen", "0")),
            "credibility_score": float(data.get("credibility_score", "0.5")),
        }

    def list_users(self) -> List[str]:
        return self._scan_table("user", count=1000)

    # ── Conversation History ────────────────────────────────────────────

    def save_conversation_turn(self, user_id: str, session_id: str,
                                role: str, content: str,
                                concepts: List[str] = None,
                                confidence: float = 0.0) -> str:
        turn_id = f"{session_id}:{time.time():.6f}"
        data = {
            "user_id": user_id, "session_id": session_id,
            "role": role, "content": content,
            "concepts": json.dumps(concepts or []),
            "confidence": str(confidence),
            "timestamp": str(time.time()),
        }
        self._hset("conv", turn_id, data, ttl=86400 * 30)

        list_key = f"{KEY_PREFIX}:conv_index:{session_id}"
        if self._fallback:
            existing = self._mem.get(list_key, {})
            existing[turn_id] = str(time.time())
            self._mem[list_key] = existing
        else:
            self._redis.zadd(list_key, {turn_id: time.time()})
            self._redis.expire(list_key, 86400 * 30)

        return turn_id

    def get_conversation_history(self, user_id: str = "",
                                  session_id: str = "",
                                  limit: int = 50) -> List[Dict[str, Any]]:
        if session_id:
            list_key = f"{KEY_PREFIX}:conv_index:{session_id}"
            if self._fallback:
                index = self._mem.get(list_key, {})
                turn_ids = sorted(index.keys(), key=lambda k: float(index[k]), reverse=True)[:limit]
            else:
                turn_ids = self._redis.zrevrange(list_key, 0, limit - 1)
                if turn_ids:
                    turn_ids = [t if isinstance(t, str) else t.decode() for t in turn_ids]
                else:
                    turn_ids = []
        else:
            turn_ids = self._scan_table("conv", count=limit)

        results = []
        for tid in turn_ids:
            data = self._hget("conv", tid)
            if data:
                if user_id and data.get("user_id") != user_id:
                    continue
                data["concepts"] = json.loads(data.get("concepts", "[]"))
                data["turn_id"] = tid
                results.append(data)
        return results

    # ── Coherence Commitments ───────────────────────────────────────────

    def save_commitment(self, commitment_id: str, session_id: str,
                         subject: str, relation: str, obj: str,
                         confidence: float = 0.5) -> None:
        self._hset("commitment", commitment_id, {
            "session_id": session_id, "subject": subject,
            "relation": relation, "obj": obj,
            "timestamp": str(time.time()),
            "confidence": str(confidence),
        })

    def get_commitments(self, session_id: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        ids = self._scan_table("commitment", count=limit * 2)
        results = []
        for cid in ids:
            data = self._hget("commitment", cid)
            if data:
                if session_id and data.get("session_id") != session_id:
                    continue
                data["commitment_id"] = cid
                results.append(data)
                if len(results) >= limit:
                    break
        return results

    # ── Unified Save/Load ───────────────────────────────────────────────

    def save_all(self, graph=None, confidence_mgr=None,
                  credibility_tracker=None) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}
        if graph:
            stats["graph"] = self.save_graph(graph)
        if confidence_mgr:
            stats["bayesian"] = self.save_bayesian_states(confidence_mgr)
        if credibility_tracker:
            stats["credibility"] = self.save_credibility(credibility_tracker)
        stats["timestamp"] = time.time()
        stats["backend"] = "redis" if not self._fallback else "in-memory"
        return stats

    def load_all(self, graph=None, confidence_mgr=None) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}
        if graph:
            stats["graph"] = self.load_graph(graph)
        if confidence_mgr:
            stats["bayesian"] = self.load_bayesian_states(confidence_mgr)
        stats["timestamp"] = time.time()
        stats["backend"] = "redis" if not self._fallback else "in-memory"
        return stats

    # ── Stats ───────────────────────────────────────────────────────────

    @property
    def stats(self) -> Dict[str, Any]:
        tables = ["node", "edge", "bayesian", "credibility",
                   "webfact", "user", "conv", "commitment"]
        counts = {}
        for t in tables:
            counts[t] = self._table_count(t)
        return {
            "backend": "redis" if not self._fallback else "in-memory",
            "redis_host": REDIS_HOST if not self._fallback else None,
            "redis_db": REDIS_DB if not self._fallback else None,
            "counts": counts,
        }

    def close(self) -> None:
        if self._redis and hasattr(self._redis, "close"):
            self._redis.close()
