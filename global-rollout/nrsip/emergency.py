"""NRSIP emergency subsystem: killswitch, quarantine, and guarded pipeline.

Patent Continuation E — Emergency broadcast, node quarantine, and
safety-critical processing halt.  All operations are auditable and
thread-safe via internal locking.

Subsystem responsibilities:
  - EmergencyLevel/EmergencyBroadcast: typed shutdown severity + signed broadcast.
  - Killswitch: globally halt or resume request processing.
  - QuarantineManager: isolate misbehaving nodes with timestamped records.
  - GuardedPipeline: decorator around any processing callable that enforces
    killswitch and quarantine checks before execution.
  - build_emergency_broadcast: convenience factory with HMAC signing.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger("nrsip.emergency")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class EmergencyLevel(str, Enum):
    """Severity tiers for emergency broadcasts (Patent Continuation E §3.1)."""
    ALERT = "alert"
    CRITICAL = "critical"
    SHUTDOWN = "shutdown"


# ---------------------------------------------------------------------------
# Data records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EmergencyBroadcast:
    """Immutable, signed emergency broadcast record.

    Patent Continuation E §3.2 — each broadcast carries an HMAC signature
    over (broadcast_id || level || reason || source_node) so receivers can
    verify authenticity before acting.
    """
    broadcast_id: str
    level: EmergencyLevel
    reason: str
    source_node: str
    affected_nodes: List[str]
    timestamp: float
    signature: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "broadcast_id": self.broadcast_id,
            "level": self.level.value,
            "reason": self.reason,
            "source_node": self.source_node,
            "affected_nodes": list(self.affected_nodes),
            "timestamp": self.timestamp,
            "signature": self.signature,
        }


@dataclass
class QuarantineRecord:
    """Timestamped quarantine record for an isolated node.

    Patent Continuation E §4.1 — every quarantine action records the
    originating reason and severity for post-incident audit.
    """
    node_id: str
    reason: str
    severity: EmergencyLevel
    quarantined_at: float = field(default_factory=time.time)
    released_at: Optional[float] = None

    @property
    def is_active(self) -> bool:
        return self.released_at is None


# ---------------------------------------------------------------------------
# Killswitch
# ---------------------------------------------------------------------------

class Killswitch:
    """Global processing halt gate (Patent Continuation E §3.3).

    When activated, all guarded pipelines must refuse new work until the
    killswitch is explicitly deactivated with a valid authorization key.
    Activation and deactivation events are logged for audit.
    """

    _DEACTIVATION_KEY = "NRS-EMERGENCY-OVERRIDE-001"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._reason: Optional[str] = None
        self._level: Optional[EmergencyLevel] = None
        self._source_node: Optional[str] = None
        self._activated_at: Optional[float] = None
        self._broadcasts: List[EmergencyBroadcast] = []

    def activate(
        self,
        reason: str,
        level: EmergencyLevel,
        source_node: str,
        signing_key: str = "",
        affected_nodes: Optional[List[str]] = None,
    ) -> EmergencyBroadcast:
        """Halt all processing and emit a signed emergency broadcast.

        Patent Continuation E §3.3 — the killswitch transitions to
        active state, and a broadcast is returned for distribution to
        affected nodes.
        """
        with self._lock:
            self._active = True
            self._reason = reason
            self._level = level
            self._source_node = source_node
            self._activated_at = time.time()

            broadcast = build_emergency_broadcast(
                level=level,
                reason=reason,
                source_node=source_node,
                signing_key=signing_key,
                affected_nodes=affected_nodes or [],
            )
            self._broadcasts.append(broadcast)
            logger.warning(
                "Killswitch ACTIVATED  level=%s  reason=%s  source=%s",
                level.value, reason, source_node,
            )
            return broadcast

    def deactivate(self, authorization_key: str) -> bool:
        """Resume processing if the authorization key is valid.

        Returns True on successful deactivation, False if the key is
        rejected or the killswitch is already inactive.
        """
        with self._lock:
            if not self._active:
                return False
            if not hmac.compare_digest(authorization_key, self._DEACTIVATION_KEY):
                logger.error("Killswitch deactivation REJECTED — bad key")
                return False
            self._active = False
            logger.info("Killswitch DEACTIVATED")
            return True

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "reason": self._reason,
                "level": self._level.value if self._level else None,
                "source_node": self._source_node,
                "activated_at": self._activated_at,
                "total_broadcasts": len(self._broadcasts),
            }


# ---------------------------------------------------------------------------
# QuarantineManager
# ---------------------------------------------------------------------------

class QuarantineManager:
    """Node-level quarantine registry (Patent Continuation E §4).

    Tracks isolated nodes with timestamped records.  All mutations are
    serialized under an internal lock.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: Dict[str, QuarantineRecord] = {}

    def quarantine_node(
        self,
        node_id: str,
        reason: str,
        severity: EmergencyLevel,
    ) -> QuarantineRecord:
        """Place *node_id* into quarantine.

        If the node is already quarantined, the record is overwritten
        with the new reason and severity.
        """
        with self._lock:
            record = QuarantineRecord(
                node_id=node_id,
                reason=reason,
                severity=severity,
            )
            self._records[node_id] = record
            logger.info(
                "Node QUARANTINED  node=%s  severity=%s  reason=%s",
                node_id, severity.value, reason,
            )
            return record

    def release_node(self, node_id: str) -> bool:
        """Remove *node_id* from quarantine.

        Returns True if the node was quarantined and is now released,
        False if it was not quarantined.
        """
        with self._lock:
            record = self._records.get(node_id)
            if record is None or not record.is_active:
                return False
            record.released_at = time.time()
            logger.info("Node RELEASED  node=%s", node_id)
            return True

    def is_quarantined(self, node_id: str) -> bool:
        with self._lock:
            record = self._records.get(node_id)
            return record is not None and record.is_active

    @property
    def quarantined_list(self) -> List[str]:
        """Return node IDs of all currently quarantined nodes."""
        with self._lock:
            return [
                nid for nid, rec in self._records.items() if rec.is_active
            ]


# ---------------------------------------------------------------------------
# GuardedPipeline
# ---------------------------------------------------------------------------

class _PipelineBlocked(RuntimeError):
    """Raised when a GuardedPipeline refuses to execute."""


class GuardedPipeline:
    """Processing wrapper that enforces killswitch and quarantine gates.

    Patent Continuation E §5 — every inference or routing call passes
    through the guarded pipeline.  If the killswitch is active or the
    source node is quarantined, the request is rejected with an auditable
    exception.
    """

    def __init__(
        self,
        handler: Callable[..., Any],
        killswitch: Killswitch,
        quarantine: QuarantineManager,
        source_node: str = "local",
    ) -> None:
        self._handler = handler
        self._killswitch = killswitch
        self._quarantine = quarantine
        self._source_node = source_node
        self._lock = threading.Lock()
        self._total_calls = 0
        self._blocked_calls = 0
        self._passed_calls = 0

    def process(self, query: Any, **kwargs: Any) -> Any:
        """Execute the wrapped handler after safety pre-checks.

        Raises ``_PipelineBlocked`` if the killswitch is active or the
        source node is quarantined.
        """
        with self._lock:
            self._total_calls += 1

        if self._killswitch.is_active:
            with self._lock:
                self._blocked_calls += 1
            raise _PipelineBlocked(
                f"Killswitch active — processing halted "
                f"(status={self._killswitch.status})"
            )

        if self._quarantine.is_quarantined(self._source_node):
            with self._lock:
                self._blocked_calls += 1
            raise _PipelineBlocked(
                f"Source node '{self._source_node}' is quarantined"
            )

        result = self._handler(query, **kwargs)
        with self._lock:
            self._passed_calls += 1
        return result

    @property
    def guard_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_calls": self._total_calls,
                "blocked_calls": self._blocked_calls,
                "passed_calls": self._passed_calls,
                "killswitch_active": self._killswitch.is_active,
                "source_quarantined": self._quarantine.is_quarantined(
                    self._source_node
                ),
            }


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_emergency_broadcast(
    level: EmergencyLevel,
    reason: str,
    source_node: str,
    signing_key: str = "",
    affected_nodes: Optional[List[str]] = None,
) -> EmergencyBroadcast:
    """Build and sign an ``EmergencyBroadcast``.

    Patent Continuation E §3.2 — the signature covers
    ``broadcast_id || level || reason || source_node`` using HMAC-SHA256.
    If *signing_key* is empty a zero-key is used (test/dev mode).
    """
    broadcast_id = uuid.uuid4().hex
    ts = time.time()
    key_bytes = signing_key.encode() if signing_key else b"\x00" * 32
    payload = f"{broadcast_id}|{level.value}|{reason}|{source_node}".encode()
    sig = hmac.new(key_bytes, payload, hashlib.sha256).hexdigest()
    return EmergencyBroadcast(
        broadcast_id=broadcast_id,
        level=level,
        reason=reason,
        source_node=source_node,
        affected_nodes=list(affected_nodes or []),
        timestamp=ts,
        signature=sig,
    )
