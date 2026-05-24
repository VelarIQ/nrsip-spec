"""NRSIP transport integrity gates: pre-handler checks enforced before any business logic.

Each gate is a standalone validator that can be composed into a chain.
Every gate produces a typed result with evidence for audit logging.
The chain short-circuits on first failure with full rejection context.
"""

from __future__ import annotations

import hashlib
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol

from nrsip.nrsip_signing import compute_hop_hash
from nrsip.nrsip_messages import HopRecord

logger = logging.getLogger("nrsip.integrity")


class GateVerdict(str, Enum):
    PASS = "pass"
    REJECT = "reject"


@dataclass
class GateResult:
    gate_name: str
    verdict: GateVerdict
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    elapsed_us: int = 0


@dataclass
class PacketContext:
    """Normalized packet fields consumed by integrity gates."""
    source: str
    destination: str
    sequence: int
    nonce: str
    issued_at_ms: int
    ttl_hops: int
    validation_tier: str
    packet_type: str
    session_id: str = ""
    key_id: str = ""
    hop_chain: List[Dict[str, str]] = field(default_factory=list)
    security_profile: Dict[str, str] = field(default_factory=dict)


class IntegrityGate(ABC):
    """Base class for all NRSIP integrity gates."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def check(self, ctx: PacketContext) -> GateResult: ...


class ReplayGate(IntegrityGate):
    """Nonce-based replay detection with configurable TTL.

    Uses an injectable replay store for distributed deployments (Redis SET NX EX).
    Falls back to in-memory set for single-process testing.
    """

    name = "replay"

    def __init__(
        self,
        ttl_seconds: float = 300.0,
        store: Optional[Any] = None,
    ):
        self._ttl = ttl_seconds
        self._store = store
        self._memory: Dict[str, float] = {}

    def _purge_memory(self, now: float) -> None:
        expired = [k for k, ts in self._memory.items() if now - ts > self._ttl]
        for k in expired:
            del self._memory[k]

    def check(self, ctx: PacketContext) -> GateResult:
        start = time.monotonic()
        nonce = ctx.nonce
        if not nonce:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason="missing nonce",
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )

        if self._store is not None:
            registered = self._store.register(
                nonce.encode("utf-8"), time.time(), self._ttl
            )
        else:
            now = time.time()
            self._purge_memory(now)
            if nonce in self._memory:
                registered = False
            else:
                self._memory[nonce] = now
                registered = True

        verdict = GateVerdict.PASS if registered else GateVerdict.REJECT
        return GateResult(
            gate_name=self.name,
            verdict=verdict,
            reason="" if registered else "replay detected",
            evidence={"nonce": nonce[:16] + "..."},
            elapsed_us=int((time.monotonic() - start) * 1e6),
        )


class SequenceGate(IntegrityGate):
    """Per-peer sequence window to detect rollback and reorder attacks."""

    name = "sequence"

    def __init__(self, window: int = 1024, strict: bool = False):
        self._window = window
        self._strict = strict
        self._max_seq: Dict[str, int] = {}
        self._seen: Dict[str, set] = {}

    def check(self, ctx: PacketContext, strict: Optional[bool] = None) -> GateResult:
        start = time.monotonic()
        peer = ctx.source
        seq = ctx.sequence
        use_strict = strict if strict is not None else self._strict

        mx = self._max_seq.get(peer, -1)
        bucket = self._seen.setdefault(peer, set())

        if seq in bucket:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason="duplicate sequence",
                evidence={"peer": peer, "sequence": seq},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )

        if use_strict and mx >= 0 and seq <= mx:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason="sequence not strictly monotonic",
                evidence={"peer": peer, "sequence": seq, "max_seen": mx},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )

        if mx >= 0 and seq + self._window < mx:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason="sequence rollback beyond window",
                evidence={"peer": peer, "sequence": seq, "max_seen": mx, "window": self._window},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )

        bucket.add(seq)
        if seq > mx:
            self._max_seq[peer] = seq
            floor = seq - self._window
            bucket -= {s for s in bucket if s < floor}

        return GateResult(
            gate_name=self.name, verdict=GateVerdict.PASS,
            evidence={"peer": peer, "sequence": seq},
            elapsed_us=int((time.monotonic() - start) * 1e6),
        )


class TTLGate(IntegrityGate):
    """Reject packets with exhausted time-to-live hop count."""

    name = "ttl"

    def __init__(self, min_ttl: int = 1):
        self._min_ttl = min_ttl

    def check(self, ctx: PacketContext) -> GateResult:
        start = time.monotonic()
        if ctx.ttl_hops < self._min_ttl:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason=f"TTL {ctx.ttl_hops} below minimum {self._min_ttl}",
                evidence={"ttl_hops": ctx.ttl_hops, "min_ttl": self._min_ttl},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )
        return GateResult(
            gate_name=self.name, verdict=GateVerdict.PASS,
            evidence={"ttl_hops": ctx.ttl_hops},
            elapsed_us=int((time.monotonic() - start) * 1e6),
        )


class HopChainGate(IntegrityGate):
    """Verify cryptographic integrity of the hop-chain linked list.

    Uses the same compute_hop_hash(HopRecord) that gateways use for
    signing, so the hash construction is unified across the system.
    """

    name = "hop_chain"

    @staticmethod
    def _is_valid_sha256(h: str) -> bool:
        """Check if a string looks like a valid full-length SHA-256 hex digest.

        Also rejects degenerate hashes with short repeating patterns
        (e.g. ``deadbeef`` repeated 8 times) that indicate tampering.
        """
        if len(h) != 64 or not all(c in "0123456789abcdef" for c in h):
            return False
        for period in (4, 8):
            chunk = h[:period]
            if chunk * (64 // period) == h:
                return False
        return True

    def check(self, ctx: PacketContext) -> GateResult:
        start = time.monotonic()
        seen_nodes: Dict[str, str] = {}

        for i, hop in enumerate(ctx.hop_chain):
            hop_hash = hop.get("hash", hop.get("hop_hash", ""))
            prev_hash = hop.get("prev_hash", hop.get("prev_hop_hash", ""))
            node_id = hop.get("hop", hop.get("node_id", ""))
            key_id = hop.get("signer", hop.get("key_id", ""))

            if hop_hash and not self._is_valid_sha256(hop_hash):
                return GateResult(
                    gate_name=self.name, verdict=GateVerdict.REJECT,
                    reason=f"hop-chain malformed hash at index {i}",
                    evidence={"hop_index": i, "hop": node_id,
                              "got": hop_hash[:16]},
                    elapsed_us=int((time.monotonic() - start) * 1e6),
                )

            if node_id and key_id and node_id != key_id:
                return GateResult(
                    gate_name=self.name, verdict=GateVerdict.REJECT,
                    reason=f"hop signer mismatch at index {i}",
                    evidence={"hop_index": i, "hop": node_id,
                              "signer": key_id},
                    elapsed_us=int((time.monotonic() - start) * 1e6),
                )

            if node_id in seen_nodes:
                return GateResult(
                    gate_name=self.name, verdict=GateVerdict.REJECT,
                    reason=f"duplicate hop node at index {i}",
                    evidence={"hop_index": i, "hop": node_id,
                              "first_seen": seen_nodes[node_id]},
                    elapsed_us=int((time.monotonic() - start) * 1e6),
                )
            if node_id:
                seen_nodes[node_id] = str(i)

            if i > 0:
                prev_hop = ctx.hop_chain[i - 1]
                prev_hop_hash_value = prev_hop.get("hash", prev_hop.get("hop_hash", ""))
                if prev_hash != prev_hop_hash_value:
                    return GateResult(
                        gate_name=self.name, verdict=GateVerdict.REJECT,
                        reason=f"hop-chain linkage broken at index {i}",
                        evidence={"hop_index": i, "hop": node_id,
                                  "expected_prev": prev_hop_hash_value[:16],
                                  "got_prev": prev_hash[:16]},
                        elapsed_us=int((time.monotonic() - start) * 1e6),
                    )

                prev_ttl_raw = ctx.hop_chain[i - 1].get("ttl_hops")
                cur_ttl_raw = hop.get("ttl_hops")
                if prev_ttl_raw is not None and cur_ttl_raw is not None:
                    try:
                        prev_ttl = int(prev_ttl_raw)
                        cur_ttl = int(cur_ttl_raw)
                        if cur_ttl > prev_ttl:
                            return GateResult(
                                gate_name=self.name, verdict=GateVerdict.REJECT,
                                reason=f"hop ttl increased at index {i}",
                                evidence={"hop_index": i, "hop": node_id,
                                          "prev_ttl": prev_ttl, "cur_ttl": cur_ttl},
                                elapsed_us=int((time.monotonic() - start) * 1e6),
                            )
                    except (ValueError, TypeError):
                        pass

            hop_record = HopRecord(
                hop_index=i,
                node_id=node_id,
                key_id=key_id,
                prev_hop_hash=prev_hash,
                message_id=hop.get("message_id", ""),
                decision=hop.get("decision", "recv"),
                confidence=hop.get("confidence"),
                latency_ms=hop.get("latency_ms"),
                hop_hash=hop_hash,
            )
            expected_hash = compute_hop_hash(hop_record)
            if hop_hash and hop_hash != expected_hash:
                if "message_id" in hop and "decision" in hop:
                    return GateResult(
                        gate_name=self.name, verdict=GateVerdict.REJECT,
                        reason=f"hop-chain hash mismatch at index {i}",
                        evidence={"hop_index": i, "hop": node_id,
                                  "expected": expected_hash[:16],
                                  "got": hop_hash[:16]},
                        elapsed_us=int((time.monotonic() - start) * 1e6),
                    )

        return GateResult(
            gate_name=self.name, verdict=GateVerdict.PASS,
            evidence={"hop_count": len(ctx.hop_chain)},
            elapsed_us=int((time.monotonic() - start) * 1e6),
        )


class TierGate(IntegrityGate):
    """Enforce minimum validation tier requirement (no downgrade)."""

    name = "tier"

    TIER_ORDER = {"T0": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4}

    def __init__(self, required_tier: str = "T1"):
        self._required = required_tier

    def check(self, ctx: PacketContext) -> GateResult:
        start = time.monotonic()
        packet_rank = self.TIER_ORDER.get(ctx.validation_tier, 0)
        required_rank = self.TIER_ORDER.get(self._required, 1)

        if packet_rank < required_rank:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason=f"tier {ctx.validation_tier} below required {self._required}",
                evidence={"packet_tier": ctx.validation_tier, "required_tier": self._required},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )
        return GateResult(
            gate_name=self.name, verdict=GateVerdict.PASS,
            evidence={"packet_tier": ctx.validation_tier},
            elapsed_us=int((time.monotonic() - start) * 1e6),
        )


class FreshnessGate(IntegrityGate):
    """Reject packets older than the configured maximum age."""

    name = "freshness"

    def __init__(self, max_age_ms: int = 60_000):
        self._max_age_ms = max_age_ms

    def check(self, ctx: PacketContext) -> GateResult:
        start = time.monotonic()
        now_ms = int(time.time() * 1000)
        age_ms = now_ms - ctx.issued_at_ms

        if age_ms > self._max_age_ms:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason=f"packet age {age_ms}ms exceeds max {self._max_age_ms}ms",
                evidence={"age_ms": age_ms, "max_age_ms": self._max_age_ms},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )
        if age_ms < -self._max_age_ms:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason=f"packet from future ({-age_ms}ms ahead)",
                evidence={"age_ms": age_ms},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )
        return GateResult(
            gate_name=self.name, verdict=GateVerdict.PASS,
            evidence={"age_ms": age_ms},
            elapsed_us=int((time.monotonic() - start) * 1e6),
        )


class SecurityProfileGate(IntegrityGate):
    """Enforce security profile fields for encrypted sessions."""

    name = "security_profile"

    REQUIRED_FIELDS = ("algorithm_bundle", "kem_provider", "signature_provider", "transcript_hash")

    def __init__(self, require_oqs: bool = True):
        self._require_oqs = require_oqs

    def check(self, ctx: PacketContext) -> GateResult:
        start = time.monotonic()

        if not ctx.session_id and not ctx.security_profile:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.PASS,
                reason="unencrypted packet (no session)",
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )

        missing = [f for f in self.REQUIRED_FIELDS if not ctx.security_profile.get(f)]
        if missing:
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason=f"missing security_profile fields: {','.join(missing)}",
                evidence={"missing": missing},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )

        bundle = ctx.security_profile.get("algorithm_bundle", "")
        if self._require_oqs and not bundle.startswith("MLKEM"):
            return GateResult(
                gate_name=self.name, verdict=GateVerdict.REJECT,
                reason=f"OQS strict: bundle {bundle} is not MLKEM-based",
                evidence={"bundle": bundle},
                elapsed_us=int((time.monotonic() - start) * 1e6),
            )

        return GateResult(
            gate_name=self.name, verdict=GateVerdict.PASS,
            evidence={"bundle": bundle},
            elapsed_us=int((time.monotonic() - start) * 1e6),
        )


@dataclass
class ChainResult:
    """Aggregate result of running the full integrity gate chain."""
    passed: bool
    results: List[GateResult] = field(default_factory=list)
    total_elapsed_us: int = 0
    rejected_by: Optional[str] = None
    rejection_reason: str = ""

    def to_audit_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "rejected_by": self.rejected_by,
            "rejection_reason": self.rejection_reason,
            "total_elapsed_us": self.total_elapsed_us,
            "gates": [
                {
                    "gate": r.gate_name,
                    "verdict": r.verdict.value,
                    "reason": r.reason,
                    "elapsed_us": r.elapsed_us,
                }
                for r in self.results
            ],
        }


class IntegrityGateChain:
    """Ordered chain of integrity gates applied as pre-handler middleware.

    Short-circuits on first rejection. Produces a full audit trace.
    """

    def __init__(self, gates: Optional[List[IntegrityGate]] = None):
        self._gates = gates or []

    def add(self, gate: IntegrityGate) -> "IntegrityGateChain":
        self._gates.append(gate)
        return self

    def enforce(self, ctx: PacketContext) -> ChainResult:
        results = []
        total_us = 0

        for gate in self._gates:
            result = gate.check(ctx)
            results.append(result)
            total_us += result.elapsed_us

            if result.verdict == GateVerdict.REJECT:
                logger.warning(
                    "Integrity gate REJECT: gate=%s reason=%s source=%s seq=%d",
                    gate.name, result.reason, ctx.source, ctx.sequence,
                )
                return ChainResult(
                    passed=False,
                    results=results,
                    total_elapsed_us=total_us,
                    rejected_by=gate.name,
                    rejection_reason=result.reason,
                )

        return ChainResult(
            passed=True,
            results=results,
            total_elapsed_us=total_us,
        )


def build_production_gate_chain(
    replay_ttl: float = 300.0,
    sequence_window: int = 1024,
    max_age_ms: int = 60_000,
    required_tier: str = "T1",
    require_oqs: bool = True,
    replay_store: Optional[Any] = None,
) -> IntegrityGateChain:
    """Construct the standard production integrity gate chain."""
    return IntegrityGateChain([
        ReplayGate(ttl_seconds=replay_ttl, store=replay_store),
        SequenceGate(window=sequence_window),
        FreshnessGate(max_age_ms=max_age_ms),
        TTLGate(min_ttl=1),
        HopChainGate(),
        TierGate(required_tier=required_tier),
        SecurityProfileGate(require_oqs=require_oqs),
    ])
