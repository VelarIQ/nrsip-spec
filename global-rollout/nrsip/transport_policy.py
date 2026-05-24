"""NRSIP transport policy: centralized configuration for all integrity controls.

Defines the security posture for a deployment region. Consumed by gateway
services and integrity gate chains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Optional


@dataclass(frozen=True)
class TransportPolicy:
    """Immutable transport policy for an NRSIP region."""

    oqs_strict: bool = True
    allowed_bundles: FrozenSet[str] = frozenset({
        "MLKEM1024_X25519_DILITHIUM3",
        "MLKEM768_X25519_DILITHIUM2",
    })
    min_bundle: str = "MLKEM768_X25519_DILITHIUM2"
    require_pq: bool = True

    replay_ttl_seconds: float = 300.0
    sequence_window: int = 1024
    max_packet_age_ms: int = 60_000
    max_clock_skew_ms: int = 20_000
    max_ttl_hops: int = 8
    min_ttl_hops: int = 1
    required_tier: str = "T1"

    session_ttl_seconds: int = 900
    key_rotation_interval_seconds: int = 86_400

    rate_limit_rps: int = 1000

    circuit_breaker_threshold: int = 5
    circuit_breaker_reset_seconds: float = 30.0

    canary_percentage: int = 5


OQS_STRICT_POLICY = TransportPolicy(
    oqs_strict=True,
    require_pq=True,
    min_bundle="MLKEM768_X25519_DILITHIUM2",
)

PERMISSIVE_POLICY = TransportPolicy(
    oqs_strict=False,
    require_pq=False,
    allowed_bundles=frozenset({
        "MLKEM1024_X25519_DILITHIUM3",
        "MLKEM768_X25519_DILITHIUM2",
        "X25519_ED25519",
    }),
)


class TransportPolicyEnforcer:
    """Validates actions against the active transport policy.

    Used by gateway services to make consistent policy decisions without
    duplicating rule logic.
    """

    def __init__(self, policy: Optional[TransportPolicy] = None):
        self.policy = policy or OQS_STRICT_POLICY

    def validate_bundle(self, bundle: str) -> Dict[str, Any]:
        ok = bundle in self.policy.allowed_bundles
        reason = ""
        if not ok:
            reason = f"bundle {bundle} not in allowed set"
        if self.policy.require_pq and not bundle.startswith("MLKEM"):
            ok = False
            reason = f"PQ required but {bundle} is not MLKEM-based"
        return {"allowed": ok, "reason": reason, "bundle": bundle}

    def select_best_bundle(self, offered: list[str]) -> str:
        preferred = [
            "MLKEM1024_X25519_DILITHIUM3",
            "MLKEM768_X25519_DILITHIUM2",
        ]
        for pref in preferred:
            if pref in offered and pref in self.policy.allowed_bundles:
                return pref
        for b in offered:
            if b in self.policy.allowed_bundles:
                return b
        raise ValueError("no acceptable bundle offered")

    def validate_clock_skew(self, client_time_ms: int, now_ms: int) -> Dict[str, Any]:
        skew = abs(now_ms - client_time_ms)
        ok = skew <= self.policy.max_clock_skew_ms
        return {
            "allowed": ok,
            "skew_ms": skew,
            "max_ms": self.policy.max_clock_skew_ms,
        }

    def validate_ttl(self, ttl_hops: int) -> Dict[str, Any]:
        ok = self.policy.min_ttl_hops <= ttl_hops <= self.policy.max_ttl_hops
        return {"allowed": ok, "ttl_hops": ttl_hops}

    def to_config_dict(self) -> Dict[str, Any]:
        """Serialize policy for ConfigMap generation or health check responses."""
        return {
            "oqs_strict": self.policy.oqs_strict,
            "allowed_bundles": sorted(self.policy.allowed_bundles),
            "min_bundle": self.policy.min_bundle,
            "require_pq": self.policy.require_pq,
            "replay_ttl_seconds": self.policy.replay_ttl_seconds,
            "sequence_window": self.policy.sequence_window,
            "max_packet_age_ms": self.policy.max_packet_age_ms,
            "max_clock_skew_ms": self.policy.max_clock_skew_ms,
            "max_ttl_hops": self.policy.max_ttl_hops,
            "required_tier": self.policy.required_tier,
            "session_ttl_seconds": self.policy.session_ttl_seconds,
            "key_rotation_interval_seconds": self.policy.key_rotation_interval_seconds,
            "rate_limit_rps": self.policy.rate_limit_rps,
            "canary_percentage": self.policy.canary_percentage,
        }
