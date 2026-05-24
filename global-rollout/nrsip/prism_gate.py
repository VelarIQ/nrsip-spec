"""PRISM Gate — Probabilistic Risk-Informed Safety Monitor for VLT writes.

Every write to VLT must pass through PRISM, which evaluates:
  1. Confidence threshold per layer (L1=0.3, L2=0.5, L3=0.8, L4=0.95)
  2. Source trust verification
  3. Domain consistency check
  4. Content hash deduplication
  5. Rate limiting per source

Patent-covered: PRISM gate, VLT write validation.
"""
from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

L1_EPHEMERAL = 0.3
L2_SESSION = 0.5
L3_PERSISTENT = 0.8
L4_ARCHIVAL = 0.95

LAYER_THRESHOLDS: dict[str, float] = {
    "L1": L1_EPHEMERAL,
    "L2": L2_SESSION,
    "L3": L3_PERSISTENT,
    "L4": L4_ARCHIVAL,
}


@dataclass(frozen=True)
class PRISMVerdict:
    passed: bool
    layer: str
    confidence: float
    source: str
    reason: str
    timestamp_ns: int
    checks_passed: int
    checks_total: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PRISMConfig:
    layer_thresholds: dict[str, float] = field(
        default_factory=lambda: dict(LAYER_THRESHOLDS),
    )
    rate_limit_per_minute: int = 60
    dedup_window_seconds: int = 300
    trusted_sources: set[str] = field(default_factory=set)
    valid_domains: set[str] = field(default_factory=set)


class PRISMGate:
    """Thread-safe PRISM gate that evaluates every VLT write candidate."""

    def __init__(self, config: PRISMConfig | None = None) -> None:
        self._config = config or PRISMConfig()
        self._lock = threading.Lock()
        self._content_hashes: dict[str, float] = {}
        self._rate_counter: dict[str, list[float]] = {}
        self._total_evaluated = 0
        self._total_passed = 0
        self._total_blocked = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        value: Any,
        layer: str,
        confidence: float,
        domain: str,
        source: str,
    ) -> PRISMVerdict:
        with self._lock:
            self._total_evaluated += 1
            now_ns = time.time_ns()
            now = time.time()
            checks_total = 5
            checks_passed = 0

            ok, reason = self._check_confidence_threshold(layer, confidence)
            if not ok:
                self._total_blocked += 1
                return self._verdict(
                    False, layer, confidence, source, reason,
                    now_ns, checks_passed, checks_total,
                )
            checks_passed += 1

            ok, reason = self._check_source_trust(source)
            if not ok:
                self._total_blocked += 1
                return self._verdict(
                    False, layer, confidence, source, reason,
                    now_ns, checks_passed, checks_total,
                )
            checks_passed += 1

            ok, reason = self._check_domain_consistency(domain)
            if not ok:
                self._total_blocked += 1
                return self._verdict(
                    False, layer, confidence, source, reason,
                    now_ns, checks_passed, checks_total,
                )
            checks_passed += 1

            content_hash = hashlib.sha256(repr(value).encode()).hexdigest()
            ok, reason = self._check_dedup(content_hash, now)
            if not ok:
                self._total_blocked += 1
                return self._verdict(
                    False, layer, confidence, source, reason,
                    now_ns, checks_passed, checks_total,
                )
            checks_passed += 1

            ok, reason = self._check_rate_limit(source, now)
            if not ok:
                self._total_blocked += 1
                return self._verdict(
                    False, layer, confidence, source, reason,
                    now_ns, checks_passed, checks_total,
                )
            checks_passed += 1

            # All checks passed — commit side-effects.
            self._content_hashes[content_hash] = now
            if source not in self._rate_counter:
                self._rate_counter[source] = []
            self._rate_counter[source].append(now)

            self._total_passed += 1
            return self._verdict(
                True, layer, confidence, source, "all checks passed",
                now_ns, checks_passed, checks_total,
            )

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._total_evaluated
            return {
                "total_evaluated": total,
                "passed": self._total_passed,
                "blocked": self._total_blocked,
                "pass_rate": self._total_passed / total if total else 0.0,
            }

    # ------------------------------------------------------------------
    # Internal checks (no side-effects — recording happens in evaluate)
    # ------------------------------------------------------------------

    def _check_confidence_threshold(
        self, layer: str, confidence: float,
    ) -> tuple[bool, str]:
        threshold = self._config.layer_thresholds.get(layer)
        if threshold is None:
            return False, f"unknown layer: {layer}"
        if confidence < threshold:
            return (
                False,
                f"confidence {confidence:.4f} below {layer} threshold {threshold}",
            )
        return True, ""

    def _check_source_trust(self, source: str) -> tuple[bool, str]:
        if not self._config.trusted_sources:
            return True, ""
        if source not in self._config.trusted_sources:
            return False, f"untrusted source: {source}"
        return True, ""

    def _check_domain_consistency(self, domain: str) -> tuple[bool, str]:
        if not domain or not domain.strip():
            return False, "empty domain"
        if not self._config.valid_domains:
            return True, ""
        if domain not in self._config.valid_domains:
            return False, f"invalid domain: {domain}"
        return True, ""

    def _check_dedup(
        self, content_hash: str, now: float,
    ) -> tuple[bool, str]:
        cutoff = now - self._config.dedup_window_seconds
        expired = [h for h, ts in self._content_hashes.items() if ts < cutoff]
        for h in expired:
            del self._content_hashes[h]

        if content_hash in self._content_hashes:
            return False, "duplicate content within dedup window"
        return True, ""

    def _check_rate_limit(
        self, source: str, now: float,
    ) -> tuple[bool, str]:
        cutoff = now - 60.0
        if source not in self._rate_counter:
            self._rate_counter[source] = []

        self._rate_counter[source] = [
            ts for ts in self._rate_counter[source] if ts > cutoff
        ]
        if len(self._rate_counter[source]) >= self._config.rate_limit_per_minute:
            return False, f"rate limit exceeded for source: {source}"
        return True, ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _verdict(
        passed: bool,
        layer: str,
        confidence: float,
        source: str,
        reason: str,
        timestamp_ns: int,
        checks_passed: int,
        checks_total: int,
    ) -> PRISMVerdict:
        return PRISMVerdict(
            passed=passed,
            layer=layer,
            confidence=confidence,
            source=source,
            reason=reason,
            timestamp_ns=timestamp_ns,
            checks_passed=checks_passed,
            checks_total=checks_total,
        )
