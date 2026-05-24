"""NRSI Core Type System — trust levels, confidence, provenance, and wrapped data."""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Generic, List, Optional, Sequence, TypeVar

from nrsip.nrs_errors import ConfidenceError, TrustError

T = TypeVar("T")


# ---------------------------------------------------------------------------
# TrustLevel
# ---------------------------------------------------------------------------

class TrustLevel(IntEnum):
    RAW = 0
    VALIDATED = 1
    TRUSTED = 2
    CERTIFIED = 3


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

class Confidence:
    """Static-only helpers for 0-to-1 confidence scores."""

    ABSOLUTE: float = 1.0
    VERY_HIGH: float = 0.99
    HIGH: float = 0.95
    MEDIUM: float = 0.80
    LOW: float = 0.50
    NONE: float = 0.0

    _LABELS = [
        (1.0, "ABSOLUTE"),
        (0.99, "VERY_HIGH"),
        (0.95, "HIGH"),
        (0.80, "MEDIUM"),
        (0.50, "LOW"),
        (0.0, "NONE"),
    ]

    def __init__(self) -> None:
        raise TypeError("Confidence is a static-only class and cannot be instantiated")

    @staticmethod
    def validate(value: float) -> float:
        if not isinstance(value, (int, float)) or math.isnan(value):
            raise ValueError(f"Confidence must be a finite number, got {value!r}")
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"Confidence must be in [0.0, 1.0], got {value}")
        return float(value)

    @staticmethod
    def combine(*values: float) -> float:
        if not values:
            return Confidence.NONE
        result = 1.0
        for v in values:
            Confidence.validate(v)
            result *= v
        return result

    @staticmethod
    def label(value: float) -> str:
        value = Confidence.validate(value)
        for threshold, name in Confidence._LABELS:
            if value >= threshold:
                return name
        return "NONE"


# ---------------------------------------------------------------------------
# ProvenanceEntry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProvenanceEntry:
    timestamp: str
    action: str
    gate_name: str
    from_trust: TrustLevel
    to_trust: TrustLevel
    confidence: float
    reason: Optional[str] = None
    actor: Optional[str] = None


# ---------------------------------------------------------------------------
# NRSIData
# ---------------------------------------------------------------------------

class NRSIData(Generic[T]):
    """Immutable trust-wrapped value with provenance chain."""

    __slots__ = ("_value", "_trust_level", "_confidence", "_provenance", "_metadata", "_id")

    def __init__(
        self,
        value: T,
        trust_level: TrustLevel,
        confidence: float,
        provenance: Optional[List[ProvenanceEntry]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        Confidence.validate(confidence)
        self._value = value
        self._trust_level = trust_level
        self._confidence = confidence
        self._provenance: List[ProvenanceEntry] = list(provenance) if provenance else []
        self._metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self._id = str(uuid.uuid4())

    # -- read-only properties ------------------------------------------------

    @property
    def value(self) -> T:
        return self._value

    @property
    def trust_level(self) -> TrustLevel:
        return self._trust_level

    @property
    def confidence(self) -> float:
        return self._confidence

    @property
    def confidence_label(self) -> str:
        return Confidence.label(self._confidence)

    @property
    def provenance(self) -> List[ProvenanceEntry]:
        return list(self._provenance)

    @property
    def id(self) -> str:
        return self._id

    @property
    def is_raw(self) -> bool:
        return self._trust_level == TrustLevel.RAW

    @property
    def is_validated(self) -> bool:
        return self._trust_level >= TrustLevel.VALIDATED

    @property
    def is_trusted(self) -> bool:
        return self._trust_level >= TrustLevel.TRUSTED

    @property
    def is_certified(self) -> bool:
        return self._trust_level >= TrustLevel.CERTIFIED

    # -- trust transitions ---------------------------------------------------

    def elevate(
        self,
        to_level: TrustLevel,
        confidence: float,
        gate_name: str,
        reason: Optional[str] = None,
    ) -> NRSIData[T]:
        if to_level <= self._trust_level:
            raise TrustError(
                expected_trust=to_level.name,
                actual_trust=self._trust_level.name,
                operation="elevate",
                suggestion="Target trust level must be strictly higher than current level",
            )
        Confidence.validate(confidence)
        entry = ProvenanceEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            action="elevate",
            gate_name=gate_name,
            from_trust=self._trust_level,
            to_trust=to_level,
            confidence=confidence,
            reason=reason,
        )
        return NRSIData(
            value=self._value,
            trust_level=to_level,
            confidence=Confidence.combine(self._confidence, confidence),
            provenance=self._provenance + [entry],
            metadata=self._metadata,
        )

    def downgrade(
        self,
        to_level: TrustLevel,
        reason: str,
        actor: Optional[str] = None,
    ) -> NRSIData[T]:
        if to_level >= self._trust_level:
            raise TrustError(
                expected_trust=to_level.name,
                actual_trust=self._trust_level.name,
                operation="downgrade",
                suggestion="Target trust level must be strictly lower than current level",
            )
        entry = ProvenanceEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            action="downgrade",
            gate_name="manual",
            from_trust=self._trust_level,
            to_trust=to_level,
            confidence=self._confidence,
            reason=reason,
            actor=actor,
        )
        return NRSIData(
            value=self._value,
            trust_level=to_level,
            confidence=self._confidence,
            provenance=self._provenance + [entry],
            metadata=self._metadata,
        )

    # -- guards --------------------------------------------------------------

    def require_trust(self, minimum: TrustLevel, operation: str = "access") -> T:
        if self._trust_level < minimum:
            raise TrustError(
                expected_trust=minimum.name,
                actual_trust=self._trust_level.name,
                operation=operation,
            )
        return self._value

    def require_confidence(self, minimum: float, context: str = "") -> T:
        Confidence.validate(minimum)
        if self._confidence < minimum:
            raise ConfidenceError(
                actual=self._confidence,
                required=minimum,
                context=context or None,
            )
        return self._value

    # -- display -------------------------------------------------------------

    def trust_chain(self) -> str:
        if not self._provenance:
            return f"[{self._trust_level.name} confidence={self._confidence:.3f}]"
        parts = [f"[{self._provenance[0].from_trust.name}]"]
        for entry in self._provenance:
            parts.append(
                f"--({entry.gate_name} {entry.confidence:.3f})-->"
                f" [{entry.to_trust.name}]"
            )
        return " ".join(parts)

    def __repr__(self) -> str:
        return (
            f"NRSIData(trust={self._trust_level.name}, "
            f"confidence={self._confidence:.3f}, id={self._id!r})"
        )


# ---------------------------------------------------------------------------
# Constructor helpers
# ---------------------------------------------------------------------------

def raw(value: T, metadata: Optional[dict[str, Any]] = None) -> NRSIData[T]:
    return NRSIData(
        value=value,
        trust_level=TrustLevel.RAW,
        confidence=Confidence.NONE,
        metadata=metadata,
    )


def validated(
    value: T,
    confidence: float,
    gate_name: str,
    metadata: Optional[dict[str, Any]] = None,
) -> NRSIData[T]:
    entry = ProvenanceEntry(
        timestamp=datetime.now(timezone.utc).isoformat(),
        action="validate",
        gate_name=gate_name,
        from_trust=TrustLevel.RAW,
        to_trust=TrustLevel.VALIDATED,
        confidence=confidence,
    )
    return NRSIData(
        value=value,
        trust_level=TrustLevel.VALIDATED,
        confidence=confidence,
        provenance=[entry],
        metadata=metadata,
    )


def trusted(
    value: T,
    confidence: float,
    gate_name: str,
    metadata: Optional[dict[str, Any]] = None,
) -> NRSIData[T]:
    entry = ProvenanceEntry(
        timestamp=datetime.now(timezone.utc).isoformat(),
        action="trust",
        gate_name=gate_name,
        from_trust=TrustLevel.RAW,
        to_trust=TrustLevel.TRUSTED,
        confidence=confidence,
    )
    return NRSIData(
        value=value,
        trust_level=TrustLevel.TRUSTED,
        confidence=confidence,
        provenance=[entry],
        metadata=metadata,
    )


def certified(
    value: T,
    confidence: float,
    gate_name: str,
    policy_name: str,
    metadata: Optional[dict[str, Any]] = None,
) -> NRSIData[T]:
    entry = ProvenanceEntry(
        timestamp=datetime.now(timezone.utc).isoformat(),
        action="certify",
        gate_name=gate_name,
        from_trust=TrustLevel.RAW,
        to_trust=TrustLevel.CERTIFIED,
        confidence=confidence,
        reason=f"policy:{policy_name}",
    )
    return NRSIData(
        value=value,
        trust_level=TrustLevel.CERTIFIED,
        confidence=confidence,
        provenance=[entry],
        metadata=metadata,
    )
