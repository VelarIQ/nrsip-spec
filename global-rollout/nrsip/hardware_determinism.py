"""NRSIP hardware determinism controller: enforce reproducible inference.

Patent Claims 4, 12 — Hardware-Constrained Deterministic Inference.

This module validates that GPU power delivery, clock frequency, and DVFS
state remain within patent-specified tolerances so that neuron activation
and inference results are bit-reproducible across runs.

Key invariants enforced:
  - GPU power must stay within ``profile.gpu_power_tolerance_w`` of budget.
  - GPU frequency must stay within ``profile.gpu_frequency_tolerance_mhz``.
  - DVFS (Dynamic Voltage and Frequency Scaling) must be disabled.
  - Activation budget and total neuron count are immutable per profile.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger("nrsip.hardware_determinism")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ViolationSeverity(str, Enum):
    WARNING = "warning"
    CRITICAL = "critical"


# ---------------------------------------------------------------------------
# Data records
# ---------------------------------------------------------------------------

@dataclass
class HardwareProfile:
    """Static hardware configuration for deterministic inference.

    Patent Claim 4 — the profile defines the envelope within which a
    GPU must operate to guarantee bit-reproducible activations.
    """
    gpu_power_budget_w: float = 200.0
    gpu_power_tolerance_w: float = 10.0
    gpu_frequency_mhz: int = 1600
    gpu_frequency_tolerance_mhz: int = 50
    dvfs_enabled: bool = False
    activation_budget: int = 100
    total_neurons: int = 100_000


@dataclass(frozen=True)
class HardwareReading:
    """Instantaneous hardware telemetry sample.

    Patent Claim 12 — each reading is timestamped and validated against
    the active ``HardwareProfile``.
    """
    power_w: float
    frequency_mhz: int
    temperature_c: float
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class DeterminismViolation:
    """Record of a single determinism violation.

    Immutable so it can safely live in audit logs and cross thread
    boundaries without defensive copies.
    """
    violation_type: str
    expected: str
    actual: str
    severity: ViolationSeverity
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "violation_type": self.violation_type,
            "expected": self.expected,
            "actual": self.actual,
            "severity": self.severity.value,
            "timestamp": self.timestamp,
        }


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class HardwareDeterminismController:
    """Validates and enforces hardware-level determinism invariants.

    Patent Claims 4, 12 — the controller continuously checks incoming
    ``HardwareReading`` samples against the locked ``HardwareProfile``
    and records any violations.  If a violation is CRITICAL the
    ``enforce`` method returns ``False`` signalling the caller to halt
    inference.
    """

    def __init__(self, profile: HardwareProfile) -> None:
        self._profile = profile
        self._lock = threading.Lock()
        self._violations: List[DeterminismViolation] = []
        self._readings: List[HardwareReading] = []
        self._deterministic = True

    # -- public API ---------------------------------------------------------

    def validate_reading(
        self, reading: HardwareReading
    ) -> List[DeterminismViolation]:
        """Check *reading* against the profile and return any violations.

        Patent Claim 4 — power envelope, frequency envelope, and DVFS
        state are validated independently.  Each failing check produces
        a ``DeterminismViolation`` with severity based on the magnitude
        of the deviation.
        """
        found: List[DeterminismViolation] = []

        power_delta = abs(reading.power_w - self._profile.gpu_power_budget_w)
        if power_delta > self._profile.gpu_power_tolerance_w:
            severity = (
                ViolationSeverity.CRITICAL
                if power_delta > self._profile.gpu_power_tolerance_w * 2
                else ViolationSeverity.WARNING
            )
            found.append(DeterminismViolation(
                violation_type="power_envelope",
                expected=(
                    f"{self._profile.gpu_power_budget_w}"
                    f"±{self._profile.gpu_power_tolerance_w} W"
                ),
                actual=f"{reading.power_w} W",
                severity=severity,
                timestamp=reading.timestamp,
            ))

        freq_delta = abs(reading.frequency_mhz - self._profile.gpu_frequency_mhz)
        if freq_delta > self._profile.gpu_frequency_tolerance_mhz:
            severity = (
                ViolationSeverity.CRITICAL
                if freq_delta > self._profile.gpu_frequency_tolerance_mhz * 2
                else ViolationSeverity.WARNING
            )
            found.append(DeterminismViolation(
                violation_type="frequency_envelope",
                expected=(
                    f"{self._profile.gpu_frequency_mhz}"
                    f"±{self._profile.gpu_frequency_tolerance_mhz} MHz"
                ),
                actual=f"{reading.frequency_mhz} MHz",
                severity=severity,
                timestamp=reading.timestamp,
            ))

        if self._profile.dvfs_enabled:
            found.append(DeterminismViolation(
                violation_type="dvfs_active",
                expected="DVFS disabled",
                actual="DVFS enabled in profile",
                severity=ViolationSeverity.CRITICAL,
                timestamp=reading.timestamp,
            ))

        return found

    def enforce(self, reading: HardwareReading) -> bool:
        """Validate *reading* and update internal state.

        Returns ``True`` if inference may proceed (no critical
        violations) or ``False`` if the caller must halt.

        Patent Claim 12 — enforcement is the runtime gate that prevents
        non-reproducible computation from executing.
        """
        violations = self.validate_reading(reading)
        with self._lock:
            self._violations.extend(violations)
            has_critical = any(
                v.severity == ViolationSeverity.CRITICAL for v in violations
            )
            if has_critical:
                self._deterministic = False
                logger.error(
                    "Determinism VIOLATED — critical hardware deviation "
                    "detected (reading=%s)",
                    reading,
                )
            return not has_critical

    @property
    def is_deterministic(self) -> bool:
        """``True`` when no active critical violations exist.

        Patent Claim 4 — callers must check this property before
        trusting inference outputs as reproducible.
        """
        with self._lock:
            return self._deterministic

    def record_reading(self, reading: HardwareReading) -> None:
        """Store *reading* in the telemetry history for later analysis."""
        with self._lock:
            self._readings.append(reading)

    @property
    def violations(self) -> List[DeterminismViolation]:
        with self._lock:
            return list(self._violations)

    @property
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            critical_count = sum(
                1 for v in self._violations
                if v.severity == ViolationSeverity.CRITICAL
            )
            warning_count = len(self._violations) - critical_count
            return {
                "profile": {
                    "gpu_power_budget_w": self._profile.gpu_power_budget_w,
                    "gpu_power_tolerance_w": self._profile.gpu_power_tolerance_w,
                    "gpu_frequency_mhz": self._profile.gpu_frequency_mhz,
                    "gpu_frequency_tolerance_mhz": self._profile.gpu_frequency_tolerance_mhz,
                    "dvfs_enabled": self._profile.dvfs_enabled,
                    "activation_budget": self._profile.activation_budget,
                    "total_neurons": self._profile.total_neurons,
                },
                "is_deterministic": self._deterministic,
                "total_readings": len(self._readings),
                "total_violations": len(self._violations),
                "critical_violations": critical_count,
                "warning_violations": warning_count,
            }
