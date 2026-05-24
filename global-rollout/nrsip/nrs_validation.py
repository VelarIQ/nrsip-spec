"""Validation gates for NRSI data."""
from __future__ import annotations

import abc
import functools
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from nrsip.nrs_types import Confidence, NRSIData, TrustLevel, ProvenanceEntry, raw
from nrsip.nrs_errors import ValidationError, ConfidenceError, TrustError


@dataclass
class ValidationResult:
    passed: bool
    confidence: float
    validator_name: str
    details: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class GateResult:
    gate_name: str
    passed: bool
    confidence: float
    results: List[ValidationResult]
    elapsed_ms: float
    input_data: Any = None

    @property
    def failed_validators(self) -> List[str]:
        return [r.validator_name for r in self.results if not r.passed]

    @property
    def summary(self) -> str:
        total = len(self.results)
        passed_count = sum(1 for r in self.results if r.passed)
        status = "PASSED" if self.passed else "FAILED"
        msg = (
            f"Gate[{self.gate_name}] {status}: "
            f"{passed_count}/{total} validators passed, "
            f"confidence={self.confidence:.4f}, "
            f"elapsed={self.elapsed_ms:.2f}ms"
        )
        failed = self.failed_validators
        if failed:
            msg += f", failed=[{', '.join(failed)}]"
        return msg


class Validator(abc.ABC):
    @abc.abstractmethod
    def validate(self, data: Any, context: Optional[Dict[str, Any]] = None) -> ValidationResult:
        ...


class FunctionValidator(Validator):
    """Wraps a callable that returns ``(bool, float, str)`` as a Validator."""

    def __init__(self, fn: Callable[..., Tuple[bool, float, str]], name: Optional[str] = None):
        self._fn = fn
        self._name = name or getattr(fn, "__name__", "function_validator")

    def validate(self, data: Any, context: Optional[Dict[str, Any]] = None) -> ValidationResult:
        try:
            passed, confidence, details = self._fn(data, context)
        except TypeError:
            passed, confidence, details = self._fn(data)
        return ValidationResult(
            passed=passed,
            confidence=Confidence.validate(confidence),
            validator_name=self._name,
            details=details,
        )


class ValidationGate:
    """Runs data through a bank of validators and elevates trust on success.

    Can be used directly via ``process()`` or as a decorator via ``__call__``.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        confidence_threshold: float = 0.95,
        validators: Optional[List[Validator]] = None,
        target_trust: TrustLevel = TrustLevel.TRUSTED,
        require_all: bool = True,
        audit: bool = True,
    ):
        self._name = name or f"gate_{id(self):x}"
        self._confidence_threshold = confidence_threshold
        self._validators: List[Validator] = list(validators) if validators else []
        self._target_trust = target_trust
        self._require_all = require_all
        self._audit = audit
        self._total_processed = 0
        self._passed = 0
        self._failed = 0
        self._confidence_sum = 0.0
        self._last_gate_result: Optional[GateResult] = None

    # -- decorator interface --------------------------------------------------

    def __call__(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> NRSIData:
            result = fn(*args, **kwargs)
            return self.process(result)
        return wrapper

    # -- core processing ------------------------------------------------------

    def process(self, data: Any, context: Optional[Dict[str, Any]] = None) -> NRSIData:
        start = time.monotonic()
        self._total_processed += 1

        results: List[ValidationResult] = []
        for validator in self._validators:
            results.append(validator.validate(data, context))

        if self._require_all:
            all_passed = all(r.passed for r in results) if results else True
        else:
            all_passed = any(r.passed for r in results) if results else True

        avg_confidence = (
            sum(r.confidence for r in results) / len(results)
            if results
            else 1.0
        )

        elapsed_ms = (time.monotonic() - start) * 1000

        gate_result = GateResult(
            gate_name=self._name,
            passed=all_passed,
            confidence=avg_confidence,
            results=results,
            elapsed_ms=elapsed_ms,
            input_data=data if self._audit else None,
        )
        self._last_gate_result = gate_result

        if not all_passed:
            self._failed += 1
            raise ValidationError(
                gate_name=self._name,
                reason=f"Validation failed: {gate_result.failed_validators}",
                confidence=avg_confidence,
                required_confidence=self._confidence_threshold,
                suggestion="Ensure data passes all required validators.",
            )

        if avg_confidence < self._confidence_threshold:
            self._failed += 1
            raise ConfidenceError(
                actual=avg_confidence,
                required=self._confidence_threshold,
                context=f"gate={self._name}",
                suggestion=(
                    f"Confidence {avg_confidence:.4f} is below "
                    f"threshold {self._confidence_threshold:.4f}"
                ),
            )

        self._passed += 1
        self._confidence_sum += avg_confidence

        if isinstance(data, NRSIData):
            if data.trust_level < self._target_trust:
                return data.elevate(
                    to_level=self._target_trust,
                    confidence=avg_confidence,
                    gate_name=self._name,
                    reason=gate_result.summary,
                )
            return data

        nrsi_data = raw(data)
        if self._target_trust > TrustLevel.RAW:
            return nrsi_data.elevate(
                to_level=self._target_trust,
                confidence=avg_confidence,
                gate_name=self._name,
                reason=gate_result.summary,
            )
        return nrsi_data

    # -- stats ----------------------------------------------------------------

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_processed": self._total_processed,
            "passed": self._passed,
            "failed": self._failed,
            "pass_rate": self._passed / max(self._total_processed, 1),
            "avg_confidence": self._confidence_sum / max(self._passed, 1),
        }


def gate(
    name: Optional[str] = None,
    confidence_threshold: float = 0.95,
    validators: Optional[List[Validator]] = None,
    target_trust: TrustLevel = TrustLevel.TRUSTED,
    require_all: bool = True,
    audit: bool = True,
) -> ValidationGate:
    """Convenience constructor for :class:`ValidationGate`."""
    return ValidationGate(
        name=name,
        confidence_threshold=confidence_threshold,
        validators=validators,
        target_trust=target_trust,
        require_all=require_all,
        audit=audit,
    )
