"""NRSI Error Hierarchy — standardized exception classes."""
from __future__ import annotations

from typing import Optional


class NRSIError(Exception):
    def __init__(self, message: str, suggestion: Optional[str] = None):
        self.suggestion = suggestion
        super().__init__(
            f"{message}" + (f" | Suggestion: {suggestion}" if suggestion else "")
        )


class ValidationError(NRSIError):
    def __init__(
        self,
        gate_name: str,
        reason: str,
        confidence: Optional[float] = None,
        required_confidence: Optional[float] = None,
        suggestion: Optional[str] = None,
    ):
        self.gate_name = gate_name
        self.reason = reason
        self.confidence = confidence
        self.required_confidence = required_confidence
        super().__init__(f"ValidationError[{gate_name}]: {reason}", suggestion)


class TrustError(NRSIError):
    def __init__(
        self,
        expected_trust: str,
        actual_trust: str,
        operation: Optional[str] = None,
        suggestion: Optional[str] = None,
    ):
        self.expected_trust = expected_trust
        self.actual_trust = actual_trust
        self.operation = operation
        super().__init__(
            f"TrustError: expected {expected_trust}, got {actual_trust}"
            + (f" for {operation}" if operation else ""),
            suggestion,
        )


class ConfidenceError(NRSIError):
    def __init__(
        self,
        actual: float,
        required: float,
        context: Optional[str] = None,
        suggestion: Optional[str] = None,
    ):
        self.actual = actual
        self.required = required
        super().__init__(
            f"ConfidenceError: {actual:.3f} < required {required:.3f}"
            + (f" ({context})" if context else ""),
            suggestion,
        )


class LayerViolationError(NRSIError):
    def __init__(
        self,
        source_layer: int,
        target_layer: int,
        source_name: Optional[str] = None,
        target_name: Optional[str] = None,
        suggestion: Optional[str] = None,
    ):
        self.source_layer = source_layer
        self.target_layer = target_layer
        src = source_name or str(source_layer)
        tgt = target_name or str(target_layer)
        super().__init__(f"LayerViolation: {src} -> {tgt}", suggestion)


class KnowledgeMutationError(NRSIError):
    def __init__(
        self,
        pattern_name: str,
        fact_name: str,
        suggestion: Optional[str] = None,
    ):
        self.pattern_name = pattern_name
        self.fact_name = fact_name
        super().__init__(
            f"KnowledgeMutationError: cannot mutate {pattern_name}/{fact_name}",
            suggestion,
        )


class KnowledgeNotFoundError(NRSIError):
    def __init__(
        self,
        pattern_name: str,
        fact_name: str,
        suggestion: Optional[str] = None,
    ):
        self.pattern_name = pattern_name
        self.fact_name = fact_name
        super().__init__(
            f"KnowledgeNotFound: {pattern_name}/{fact_name}", suggestion
        )


class GovernanceViolationError(NRSIError):
    def __init__(
        self,
        policy_name: str,
        standard: str,
        violation: str,
        suggestion: Optional[str] = None,
    ):
        self.policy_name = policy_name
        self.standard = standard
        self.violation = violation
        super().__init__(
            f"GovernanceViolation[{policy_name}]: {standard} — {violation}",
            suggestion,
        )


class AuditRequiredError(NRSIError):
    def __init__(self, operation: str, suggestion: Optional[str] = None):
        self.operation = operation
        super().__init__(f"AuditRequired: {operation}", suggestion)


class ChannelError(NRSIError):
    def __init__(
        self,
        channel_name: str,
        reason: str,
        suggestion: Optional[str] = None,
    ):
        self.channel_name = channel_name
        self.reason = reason
        super().__init__(f"ChannelError[{channel_name}]: {reason}", suggestion)
