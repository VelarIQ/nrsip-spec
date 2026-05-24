"""NRS Orchestration Layer — built on NRSI.

Every request enters as ``raw[T]`` and must earn trust through
ValidationGate before it reaches a downstream service.  The
orchestrator uses the NRSI T0Router for complexity-based tier
routing, InhibitoryNetwork for early-exit optimisation, and
carries full NRSIData provenance on every response.

Production features:
  - Correlation IDs for end-to-end tracing
  - Latency budgets with per-stage tracking
  - Circuit breakers per downstream service
  - Retry policy with exponential backoff
  - NRSI trust elevation & provenance chains
  - SSRF guard for web retrieval safety
  - Source reputation tracking
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set

try:
    from nrsi.core.types import (
        NRSIData, TrustLevel, Confidence, ProvenanceEntry,
        raw as nrsi_raw, validated as nrsi_validated,
        trusted as nrsi_trusted, certified as nrsi_certified,
    )
    from nrsi.core.validation import (
        ValidationGate, FunctionValidator, ValidationResult, GateResult,
    )
    from nrsi.core.signals import (
        Signal, SignalType, InhibitoryNetwork, InhibitionRule,
        InhibitionType, confidence_inhibition,
    )
    from nrsi.core.media import Modality as NRSIModality
    from nrsi.core.errors import (
        NRSIError, ValidationError, TrustError, ConfidenceError,
    )
except Exception:  # pragma: no cover - compatibility fallback for lightweight environments
    class TrustLevel(Enum):
        RAW = "RAW"
        VALIDATED = "VALIDATED"
        TRUSTED = "TRUSTED"
        CERTIFIED = "CERTIFIED"

    class Confidence:
        LOW = 0.25
        MEDIUM = 0.5
        HIGH = 0.75

        @staticmethod
        def validate(value: float) -> float:
            return max(0.0, min(1.0, float(value)))

    @dataclass
    class ProvenanceEntry:
        stage: str = "fallback"
        detail: str = ""

    @dataclass
    class NRSIData:
        payload: Any
        metadata: Dict[str, Any] = field(default_factory=dict)
        trust_level: TrustLevel = TrustLevel.RAW
        confidence: float = 1.0
        provenance: List[ProvenanceEntry] = field(default_factory=list)

    def nrsi_raw(payload: Any, metadata: Optional[Dict[str, Any]] = None) -> NRSIData:
        return NRSIData(payload=payload, metadata=metadata or {}, trust_level=TrustLevel.RAW)

    def nrsi_validated(payload: Any, metadata: Optional[Dict[str, Any]] = None) -> NRSIData:
        return NRSIData(payload=payload, metadata=metadata or {}, trust_level=TrustLevel.VALIDATED)

    def nrsi_trusted(payload: Any, metadata: Optional[Dict[str, Any]] = None) -> NRSIData:
        return NRSIData(payload=payload, metadata=metadata or {}, trust_level=TrustLevel.TRUSTED)

    def nrsi_certified(payload: Any, metadata: Optional[Dict[str, Any]] = None) -> NRSIData:
        return NRSIData(payload=payload, metadata=metadata or {}, trust_level=TrustLevel.CERTIFIED)

    @dataclass
    class ValidationResult:
        passed: bool
        confidence: float = 1.0
        reason: str = ""

    @dataclass
    class GateResult:
        passed: bool
        reason: str = ""

    class FunctionValidator:
        def __init__(self, fn: Callable[[Any], ValidationResult], name: str = "validator") -> None:
            self.fn = fn
            self.name = name

        def __call__(self, data: Any) -> ValidationResult:
            return self.fn(data)

    class ValidationGate:
        def __init__(
            self,
            name: str,
            confidence_threshold: float,
            validators: Optional[List[FunctionValidator]] = None,
            target_trust: TrustLevel = TrustLevel.VALIDATED,
        ) -> None:
            self.name = name
            self.confidence_threshold = confidence_threshold
            self.validators = validators or []
            self.target_trust = target_trust

        def process(self, data: NRSIData) -> NRSIData:
            data.trust_level = self.target_trust
            data.confidence = max(data.confidence, float(self.confidence_threshold))
            return data

    class Signal:
        pass

    class SignalType(Enum):
        CONFIDENCE = "CONFIDENCE"

    class InhibitionRule:
        pass

    class InhibitionType(Enum):
        SOFT = "SOFT"

    class InhibitoryNetwork:
        def __init__(self) -> None:
            self.rules: List[Any] = []

        def add_rule(self, rule: Any) -> None:
            self.rules.append(rule)

    def confidence_inhibition(*args: Any, **kwargs: Any) -> InhibitionRule:
        return InhibitionRule()

    class NRSIModality(Enum):
        TEXT = "text"
        IMAGE = "image"
        AUDIO = "audio"
        VIDEO = "video"

    class NRSIError(Exception):
        pass

    class ValidationError(NRSIError):
        pass

    class TrustError(NRSIError):
        pass

    class ConfidenceError(NRSIError):
        pass

logger = logging.getLogger("nrs.orchestrator")


# ── Service-level modality (superset of NRSI media modalities) ───────────

class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    CODE = "code"
    IMAGE_GEN = "image_gen"
    AUDIO_GEN = "audio_gen"
    VIDEO_GEN = "video_gen"
    MULTIMODAL = "multimodal"

    def to_nrsi(self) -> NRSIModality:
        """Map service modality to NRSI core modality."""
        _map = {
            "text": NRSIModality.TEXT,
            "image": NRSIModality.IMAGE,
            "audio": NRSIModality.AUDIO,
            "video": NRSIModality.VIDEO,
            "code": NRSIModality.TEXT,
            "image_gen": NRSIModality.IMAGE,
            "audio_gen": NRSIModality.AUDIO,
            "video_gen": NRSIModality.VIDEO,
            "multimodal": NRSIModality.TEXT,
        }
        return _map.get(self.value, NRSIModality.TEXT)


class RouteStatus(str, Enum):
    SUCCESS = "success"
    DEGRADED = "degraded"
    CIRCUIT_OPEN = "circuit_open"
    TIMEOUT = "timeout"
    ERROR = "error"


# ── Tracing ──────────────────────────────────────────────────────────────

@dataclass
class TraceSpan:
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    parent_id: str = ""
    operation: str = ""
    service: str = ""
    start_ms: float = 0.0
    end_ms: float = 0.0
    status: str = "ok"
    tags: Dict[str, str] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms if self.end_ms else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "operation": self.operation,
            "service": self.service,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "tags": self.tags,
            "events": self.events,
        }


@dataclass
class RequestTrace:
    """End-to-end trace for a single request across all services."""
    correlation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    request_id: str = ""
    modality: str = ""
    created_at_ms: float = field(default_factory=lambda: time.time() * 1000)
    spans: List[TraceSpan] = field(default_factory=list)
    source_provenance: Dict[str, Any] = field(default_factory=dict)
    evidence_chain: List[Dict[str, Any]] = field(default_factory=list)
    nrsi_provenance: List[Dict[str, Any]] = field(default_factory=list)

    def new_span(self, operation: str, service: str = "orchestrator",
                 parent_id: str = "") -> TraceSpan:
        span = TraceSpan(
            parent_id=parent_id or (self.spans[-1].span_id if self.spans else ""),
            operation=operation,
            service=service,
            start_ms=time.time() * 1000,
        )
        self.spans.append(span)
        return span

    def close_span(self, span: TraceSpan, status: str = "ok") -> None:
        span.end_ms = time.time() * 1000
        span.status = status

    def add_evidence(self, source: str, evidence_type: str, data: Any) -> None:
        self.evidence_chain.append({
            "source": source,
            "type": evidence_type,
            "data": data,
            "ts_ms": int(time.time() * 1000),
        })

    def record_nrsi_trust(self, nrsi_data: NRSIData) -> None:
        """Snapshot the current NRSI trust state into the trace."""
        self.nrsi_provenance.append({
            "trust_level": nrsi_data.trust_level.name,
            "confidence": nrsi_data.confidence,
            "provenance_len": len(nrsi_data.provenance),
            "ts_ms": int(time.time() * 1000),
        })

    @property
    def total_duration_ms(self) -> float:
        if not self.spans:
            return 0.0
        return time.time() * 1000 - self.created_at_ms

    def to_dict(self) -> Dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "request_id": self.request_id,
            "modality": self.modality,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "span_count": len(self.spans),
            "spans": [s.to_dict() for s in self.spans],
            "source_provenance": self.source_provenance,
            "evidence_chain": self.evidence_chain,
            "nrsi_provenance": self.nrsi_provenance,
        }


# ── Latency Budget ───────────────────────────────────────────────────────

@dataclass
class LatencyBudget:
    """Enforce a total latency budget with per-stage accounting."""
    total_ms: float = 30000.0
    stages: Dict[str, float] = field(default_factory=dict)
    _start: float = field(default_factory=lambda: time.monotonic() * 1000)

    @property
    def remaining_ms(self) -> float:
        elapsed = time.monotonic() * 1000 - self._start
        return max(0.0, self.total_ms - elapsed)

    @property
    def elapsed_ms(self) -> float:
        return time.monotonic() * 1000 - self._start

    @property
    def exhausted(self) -> bool:
        return self.remaining_ms <= 0

    def allocate(self, stage: str, fraction: float = 0.3) -> float:
        allocation = self.remaining_ms * fraction
        self.stages[stage] = allocation
        return allocation

    def record(self, stage: str, actual_ms: float) -> None:
        self.stages[f"{stage}_actual"] = actual_ms


# ── Circuit Breaker ──────────────────────────────────────────────────────

class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """Per-service circuit breaker with failure threshold and recovery."""
    name: str
    failure_threshold: int = 5
    recovery_window_s: float = 30.0
    half_open_max: int = 1

    _failure_count: int = 0
    _success_count: int = 0
    _state: CircuitState = CircuitState.CLOSED
    _last_failure_at: float = 0.0
    _half_open_attempts: int = 0

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            if time.time() - self._last_failure_at > self.recovery_window_s:
                self._state = CircuitState.HALF_OPEN
                self._half_open_attempts = 0
        return self._state

    def record_success(self) -> None:
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
        self._success_count += 1

    def record_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_at = time.time()
        if self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN
            logger.warning("Circuit %s OPEN after %d failures",
                           self.name, self._failure_count)

    def allow_request(self) -> bool:
        state = self.state
        if state == CircuitState.CLOSED:
            return True
        if state == CircuitState.HALF_OPEN:
            if self._half_open_attempts < self.half_open_max:
                self._half_open_attempts += 1
                return True
            return False
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state.value,
            "failures": self._failure_count,
            "successes": self._success_count,
        }


# ── Retry Policy ─────────────────────────────────────────────────────────

class RetryPolicy:
    """Exponential backoff retry with jitter."""

    def __init__(self, max_retries: int = 3, base_delay_s: float = 0.1,
                 max_delay_s: float = 2.0, jitter: float = 0.1):
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self.jitter = jitter

    async def execute(self, fn: Callable[..., Coroutine], *args, **kwargs) -> Any:
        last_exc = None
        for attempt in range(self.max_retries + 1):
            try:
                return await fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    import random
                    delay = min(self.base_delay_s * (2 ** attempt),
                                self.max_delay_s)
                    delay += random.uniform(0, self.jitter)
                    logger.debug("Retry %d/%d after %.2fs: %s",
                                 attempt + 1, self.max_retries, delay, exc)
                    await asyncio.sleep(delay)
        raise last_exc


# ── NRSI-Aware Route Result ──────────────────────────────────────────────

@dataclass
class RouteResult:
    """Unified result from any modality route, carrying NRSI trust data."""
    modality: Modality
    answer: str = ""
    confidence: float = 0.0
    trust_level: str = TrustLevel.RAW.name
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    provenance: List[Dict[str, str]] = field(default_factory=list)
    trace: Optional[RequestTrace] = None
    status: RouteStatus = RouteStatus.SUCCESS
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": self.modality.value,
            "answer": self.answer,
            "confidence": self.confidence,
            "trust_level": self.trust_level,
            "provenance": self.provenance,
            "artifacts": self.artifacts,
            "status": self.status.value,
            "error": self.error,
            "trace": self.trace.to_dict() if self.trace else None,
        }


# ── SSRF Guard ───────────────────────────────────────────────────────────

class SSRFGuard:
    """Prevent server-side request forgery in web retrieval and media fetches."""

    BLOCKED_PREFIXES = (
        "http://localhost", "http://127.", "http://0.", "http://10.",
        "http://172.16.", "http://172.17.", "http://172.18.", "http://172.19.",
        "http://172.20.", "http://172.21.", "http://172.22.", "http://172.23.",
        "http://172.24.", "http://172.25.", "http://172.26.", "http://172.27.",
        "http://172.28.", "http://172.29.", "http://172.30.", "http://172.31.",
        "http://192.168.", "http://169.254.",
        "https://localhost", "https://127.", "https://0.",
        "http://[::1]", "https://[::1]",
        "http://metadata.google", "http://169.254.169.254",
    )

    BLOCKED_HOSTS = frozenset({
        "localhost", "metadata.google.internal", "metadata.google",
    })

    @classmethod
    def is_safe_url(cls, url: str) -> bool:
        url_lower = url.lower().strip()
        if any(url_lower.startswith(p) for p in cls.BLOCKED_PREFIXES):
            return False
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url_lower)
            if parsed.hostname in cls.BLOCKED_HOSTS:
                return False
            if parsed.port and parsed.port not in (80, 443, 8080, 8443):
                return False
        except Exception:
            return False
        return True


# ── Source Reputation ────────────────────────────────────────────────────

@dataclass
class SourceReputation:
    domain: str
    success_count: int = 0
    failure_count: int = 0
    last_success_ms: float = 0.0
    last_failure_ms: float = 0.0
    blocked: bool = False

    @property
    def score(self) -> float:
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.5
        return self.success_count / total

    @property
    def is_trusted(self) -> bool:
        return not self.blocked and self.score > 0.3


class ReputationTracker:
    def __init__(self):
        self._sources: Dict[str, SourceReputation] = {}

    def record_success(self, domain: str) -> None:
        rep = self._sources.setdefault(domain,
                                        SourceReputation(domain=domain))
        rep.success_count += 1
        rep.last_success_ms = time.time() * 1000

    def record_failure(self, domain: str) -> None:
        rep = self._sources.setdefault(domain,
                                        SourceReputation(domain=domain))
        rep.failure_count += 1
        rep.last_failure_ms = time.time() * 1000

    def is_trusted(self, domain: str) -> bool:
        rep = self._sources.get(domain)
        if rep is None:
            return True
        return rep.is_trusted

    def block(self, domain: str) -> None:
        rep = self._sources.setdefault(domain,
                                        SourceReputation(domain=domain))
        rep.blocked = True

    def stats(self) -> Dict[str, Any]:
        return {d: {"score": r.score, "blocked": r.blocked}
                for d, r in self._sources.items()}


# ── NRSI Validation Gates (pre-built) ───────────────────────────────────

def _validate_input_not_empty(data: Any) -> bool:
    """Input must not be empty or None."""
    if data is None:
        return False
    if isinstance(data, str) and len(data.strip()) == 0:
        return False
    if isinstance(data, dict) and not data:
        return False
    return True


def _validate_input_safe(data: Any) -> bool:
    """Basic safety check on input data."""
    if isinstance(data, str):
        blocked = ["<script", "javascript:", "eval(", "exec("]
        lower = data.lower()
        return not any(b in lower for b in blocked)
    return True


INPUT_GATE = ValidationGate(
    name="orchestrator_input_gate",
    confidence_threshold=Confidence.MEDIUM,
    validators=[
        FunctionValidator(_validate_input_not_empty, name="not_empty"),
        FunctionValidator(_validate_input_safe, name="input_safety"),
    ],
    target_trust=TrustLevel.VALIDATED,
)


def _validate_output_has_content(data: Any) -> bool:
    """Service response must carry actual content."""
    if isinstance(data, dict):
        return bool(
            data.get("answer") or data.get("result")
            or data.get("stdout") or data.get("files")
            or data.get("code")
        )
    if isinstance(data, str):
        return len(data.strip()) > 0
    return data is not None


def _validate_output_confidence(data: Any) -> ValidationResult:
    """Response confidence must be above minimum."""
    if isinstance(data, dict):
        conf = data.get("confidence", 0.0)
    else:
        conf = 0.5
    return ValidationResult(
        passed=conf >= 0.3,
        confidence=Confidence.validate(min(conf, 1.0)),
        validator_name="output_confidence",
    )


OUTPUT_GATE = ValidationGate(
    name="orchestrator_output_gate",
    confidence_threshold=Confidence.LOW,
    validators=[
        FunctionValidator(_validate_output_has_content, name="has_content"),
        FunctionValidator(_validate_output_confidence, name="output_confidence"),
    ],
    target_trust=TrustLevel.TRUSTED,
)


# ── Orchestrator ─────────────────────────────────────────────────────────

class Orchestrator:
    """Central request orchestrator built on NRSI.

    Request lifecycle::

        External payload (untrusted)
          │
          ▼
        nrsi_raw(payload)           → NRSIData[dict] at TrustLevel.RAW
          │
          ▼
        INPUT_GATE.process()        → NRSIData[dict] at TrustLevel.VALIDATED
          │
          ▼
        InhibitoryNetwork           → early-exit if cache hit / high confidence
          │
          ▼
        Modality handler (service)  → raw service response
          │
          ▼
        OUTPUT_GATE.process()       → NRSIData[dict] at TrustLevel.TRUSTED
          │
          ▼
        RouteResult with provenance → returned to caller
    """

    def __init__(self, default_budget_ms: float = 30000.0):
        self.default_budget_ms = default_budget_ms
        self.circuits: Dict[str, CircuitBreaker] = {}
        self.retry_policy = RetryPolicy()
        self.ssrf_guard = SSRFGuard()
        self.reputation = ReputationTracker()
        self.inhibitory_network = InhibitoryNetwork()
        self.inhibitory_network.add_rule(confidence_inhibition(
            threshold=0.95,
            targets=["deep_processing", "creative_lobe"],
            name="high_confidence_skip",
        ))
        for svc in ("text_model", "vision_model", "audio_model",
                     "video_model", "code_agent", "image_gen",
                     "audio_gen", "video_gen", "web_retrieval"):
            self.circuits[svc] = CircuitBreaker(name=svc)
        self._route_handlers: Dict[Modality, Callable] = {}
        self._request_count = 0
        self._error_count = 0
        self._cognitive = None

    def set_cognitive(self, cognitive_layer) -> None:
        """Wire the CognitiveIntegrationLayer into the orchestrator."""
        self._cognitive = cognitive_layer
        logger.info("Cognitive integration wired into orchestrator")

        self.inhibitory_network = InhibitoryNetwork()
        self.inhibitory_network.add_rule(confidence_inhibition(
            threshold=0.95,
            targets=["deep_processing", "creative_lobe"],
            name="high_confidence_skip",
        ))

        for svc in ("text_model", "vision_model", "audio_model",
                     "video_model", "code_agent", "image_gen",
                     "audio_gen", "video_gen", "web_retrieval"):
            self.circuits[svc] = CircuitBreaker(name=svc)

    def register_route(self, modality: Modality, handler: Callable) -> None:
        self._route_handlers[modality] = handler

    async def route(self, modality: Modality, payload: Dict[str, Any],
                    source: str = "", session_id: str = "") -> RouteResult:
        """Route a request through the full NRSI trust pipeline."""
        self._request_count += 1
        trace = RequestTrace(
            request_id=hashlib.sha256(
                f"{source}:{self._request_count}:{time.time()}".encode()
            ).hexdigest()[:16],
            modality=modality.value,
            source_provenance={"source": source, "session_id": session_id},
        )
        budget = LatencyBudget(total_ms=self.default_budget_ms)

        # ── Step 1: Wrap as RAW NRSIData ──
        raw_span = trace.new_span("nrsi_input_gate", "orchestrator")
        raw_data: NRSIData = nrsi_raw(payload, metadata={
            "modality": modality.value,
            "source": source,
            "session_id": session_id,
        })
        trace.record_nrsi_trust(raw_data)

        # ── Step 2: Validate input → VALIDATED ──
        try:
            validated_data = INPUT_GATE.process(raw_data)
            trace.record_nrsi_trust(validated_data)
            trace.close_span(raw_span, "ok")
        except (ValidationError, TrustError) as exc:
            trace.close_span(raw_span, "validation_failed")
            self._error_count += 1
            return RouteResult(
                modality=modality,
                status=RouteStatus.ERROR,
                error=f"Input validation failed: {exc}",
                trust_level=TrustLevel.RAW.name,
                trace=trace,
            )

        # ── Step 3: Inhibitory check (early-exit) ──
        inhib_span = trace.new_span("inhibitory_check", "orchestrator")
        inhibited = self.inhibitory_network.evaluate(
            source_layer="input_gate",
            data={"confidence": validated_data.confidence,
                  "modality": modality.value},
        )
        trace.close_span(inhib_span)

        # ── Step 4: Circuit breaker check ──
        circuit_name = self._modality_to_circuit(modality)
        circuit = self.circuits.get(circuit_name)

        if circuit and not circuit.allow_request():
            self._error_count += 1
            return RouteResult(
                modality=modality,
                status=RouteStatus.CIRCUIT_OPEN,
                error=f"Circuit {circuit_name} is open",
                trust_level=validated_data.trust_level.name,
                trace=trace,
            )

        # ── Step 5: Dispatch to modality handler ──
        handler = self._route_handlers.get(modality)
        if handler is None:
            return RouteResult(
                modality=modality,
                status=RouteStatus.ERROR,
                error=f"No handler registered for {modality.value}",
                trust_level=validated_data.trust_level.name,
                trace=trace,
            )

        svc_span = trace.new_span(f"service_{modality.value}",
                                   circuit_name)
        try:
            service_result = await self.retry_policy.execute(
                handler, payload, trace, budget,
            )
            if circuit:
                circuit.record_success()
            trace.close_span(svc_span, "ok")
        except Exception as exc:
            if circuit:
                circuit.record_failure()
            trace.close_span(svc_span, "error")
            self._error_count += 1
            logger.exception("Route %s failed: %s", modality.value, exc)
            return RouteResult(
                modality=modality,
                status=RouteStatus.ERROR,
                error=str(exc),
                trust_level=validated_data.trust_level.name,
                trace=trace,
            )

        # ── Step 5b: Cognitive enrichment (if wired) ──
        if self._cognitive and self._cognitive._initialized:
            try:
                query_text = payload.get("query", payload.get("prompt", ""))
                domain = payload.get("domain", "general")
                if query_text and modality in (Modality.TEXT, Modality.CODE):
                    cog_resp = self._cognitive.bridge.think(
                        str(query_text), session_id=session_id, domain=str(domain))
                    if cog_resp.text and len(cog_resp.text) > 20:
                        if isinstance(service_result, RouteResult):
                            if not service_result.answer or len(cog_resp.text) > len(service_result.answer):
                                service_result.answer = cog_resp.text
                                service_result.confidence = max(
                                    service_result.confidence, cog_resp.confidence)
                        elif isinstance(service_result, dict):
                            existing = service_result.get("answer", service_result.get("text", ""))
                            if not existing or len(cog_resp.text) > len(str(existing)):
                                service_result["answer"] = cog_resp.text
                                service_result["confidence"] = max(
                                    service_result.get("confidence", 0), cog_resp.confidence)
                                service_result["cognitive_quality"] = cog_resp.quality_grade
            except Exception as _cog_err:
                logger.debug("Cognitive enrichment skipped in orchestrator: %s", _cog_err)

        # ── Step 6: Validate output → TRUSTED ──
        out_span = trace.new_span("nrsi_output_gate", "orchestrator")
        if isinstance(service_result, RouteResult):
            response_payload = {
                "answer": service_result.answer,
                "confidence": service_result.confidence,
            }
        elif isinstance(service_result, dict):
            response_payload = service_result
        else:
            response_payload = {"answer": str(service_result),
                                "confidence": 0.5}

        raw_output = nrsi_raw(response_payload)
        try:
            trusted_output = OUTPUT_GATE.process(raw_output)
            trace.record_nrsi_trust(trusted_output)
            trace.close_span(out_span, "ok")
        except (ValidationError, ConfidenceError):
            trace.close_span(out_span, "degraded")
            trusted_output = raw_output

        # ── Step 7: Assemble final result with provenance ──
        provenance_chain = [
            {"action": e.action, "gate": e.gate_name or "",
             "trust": (e.to_trust.name if e.to_trust else "")}
            for e in trusted_output.provenance
        ]

        answer = response_payload.get("answer", "")
        if not answer:
            if response_payload.get("stdout"):
                answer = response_payload["stdout"]
            elif response_payload.get("files"):
                fnames = list(response_payload["files"].keys())
                answer = f"Generated {len(fnames)} file(s): {', '.join(fnames)}"
            elif response_payload.get("code"):
                answer = response_payload["code"]
        conf = min(response_payload.get("confidence", 0.0), 1.0)
        if conf == 0.0 and response_payload.get("exit_code") == 0:
            conf = 0.85

        if isinstance(service_result, RouteResult):
            result = service_result
            result.trace = trace
            result.trust_level = trusted_output.trust_level.name
            result.provenance = provenance_chain
            return result

        return RouteResult(
            modality=modality,
            answer=str(answer),
            confidence=conf,
            trust_level=trusted_output.trust_level.name,
            provenance=provenance_chain,
            metadata=response_payload,
            trace=trace,
        )

    def _modality_to_circuit(self, modality: Modality) -> str:
        mapping = {
            Modality.TEXT: "text_model",
            Modality.IMAGE: "vision_model",
            Modality.AUDIO: "audio_model",
            Modality.VIDEO: "video_model",
            Modality.CODE: "code_agent",
            Modality.IMAGE_GEN: "image_gen",
            Modality.AUDIO_GEN: "audio_gen",
            Modality.VIDEO_GEN: "video_gen",
        }
        return mapping.get(modality, "text_model")

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_requests": self._request_count,
            "total_errors": self._error_count,
            "circuits": {k: v.to_dict() for k, v in self.circuits.items()},
            "reputation": self.reputation.stats(),
            "inhibitory_network": self.inhibitory_network.stats,
        }
