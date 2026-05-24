"""Self-improvement loop and interaction telemetry."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class InteractionRecord:
    """Single interaction snapshot fed into the improvement loop."""

    query: str
    domain: str = "general"
    mode: str = "HYBRID"
    confidence: float = 0.0
    latency_ms: float = 0.0
    had_facts: bool = False
    had_web_facts: bool = False
    had_computation: bool = False
    had_logic_proof: bool = False
    plan_used: bool = False
    response_length: int = 0
    timestamp_ms: int = field(default_factory=_now_ms)


@dataclass
class Weakness:
    domain: str
    metric: str
    severity: float
    description: str
    recommendation: str


@dataclass
class PerformanceTracker:
    interactions: List[InteractionRecord] = field(default_factory=list)

    def record(self, interaction: InteractionRecord) -> None:
        self.interactions.append(interaction)

    @property
    def total(self) -> int:
        return len(self.interactions)

    @property
    def avg_confidence(self) -> float:
        if not self.interactions:
            return 0.0
        return statistics.mean((i.confidence for i in self.interactions))

    @property
    def avg_latency(self) -> float:
        if not self.interactions:
            return 0.0
        return statistics.mean((i.latency_ms for i in self.interactions))

    def domain_metrics(self, domain: str) -> List[InteractionRecord]:
        d = domain.lower().strip()
        return [i for i in self.interactions if (i.domain or "general").lower() == d]


@dataclass
class ImprovementResult:
    summary: str
    detected_weaknesses: List[Weakness] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)


class WeaknessDetector:
    """Simple statistical weakness detector."""

    def detect(self, tracker: PerformanceTracker) -> List[Weakness]:
        if tracker.total < 3:
            return []
        weaknesses: List[Weakness] = []
        if tracker.avg_confidence < 0.6:
            weaknesses.append(
                Weakness(
                    domain="all",
                    metric="confidence",
                    severity=1.0 - tracker.avg_confidence,
                    description="Confidence drift below baseline",
                    recommendation="Increase retrieval depth and factual grounding.",
                )
            )
        if tracker.avg_latency > 5000:
            weaknesses.append(
                Weakness(
                    domain="all",
                    metric="latency",
                    severity=min(1.0, (tracker.avg_latency - 5000) / 10000),
                    description="Latency is rising above expected threshold",
                    recommendation="Enable response caching and reduce heavy symbolic passes.",
                )
            )
        short_outputs = [i for i in tracker.interactions if i.response_length <= 10]
        if short_outputs:
            weakness = len(short_outputs) / tracker.total
            if weakness > 0.2:
                weaknesses.append(
                    Weakness(
                        domain="all",
                        metric="response_verbosity",
                        severity=min(1.0, weakness),
                        description="Too many short responses",
                        recommendation="Increase reflective synthesis attempts before final answer.",
                    )
                )
        return weaknesses


class SelfImprovementLoop:
    """Persistent local loop to track outcomes and suggest policy tweaks."""

    def __init__(self, domain_defaults: Optional[Dict[str, Any]] = None,
                 improvement_interval: int = 12) -> None:
        self._tracker = PerformanceTracker()
        self._interaction_count = 0
        self._improvement_cycles = 0
        self._weaknesses: List[Weakness] = []
        self._runtime_params: Dict[str, Any] = dict({
            "web_max_facts": 5,
            "top_k_claims": 5,
            "cache_ttl_seconds": 300,
            "semantic_weight": 0.25,
            "logic_weight": 0.35,
        })
        if domain_defaults:
            self._runtime_params.update(domain_defaults)
        self._detector = WeaknessDetector()
        self._improvement_interval = max(1, improvement_interval)

    @property
    def _interaction_count(self):  # compatibility property alias used by tests
        return self.__dict__["_interaction_count"]

    @_interaction_count.setter
    def _interaction_count(self, value: int) -> None:
        self.__dict__["_interaction_count"] = int(value)

    @property
    def stats(self) -> Dict[str, Any]:
        overall = self.overall_performance
        return {
            "interaction_count": self._interaction_count,
            "improvement_cycles": self._improvement_cycles,
            "active_hypotheses": len(self._weaknesses),
            "overall_performance": overall,
            "average_confidence": self._tracker.avg_confidence,
            "average_latency_ms": self._tracker.avg_latency,
            "domain_total": len({i.domain for i in self._tracker.interactions}),
        }

    @property
    def overall_performance(self) -> float:
        if self._tracker.total == 0:
            return 0.0
        conf = self._tracker.avg_confidence
        latency_factor = max(0.0, 1.0 - (self._tracker.avg_latency / 15000.0))
        richness_factor = min(1.0, self._tracker.avg_latency / 1000.0) if self._tracker.total else 0
        base = max(0.0, min(1.0, (conf + latency_factor + richness_factor) / 3))
        return base

    def get_runtime_param(self, key: str, domain: str = "general", default: Any = None) -> Any:
        d = (domain or "general").lower()
        _ = d  # domain-specific hooks reserved for future overrides.
        return self._runtime_params.get(key, default)

    def record_interaction(self, record: InteractionRecord) -> Optional[ImprovementResult]:
        self._interaction_count += 1
        self._tracker.record(record)
        if self._interaction_count % self._improvement_interval != 0:
            return None
        return self.improve()

    def improve(self) -> ImprovementResult:
        self._improvement_cycles += 1
        weaknesses = self._detector.detect(self._tracker)
        self._weaknesses = weaknesses
        actions: List[str] = []
        if not weaknesses:
            summary = "No actionable weakness signals detected in current sample."
        else:
            for w in weaknesses:
                actions.append(f"{w.domain}:{w.metric}:{w.recommendation}")
            summary = f"Detected {len(weaknesses)} weakness signal(s): " + "; ".join(
                f"{w.domain}.{w.metric}" for w in weaknesses
            )
        return ImprovementResult(summary=summary, detected_weaknesses=weaknesses, actions=actions)
