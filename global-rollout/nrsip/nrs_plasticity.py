"""Adaptive thresholds and weights without retraining."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Deque, Dict, List, Optional


class PlasticityType(Enum):
    HEBBIAN = auto()
    HOMEOSTATIC = auto()
    STRUCTURAL = auto()


@dataclass
class AdaptationEvent:
    plasticity_type: PlasticityType
    target: str
    parameter: str
    old_value: float
    new_value: float
    reason: str
    timestamp: float = field(default_factory=time.time)

    @property
    def delta(self) -> float:
        return self.new_value - self.old_value


class AdaptiveThreshold:
    """Threshold that adjusts homeostatic-ally to maintain a target pass rate."""

    def __init__(
        self,
        name: str,
        initial: float,
        target_pass_rate: float = 0.8,
        learning_rate: float = 0.01,
        min_value: float = 0.0,
        max_value: float = 1.0,
        window_size: int = 100,
    ):
        self._name = name
        self._value = initial
        self._initial = initial
        self._target_pass_rate = target_pass_rate
        self._learning_rate = learning_rate
        self._min_value = min_value
        self._max_value = max_value
        self._window_size = window_size
        self._history: Deque[bool] = deque(maxlen=window_size)
        self._total_records = 0
        self._total_passes = 0

    @property
    def value(self) -> float:
        return self._value

    @property
    def current_pass_rate(self) -> float:
        if not self._history:
            return 0.0
        return sum(self._history) / len(self._history)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "name": self._name,
            "value": self._value,
            "initial": self._initial,
            "target_pass_rate": self._target_pass_rate,
            "current_pass_rate": self.current_pass_rate,
            "learning_rate": self._learning_rate,
            "window_size": self._window_size,
            "history_length": len(self._history),
            "total_records": self._total_records,
            "total_passes": self._total_passes,
        }

    def record(self, passed: bool, value: float) -> Optional[AdaptationEvent]:
        self._history.append(passed)
        self._total_records += 1
        if passed:
            self._total_passes += 1

        if len(self._history) < min(10, self._window_size):
            return None

        current_rate = self.current_pass_rate
        error = current_rate - self._target_pass_rate
        old_value = self._value

        # pass rate above target → raise threshold (make it stricter)
        # pass rate below target → lower threshold (make it more lenient)
        adjustment = error * self._learning_rate
        self._value = max(self._min_value, min(self._max_value, self._value + adjustment))

        if abs(self._value - old_value) < 1e-10:
            return None

        return AdaptationEvent(
            plasticity_type=PlasticityType.HOMEOSTATIC,
            target=self._name,
            parameter="threshold",
            old_value=old_value,
            new_value=self._value,
            reason=(
                f"pass_rate={current_rate:.4f}, "
                f"target={self._target_pass_rate:.4f}, "
                f"error={error:.4f}"
            ),
        )

    def check(self, value: float) -> bool:
        return value >= self._value

    def reset(self) -> None:
        self._value = self._initial
        self._history.clear()
        self._total_records = 0
        self._total_passes = 0


class AdaptiveWeight:
    """Weight that strengthens on success and weakens on failure (Hebbian)."""

    def __init__(
        self,
        name: str,
        initial: float = 1.0,
        learning_rate: float = 0.05,
        min_weight: float = 0.1,
        max_weight: float = 5.0,
        decay_rate: float = 0.001,
    ):
        self._name = name
        self._value = initial
        self._initial = initial
        self._learning_rate = learning_rate
        self._min_weight = min_weight
        self._max_weight = max_weight
        self._decay_rate = decay_rate
        self._total_reinforcements = 0
        self._successes = 0

    @property
    def value(self) -> float:
        return self._value

    @property
    def success_rate(self) -> float:
        if self._total_reinforcements == 0:
            return 0.0
        return self._successes / self._total_reinforcements

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "name": self._name,
            "value": self._value,
            "initial": self._initial,
            "learning_rate": self._learning_rate,
            "decay_rate": self._decay_rate,
            "total_reinforcements": self._total_reinforcements,
            "successes": self._successes,
            "success_rate": self.success_rate,
        }

    def reinforce(self, success: bool, magnitude: float = 1.0) -> AdaptationEvent:
        self._total_reinforcements += 1
        old_value = self._value
        delta = self._learning_rate * magnitude
        if success:
            self._successes += 1
            self._value = min(self._max_weight, self._value + delta)
            reason = f"success reinforcement, magnitude={magnitude:.4f}"
        else:
            self._value = max(self._min_weight, self._value - delta)
            reason = f"failure penalty, magnitude={magnitude:.4f}"
        return AdaptationEvent(
            plasticity_type=PlasticityType.HEBBIAN,
            target=self._name,
            parameter="weight",
            old_value=old_value,
            new_value=self._value,
            reason=reason,
        )

    def apply_decay(self) -> Optional[AdaptationEvent]:
        if self._decay_rate <= 0:
            return None
        old_value = self._value
        decay_amount = self._value * self._decay_rate
        self._value = max(self._min_weight, self._value - decay_amount)
        if abs(self._value - old_value) < 1e-10:
            return None
        return AdaptationEvent(
            plasticity_type=PlasticityType.STRUCTURAL,
            target=self._name,
            parameter="weight",
            old_value=old_value,
            new_value=self._value,
            reason=f"decay_rate={self._decay_rate:.6f}, amount={decay_amount:.6f}",
        )


class PlasticityManager:
    """Central registry for adaptive thresholds and weights."""

    def __init__(self) -> None:
        self._thresholds: Dict[str, AdaptiveThreshold] = {}
        self._weights: Dict[str, AdaptiveWeight] = {}
        self._events: List[AdaptationEvent] = []

    # -- factory helpers ------------------------------------------------------

    def add_threshold(
        self,
        name: str,
        initial: float,
        target_pass_rate: float = 0.8,
        learning_rate: float = 0.01,
        min_value: float = 0.0,
        max_value: float = 1.0,
        window_size: int = 100,
    ) -> AdaptiveThreshold:
        threshold = AdaptiveThreshold(
            name=name,
            initial=initial,
            target_pass_rate=target_pass_rate,
            learning_rate=learning_rate,
            min_value=min_value,
            max_value=max_value,
            window_size=window_size,
        )
        self._thresholds[name] = threshold
        return threshold

    def add_weight(
        self,
        name: str,
        initial: float = 1.0,
        learning_rate: float = 0.05,
        min_weight: float = 0.1,
        max_weight: float = 5.0,
        decay_rate: float = 0.001,
    ) -> AdaptiveWeight:
        weight = AdaptiveWeight(
            name=name,
            initial=initial,
            learning_rate=learning_rate,
            min_weight=min_weight,
            max_weight=max_weight,
            decay_rate=decay_rate,
        )
        self._weights[name] = weight
        return weight

    # -- operations -----------------------------------------------------------

    def record_outcome(
        self, threshold_name: str, passed: bool, value: float
    ) -> Optional[AdaptationEvent]:
        threshold = self._thresholds.get(threshold_name)
        if threshold is None:
            raise KeyError(f"Threshold '{threshold_name}' not found")
        event = threshold.record(passed, value)
        if event is not None:
            self._events.append(event)
        return event

    def reinforce_weight(
        self, weight_name: str, success: bool, magnitude: float = 1.0
    ) -> Optional[AdaptationEvent]:
        weight = self._weights.get(weight_name)
        if weight is None:
            raise KeyError(f"Weight '{weight_name}' not found")
        event = weight.reinforce(success, magnitude)
        self._events.append(event)
        return event

    def get_threshold(self, name: str) -> AdaptiveThreshold:
        if name not in self._thresholds:
            raise KeyError(f"Threshold '{name}' not found")
        return self._thresholds[name]

    def get_weight(self, name: str) -> AdaptiveWeight:
        if name not in self._weights:
            raise KeyError(f"Weight '{name}' not found")
        return self._weights[name]

    def check_threshold(self, name: str, value: float) -> bool:
        return self.get_threshold(name).check(value)

    def decay_all_weights(self) -> List[AdaptationEvent]:
        events: List[AdaptationEvent] = []
        for weight in self._weights.values():
            event = weight.apply_decay()
            if event is not None:
                events.append(event)
                self._events.append(event)
        return events

    # -- properties -----------------------------------------------------------

    @property
    def events(self) -> List[AdaptationEvent]:
        return list(self._events)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "thresholds": {n: t.stats for n, t in self._thresholds.items()},
            "weights": {n: w.stats for n, w in self._weights.items()},
            "total_events": len(self._events),
            "events_by_type": {
                pt.name: sum(1 for e in self._events if e.plasticity_type == pt)
                for pt in PlasticityType
            },
        }
