"""Bidirectional Hierarchical Processing Pipeline.

Ported from nrsi-guide-cursor-package/source/core/hierarchy.py for the
global-rollout runtime.  Self-contained — no dependency on nrsi package.

Supports full bidirectional data flow between layers:
  - Feedforward (upward):  sensory → pattern → reasoning → validation
  - Feedback (downward):   validation → reasoning → pattern → sensory
  - Lateral:               layer-to-layer at the same level

All data flow is tracked and auditable via FlowRecord.

Patent-covered: Bidirectional neuromorphic processing hierarchy,
FlowRecord audit trail, convergent cycle processing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set


# ── Flow Direction ───────────────────────────────────────────────────────────

class FlowDirection(Enum):
    FEEDFORWARD = auto()
    FEEDBACK = auto()
    LATERAL = auto()


# ── Layer ────────────────────────────────────────────────────────────────────

class Layer:
    """A processing layer in the neuromorphic hierarchy.

    Each layer has feedforward, optional feedback, and optional lateral
    processors, plus persistent state across cycles.
    """

    def __init__(self, name: str, level: int,
                 processor: Optional[Callable] = None,
                 feedback_processor: Optional[Callable] = None,
                 lateral_processor: Optional[Callable] = None,
                 description: Optional[str] = None):
        if level < 0:
            raise ValueError(f"Layer level must be non-negative, got {level}")
        self.name = name
        self.level = level
        self.description = description
        self._processor = processor
        self._feedback_processor = feedback_processor
        self._lateral_processor = lateral_processor
        self._state: Dict[str, Any] = {}
        self._feedforward_count = 0
        self._feedback_count = 0
        self._lateral_count = 0
        self._total_time_ms = 0.0

    def process(self, data: Any, context: Optional[Any] = None) -> Any:
        return self._execute(self._processor, data, context, "feedforward")

    def process_feedback(self, data: Any, context: Optional[Any] = None) -> Any:
        if self._feedback_processor:
            return self._execute(self._feedback_processor, data, context, "feedback")
        return data

    def process_lateral(self, data: Any, context: Optional[Any] = None) -> Any:
        if self._lateral_processor:
            return self._execute(self._lateral_processor, data, context, "lateral")
        return data

    def _execute(self, processor: Optional[Callable], data: Any,
                 context: Optional[Any], direction: str) -> Any:
        start = time.time()
        if processor:
            result = processor(data, context) if context is not None else processor(data)
        else:
            result = data
        elapsed = (time.time() - start) * 1000
        self._total_time_ms += elapsed
        if direction == "feedforward":
            self._feedforward_count += 1
        elif direction == "feedback":
            self._feedback_count += 1
        elif direction == "lateral":
            self._lateral_count += 1
        return result

    def set_state(self, key: str, value: Any) -> None:
        self._state[key] = value

    def get_state(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def clear_state(self) -> None:
        self._state.clear()

    @property
    def state(self) -> Dict[str, Any]:
        return dict(self._state)

    def set_processor(self, fn: Callable) -> "Layer":
        self._processor = fn
        return self

    def set_feedback_processor(self, fn: Callable) -> "Layer":
        self._feedback_processor = fn
        return self

    def set_lateral_processor(self, fn: Callable) -> "Layer":
        self._lateral_processor = fn
        return self

    @property
    def stats(self) -> Dict[str, Any]:
        total = self._feedforward_count + self._feedback_count + self._lateral_count
        return {
            "name": self.name, "level": self.level,
            "feedforward": self._feedforward_count,
            "feedback": self._feedback_count,
            "lateral": self._lateral_count,
            "total": total,
            "avg_time_ms": self._total_time_ms / total if total > 0 else 0.0,
        }

    def __lt__(self, other: "Layer") -> bool:
        return self.level < other.level

    def __repr__(self) -> str:
        return f"Layer(name='{self.name}', level={self.level})"


# ── Flow Record ──────────────────────────────────────────────────────────────

@dataclass
class FlowRecord:
    """Records a single data movement between layers — full audit trail."""
    cycle: int
    direction: FlowDirection
    source_name: str
    source_level: int
    target_name: str
    target_level: int
    input_data: Any
    output_data: Any
    elapsed_ms: float
    success: bool
    error: Optional[str] = None
    inhibited: bool = False
    inhibition_reason: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def __str__(self) -> str:
        if self.inhibited:
            return (f"[INHIBITED] {self.target_name}(L{self.target_level}) "
                    f"-- {self.inhibition_reason}")
        arrows = {
            FlowDirection.FEEDFORWARD: "^",
            FlowDirection.FEEDBACK: "v",
            FlowDirection.LATERAL: "<->",
        }
        arrow = arrows[self.direction]
        status = "OK" if self.success else "FAIL"
        return (f"{status} [{self.direction.name:11}] "
                f"{self.source_name}(L{self.source_level}) {arrow} "
                f"{self.target_name}(L{self.target_level}) "
                f"({self.elapsed_ms:.1f}ms)")


# ── Pipeline Result ──────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    """Result of processing through the bidirectional hierarchy."""
    success: bool
    final_output: Any
    flow_records: List[FlowRecord]
    total_cycles: int
    total_elapsed_ms: float
    converged: bool = False
    convergence_reason: Optional[str] = None

    @property
    def feedforward_count(self) -> int:
        return sum(1 for r in self.flow_records
                   if r.direction == FlowDirection.FEEDFORWARD and not r.inhibited)

    @property
    def feedback_count(self) -> int:
        return sum(1 for r in self.flow_records
                   if r.direction == FlowDirection.FEEDBACK and not r.inhibited)

    @property
    def inhibited_count(self) -> int:
        return sum(1 for r in self.flow_records if r.inhibited)

    @property
    def summary(self) -> str:
        status = "CONVERGED" if self.converged else ("COMPLETED" if self.success else "FAILED")
        lines = [
            f"Pipeline {status}: {self.total_cycles} cycle(s)",
            f"  Flows: {self.feedforward_count} ff, {self.feedback_count} fb, {self.inhibited_count} inhibited",
            f"  Time: {self.total_elapsed_ms:.1f}ms",
        ]
        if self.convergence_reason:
            lines.append(f"  Convergence: {self.convergence_reason}")
        for r in self.flow_records:
            lines.append(f"    {r}")
        return "\n".join(lines)


# ── Bidirectional Pipeline ───────────────────────────────────────────────────

class HierarchicalPipeline:
    """Bidirectional processing pipeline.

    Three modes:
      single  — Feedforward only, one pass up.
      cycle   — Feedforward up, then feedback down (one cycle).
      converge — Repeat cycles until output stabilizes.
    """

    def __init__(self, layers: Optional[List[Layer]] = None,
                 name: str = "pipeline"):
        self.name = name
        self._layers: List[Layer] = []
        self._layers_by_name: Dict[str, Layer] = {}
        self._inhibited_layers: Dict[int, Set[str]] = {}

        if layers:
            for lay in sorted(layers, key=lambda x: x.level):
                self.add_layer(lay)

    def add_layer(self, layer_obj: Layer) -> "HierarchicalPipeline":
        if layer_obj.name in self._layers_by_name:
            raise ValueError(f"Layer '{layer_obj.name}' already exists")
        self._layers.append(layer_obj)
        self._layers.sort(key=lambda l: l.level)
        self._layers_by_name[layer_obj.name] = layer_obj
        return self

    def get_layer(self, name: str) -> Layer:
        if name not in self._layers_by_name:
            raise KeyError(f"Layer '{name}' not found. "
                           f"Available: {', '.join(self._layers_by_name.keys())}")
        return self._layers_by_name[name]

    def process(self, data: Any, context: Optional[Any] = None,
                mode: str = "single", max_cycles: int = 5,
                convergence_fn: Optional[Callable[[Any, Any], bool]] = None) -> PipelineResult:
        if not self._layers:
            raise ValueError("Pipeline has no layers")

        if mode == "single":
            return self._single_pass(data, context)
        elif mode == "cycle":
            return self._full_cycle(data, context)
        elif mode == "converge":
            return self._convergent(data, context, max_cycles, convergence_fn)
        raise ValueError(f"Unknown mode: '{mode}'")

    def _single_pass(self, data: Any, context: Optional[Any]) -> PipelineResult:
        start = time.time()
        records: List[FlowRecord] = []
        current = data
        for i, lyr in enumerate(self._layers):
            record = self._exec(lyr, current, context, FlowDirection.FEEDFORWARD,
                                self._layers[i - 1] if i > 0 else None, cycle=0)
            records.append(record)
            if not record.success:
                return PipelineResult(False, None, records, 0, (time.time() - start) * 1000)
            current = record.output_data
        return PipelineResult(True, current, records, 1, (time.time() - start) * 1000)

    def _full_cycle(self, data: Any, context: Optional[Any]) -> PipelineResult:
        start = time.time()
        records: List[FlowRecord] = []
        current = data

        for i, lyr in enumerate(self._layers):
            record = self._exec(lyr, current, context, FlowDirection.FEEDFORWARD,
                                self._layers[i - 1] if i > 0 else None, cycle=0)
            records.append(record)
            if not record.success:
                return PipelineResult(False, None, records, 0, (time.time() - start) * 1000)
            current = record.output_data

        for i in range(len(self._layers) - 1, -1, -1):
            lyr = self._layers[i]
            src = self._layers[i + 1] if i < len(self._layers) - 1 else None
            record = self._exec(lyr, current, context, FlowDirection.FEEDBACK, src, cycle=0)
            records.append(record)
            if not record.success:
                return PipelineResult(False, None, records, 1, (time.time() - start) * 1000)
            current = record.output_data

        return PipelineResult(True, current, records, 1, (time.time() - start) * 1000)

    def _convergent(self, data: Any, context: Optional[Any],
                    max_cycles: int,
                    convergence_fn: Optional[Callable]) -> PipelineResult:
        start = time.time()
        all_records: List[FlowRecord] = []
        current = data
        previous = None
        converged = False
        reason = None
        cycle = 0

        for cycle in range(max_cycles):
            ff = current
            for i, lyr in enumerate(self._layers):
                rec = self._exec(lyr, ff, context, FlowDirection.FEEDFORWARD,
                                 self._layers[i - 1] if i > 0 else None, cycle=cycle)
                all_records.append(rec)
                if not rec.success:
                    return PipelineResult(False, None, all_records, cycle + 1,
                                         (time.time() - start) * 1000)
                ff = rec.output_data

            fb = ff
            for i in range(len(self._layers) - 1, -1, -1):
                lyr = self._layers[i]
                src = self._layers[i + 1] if i < len(self._layers) - 1 else None
                rec = self._exec(lyr, fb, context, FlowDirection.FEEDBACK, src, cycle=cycle)
                all_records.append(rec)
                if not rec.success:
                    return PipelineResult(False, None, all_records, cycle + 1,
                                         (time.time() - start) * 1000)
                fb = rec.output_data

            current = fb

            if previous is not None:
                if convergence_fn:
                    if convergence_fn(previous, current):
                        converged = True
                        reason = f"Converged at cycle {cycle + 1}"
                        break
                else:
                    if self._equal(previous, current):
                        converged = True
                        reason = f"Output stabilized at cycle {cycle + 1}"
                        break
            previous = current

        if not converged:
            reason = f"Max cycles ({max_cycles}) reached"

        return PipelineResult(
            success=True, final_output=current, flow_records=all_records,
            total_cycles=cycle + 1, total_elapsed_ms=(time.time() - start) * 1000,
            converged=converged, convergence_reason=reason,
        )

    def _exec(self, lyr: Layer, data: Any, context: Optional[Any],
              direction: FlowDirection, source: Optional[Layer],
              cycle: int) -> FlowRecord:
        start = time.time()
        try:
            if direction == FlowDirection.FEEDFORWARD:
                output = lyr.process(data, context)
            elif direction == FlowDirection.FEEDBACK:
                output = lyr.process_feedback(data, context)
            else:
                output = lyr.process_lateral(data, context)

            return FlowRecord(
                cycle=cycle, direction=direction,
                source_name=source.name if source else "input",
                source_level=source.level if source else -1,
                target_name=lyr.name, target_level=lyr.level,
                input_data=data, output_data=output,
                elapsed_ms=(time.time() - start) * 1000, success=True,
            )
        except Exception as e:
            return FlowRecord(
                cycle=cycle, direction=direction,
                source_name=source.name if source else "input",
                source_level=source.level if source else -1,
                target_name=lyr.name, target_level=lyr.level,
                input_data=data, output_data=None,
                elapsed_ms=(time.time() - start) * 1000, success=False, error=str(e),
            )

    @staticmethod
    def _equal(a: Any, b: Any) -> bool:
        try:
            return a == b
        except Exception:
            return str(a) == str(b)

    @property
    def layers(self) -> List[Layer]:
        return list(self._layers)

    @property
    def depth(self) -> int:
        return len(self._layers)

    def __repr__(self) -> str:
        layer_names = " <-> ".join(f"{l.name}(L{l.level})" for l in self._layers)
        return f"HierarchicalPipeline({layer_names})"


# ── Convenience Decorator ────────────────────────────────────────────────────

def layer(name: str, level: int, description: Optional[str] = None,
          feedback: Optional[Callable] = None,
          lateral: Optional[Callable] = None):
    """Decorator to create a Layer from a function."""
    def decorator(fn: Callable) -> Layer:
        lay = Layer(
            name=name, level=level, processor=fn,
            feedback_processor=feedback, lateral_processor=lateral,
            description=description,
        )
        return lay
    return decorator
