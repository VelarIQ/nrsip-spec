"""Parallel processing with merge strategies."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Tuple


class MergeStrategy(Enum):
    WINNER = auto()
    CONSENSUS = auto()
    WEIGHTED = auto()
    ALL = auto()


@dataclass
class PathwayResult:
    pathway_name: str
    output: Any
    confidence: float
    elapsed_ms: float
    success: bool
    error: Optional[str] = None
    inhibited: bool = False
    inhibited_by: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class ParallelResult:
    merged_output: Any
    merged_confidence: float
    strategy_used: MergeStrategy
    winner: Optional[str]
    pathway_results: List[PathwayResult]
    total_elapsed_ms: float

    @property
    def pathways_run(self) -> int:
        return sum(1 for r in self.pathway_results if not r.inhibited)

    @property
    def pathways_inhibited(self) -> int:
        return sum(1 for r in self.pathway_results if r.inhibited)

    @property
    def summary(self) -> str:
        succeeded = sum(
            1 for r in self.pathway_results if r.success and not r.inhibited
        )
        total = len(self.pathway_results)
        return (
            f"ParallelResult[{self.strategy_used.name}]: "
            f"{succeeded}/{total} succeeded, "
            f"{self.pathways_inhibited} inhibited, "
            f"winner={self.winner}, "
            f"confidence={self.merged_confidence:.4f}, "
            f"elapsed={self.total_elapsed_ms:.2f}ms"
        )


class Pathway:
    """Named processing pathway with an associated weight.

    The *processor* callable receives data and should return either a bare
    value (assigned a default confidence of 0.5) or a ``(value, confidence)``
    tuple.
    """

    def __init__(
        self,
        name: str,
        processor: Callable,
        weight: float = 1.0,
        description: Optional[str] = None,
    ):
        self.name = name
        self.processor = processor
        self.weight = weight
        self.description = description

    def execute(self, data: Any) -> PathwayResult:
        start = time.monotonic()
        try:
            result = self.processor(data)
            elapsed_ms = (time.monotonic() - start) * 1000
            if isinstance(result, tuple) and len(result) == 2:
                output, confidence = result
            else:
                output = result
                confidence = 0.5
            return PathwayResult(
                pathway_name=self.name,
                output=output,
                confidence=float(confidence),
                elapsed_ms=elapsed_ms,
                success=True,
            )
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            return PathwayResult(
                pathway_name=self.name,
                output=None,
                confidence=0.0,
                elapsed_ms=elapsed_ms,
                success=False,
                error=str(exc),
            )


class ParallelLayer:
    """Executes pathways concurrently and merges their outputs."""

    def __init__(
        self,
        name: str,
        pathways: Optional[List[Pathway]] = None,
        merge: MergeStrategy = MergeStrategy.WINNER,
        consensus_threshold: float = 0.8,
        lateral_inhibition: bool = False,
        inhibition_threshold: float = 0.95,
        max_workers: Optional[int] = None,
        description: Optional[str] = None,
    ):
        self._name = name
        self._pathways: List[Pathway] = list(pathways) if pathways else []
        self._merge = merge
        self._consensus_threshold = consensus_threshold
        self._lateral_inhibition = lateral_inhibition
        self._inhibition_threshold = inhibition_threshold
        self._max_workers = max_workers
        self._description = description
        self._inhibition_events: List[Dict[str, Any]] = []
        self._total_processed = 0

    def add_pathway(self, pathway: Pathway) -> ParallelLayer:
        self._pathways.append(pathway)
        return self

    def process(self, data: Any) -> ParallelResult:
        start = time.monotonic()
        self._total_processed += 1

        workers = self._max_workers or max(len(self._pathways), 1)
        completed_results: List[PathwayResult] = []
        inhibitor: Optional[PathwayResult] = None

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(pw.execute, data): pw for pw in self._pathways
            }
            for future in as_completed(futures):
                result = future.result()
                completed_results.append(result)
                if (
                    self._lateral_inhibition
                    and inhibitor is None
                    and result.success
                    and result.confidence >= self._inhibition_threshold
                ):
                    inhibitor = result

        if self._lateral_inhibition and inhibitor is not None:
            for r in completed_results:
                if (
                    r.pathway_name != inhibitor.pathway_name
                    and r.confidence < inhibitor.confidence
                ):
                    r.inhibited = True
                    r.inhibited_by = inhibitor.pathway_name
                    self._inhibition_events.append({
                        "inhibitor": inhibitor.pathway_name,
                        "inhibited": r.pathway_name,
                        "inhibitor_confidence": inhibitor.confidence,
                        "inhibited_confidence": r.confidence,
                        "timestamp": time.time(),
                    })

        active = [r for r in completed_results if r.success and not r.inhibited]
        merged_output, merged_confidence, winner_name = self._apply_merge(active)

        total_elapsed_ms = (time.monotonic() - start) * 1000

        return ParallelResult(
            merged_output=merged_output,
            merged_confidence=merged_confidence,
            strategy_used=self._merge,
            winner=winner_name,
            pathway_results=completed_results,
            total_elapsed_ms=total_elapsed_ms,
        )

    # -- merge strategies -----------------------------------------------------

    def _apply_merge(
        self, active: List[PathwayResult]
    ) -> Tuple[Any, float, Optional[str]]:
        if not active:
            return None, 0.0, None

        if self._merge == MergeStrategy.WINNER:
            best = max(active, key=lambda r: r.confidence)
            return best.output, best.confidence, best.pathway_name

        if self._merge == MergeStrategy.CONSENSUS:
            groups: Dict[str, List[PathwayResult]] = {}
            for r in active:
                key = str(r.output)
                groups.setdefault(key, []).append(r)
            best_group = max(groups.values(), key=len)
            agreement = len(best_group) / len(active)
            if agreement >= self._consensus_threshold:
                avg_conf = sum(r.confidence for r in best_group) / len(best_group)
                return best_group[0].output, avg_conf, best_group[0].pathway_name
            best = max(active, key=lambda r: r.confidence)
            return best.output, best.confidence * 0.8, best.pathway_name

        if self._merge == MergeStrategy.WEIGHTED:
            pathway_lookup = {p.name: p for p in self._pathways}
            total_weight = 0.0
            weighted_confidence = 0.0
            best_weighted: Optional[PathwayResult] = None
            best_score = -1.0
            for r in active:
                w = pathway_lookup[r.pathway_name].weight if r.pathway_name in pathway_lookup else 1.0
                score = r.confidence * w
                total_weight += w
                weighted_confidence += r.confidence * w
                if score > best_score:
                    best_score = score
                    best_weighted = r
            avg_confidence = weighted_confidence / total_weight if total_weight > 0 else 0.0
            winner = best_weighted.pathway_name if best_weighted else None
            output = best_weighted.output if best_weighted else None
            return output, avg_confidence, winner

        if self._merge == MergeStrategy.ALL:
            outputs = [r.output for r in active]
            avg_confidence = sum(r.confidence for r in active) / len(active)
            return outputs, avg_confidence, None

        best = max(active, key=lambda r: r.confidence)
        return best.output, best.confidence, best.pathway_name

    # -- properties -----------------------------------------------------------

    @property
    def pathways(self) -> List[Pathway]:
        return list(self._pathways)

    @property
    def inhibition_events(self) -> List[Dict[str, Any]]:
        return list(self._inhibition_events)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "name": self._name,
            "pathway_count": len(self._pathways),
            "merge_strategy": self._merge.name,
            "lateral_inhibition": self._lateral_inhibition,
            "total_processed": self._total_processed,
            "total_inhibition_events": len(self._inhibition_events),
        }
