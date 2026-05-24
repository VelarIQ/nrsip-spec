"""NRSIP Multi-Agent Orchestration — Task Decomposition & Coordination.

Enables complex queries to be decomposed into sub-tasks, each routed to
specialist NRS instances, with coordinated context sharing and result aggregation.

Features:
  1. Task Decomposition: complex query → sub-tasks → specialist routing
     (e.g., medical validation → Instance A, legal analysis → Instance B)
  2. Context Management: NRSIP context packets propagate relevant VLT memory
     entries between instances without duplicating full memory.
  3. Result Aggregation: sub-task results collected, each receives its own H_score,
     merged into composite response with per-section provenance.
  4. Streaming Coordination: timestamped control packets synchronize processing
     across instances for live workloads (real-time video + text commentary).

Patent-covered: Multi-agent orchestration, task decomposition, context management.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


class TaskStatus(str, Enum):
    PENDING = "PENDING"
    DISPATCHED = "DISPATCHED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"


class MergeStrategy(str, Enum):
    SEQUENTIAL = "SEQUENTIAL"        # Concatenate results in order
    CONFIDENCE_WEIGHTED = "CONFIDENCE_WEIGHTED"  # Weight by confidence score
    SECTION_LABELED = "SECTION_LABELED"  # [VALIDATED]/[CREATIVE] per section
    BEST_OF = "BEST_OF"              # Highest H_score wins


@dataclass
class SubTask:
    """A decomposed sub-task to be routed to a specialist instance."""
    task_id: str
    query: str
    domain: str
    required_lobe: str
    required_tier: str = "T2"
    required_mode: str = ""
    priority: int = 0
    timeout_ms: int = 10000
    status: TaskStatus = TaskStatus.PENDING
    assigned_instance: str = ""


@dataclass
class SubTaskResult:
    """Result from a completed sub-task."""
    task_id: str
    instance_id: str
    result: Any
    confidence: float
    h_score: float
    h_verdict: str
    processing_mode: str
    processing_time_ms: float
    provenance: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextPacket:
    """NRSIP context packet for sharing VLT state between instances."""
    source_instance: str
    target_instance: str
    vlt_entries: List[Dict[str, Any]]
    session_id: str
    sequence: int
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    @property
    def entry_count(self) -> int:
        return len(self.vlt_entries)


@dataclass
class CompositeResponse:
    """Merged result from multi-agent processing."""
    query_hash: str
    sections: List[Dict[str, Any]]
    overall_confidence: float
    overall_h_score: float
    merge_strategy: str
    total_sub_tasks: int
    successful_sub_tasks: int
    failed_sub_tasks: int
    total_processing_time_ms: float
    per_section_provenance: List[Dict[str, Any]]
    coordinator_id: str


# ─── Task Decomposer ────────────────────────────────────────────────

class TaskDecomposer:
    """Decomposes complex queries into domain-specific sub-tasks."""

    DOMAIN_KEYWORDS: Dict[str, List[str]] = {
        "medical": ["medical", "health", "clinical", "patient", "diagnosis", "treatment", "drug", "pharmacology"],
        "legal": ["legal", "law", "regulation", "court", "statute", "compliance", "rights", "contract"],
        "financial": ["financial", "market", "stock", "investment", "bank", "currency", "revenue", "profit"],
        "mathematical": ["calculate", "compute", "equation", "formula", "prove", "theorem", "integral"],
        "temporal": ["when", "timeline", "history", "sequence", "before", "after", "during", "era"],
        "spatial": ["where", "location", "map", "geometry", "distance", "area", "volume", "shape"],
        "creative": ["write", "compose", "imagine", "create", "design", "brainstorm", "story", "poem"],
        "telecom": ["cell tower", "antenna", "5g", "4g", "lte", "3gpp", "ericsson", "base station",
                    "spectrum", "mimo", "handover", "network slicing", "ran", "core network",
                    "drive test", "fault isolation", "kpi", "coverage", "optimization"],
    }

    DOMAIN_TO_LOBE: Dict[str, str] = {
        "medical": "linguistic",
        "legal": "logical",
        "financial": "mathematical",
        "mathematical": "mathematical",
        "temporal": "temporal",
        "spatial": "spatial",
        "creative": "creative",
        "telecom": "causal",
    }

    def decompose(self, query: str) -> List[SubTask]:
        """Decompose a query into domain-specific sub-tasks."""
        query_lower = query.lower()
        detected_domains: Dict[str, int] = {}

        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            hits = sum(1 for kw in keywords if kw in query_lower)
            if hits > 0:
                detected_domains[domain] = hits

        if not detected_domains:
            return [SubTask(
                task_id=hashlib.sha256(f"0:{query}".encode()).hexdigest()[:12],
                query=query,
                domain="general",
                required_lobe="linguistic",
            )]

        if len(detected_domains) == 1:
            domain = list(detected_domains.keys())[0]
            return [SubTask(
                task_id=hashlib.sha256(f"0:{query}".encode()).hexdigest()[:12],
                query=query,
                domain=domain,
                required_lobe=self.DOMAIN_TO_LOBE.get(domain, "linguistic"),
            )]

        tasks = []
        for i, (domain, _) in enumerate(sorted(detected_domains.items(), key=lambda x: -x[1])):
            tasks.append(SubTask(
                task_id=hashlib.sha256(f"{i}:{domain}:{query}".encode()).hexdigest()[:12],
                query=query,
                domain=domain,
                required_lobe=self.DOMAIN_TO_LOBE.get(domain, "linguistic"),
                priority=i,
            ))
        return tasks


# ─── Result Aggregator ───────────────────────────────────────────────

class ResultAggregator:
    """Aggregates sub-task results into a composite response."""

    def aggregate(
        self,
        query: str,
        results: List[SubTaskResult],
        strategy: MergeStrategy = MergeStrategy.SECTION_LABELED,
        coordinator_id: str = "",
    ) -> CompositeResponse:
        query_hash = hashlib.sha256(query.encode()).hexdigest()
        start_ms = time.monotonic() * 1000

        successful = [r for r in results if r.h_score > 0]
        failed = [r for r in results if r.h_score <= 0]

        sections = []
        provenance_entries = []

        if strategy == MergeStrategy.SECTION_LABELED:
            for r in successful:
                label = "VALIDATED" if r.processing_mode == "DETERMINISTIC" else "CREATIVE"
                sections.append({
                    "task_id": r.task_id,
                    "content": r.result,
                    "label": label,
                    "confidence": r.confidence,
                    "h_score": r.h_score,
                    "h_verdict": r.h_verdict,
                    "instance_id": r.instance_id,
                })
                provenance_entries.append(r.provenance)

        elif strategy == MergeStrategy.CONFIDENCE_WEIGHTED:
            total_conf = sum(r.confidence for r in successful) or 1.0
            for r in successful:
                sections.append({
                    "task_id": r.task_id,
                    "content": r.result,
                    "weight": r.confidence / total_conf,
                    "confidence": r.confidence,
                    "h_score": r.h_score,
                })
                provenance_entries.append(r.provenance)

        elif strategy == MergeStrategy.BEST_OF:
            if successful:
                best = max(successful, key=lambda r: r.h_score)
                sections.append({
                    "task_id": best.task_id,
                    "content": best.result,
                    "confidence": best.confidence,
                    "h_score": best.h_score,
                })
                provenance_entries.append(best.provenance)

        else:
            for r in successful:
                sections.append({
                    "task_id": r.task_id,
                    "content": r.result,
                    "confidence": r.confidence,
                    "h_score": r.h_score,
                })
                provenance_entries.append(r.provenance)

        overall_conf = sum(r.confidence for r in successful) / max(len(successful), 1)
        overall_h = sum(r.h_score for r in successful) / max(len(successful), 1)

        return CompositeResponse(
            query_hash=query_hash,
            sections=sections,
            overall_confidence=round(overall_conf, 4),
            overall_h_score=round(overall_h, 4),
            merge_strategy=strategy.value,
            total_sub_tasks=len(results),
            successful_sub_tasks=len(successful),
            failed_sub_tasks=len(failed),
            total_processing_time_ms=round(time.monotonic() * 1000 - start_ms, 2),
            per_section_provenance=provenance_entries,
            coordinator_id=coordinator_id,
        )


# ─── Orchestration Coordinator ───────────────────────────────────────

class OrchestrationCoordinator:
    """Coordinates multi-agent query processing end-to-end."""

    def __init__(self, coordinator_id: str = ""):
        self.coordinator_id = coordinator_id or hashlib.sha256(
            str(time.time()).encode()
        ).hexdigest()[:12]
        self.decomposer = TaskDecomposer()
        self.aggregator = ResultAggregator()

    def plan(self, query: str) -> List[SubTask]:
        return self.decomposer.decompose(query)

    def build_context_packet(
        self,
        source: str,
        target: str,
        vlt_entries: List[Dict[str, Any]],
        session_id: str,
        sequence: int,
    ) -> ContextPacket:
        return ContextPacket(
            source_instance=source,
            target_instance=target,
            vlt_entries=vlt_entries,
            session_id=session_id,
            sequence=sequence,
        )

    def merge(
        self,
        query: str,
        results: List[SubTaskResult],
        strategy: MergeStrategy = MergeStrategy.SECTION_LABELED,
    ) -> CompositeResponse:
        return self.aggregator.aggregate(query, results, strategy, self.coordinator_id)
