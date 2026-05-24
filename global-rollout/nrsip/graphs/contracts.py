"""Shared contracts for multi-graph architecture.

These are intentionally minimal and implementation-agnostic so graph systems can
be implemented incrementally while sharing a consistent event/read model contract.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol


@dataclass(frozen=True)
class GraphEvent:
    """Metadata-rich event emitted when graph state changes."""

    graph_id: str
    graph_type: str
    event_type: str
    payload: Dict[str, Any] | None = None
    timestamp_ms: int = 0
    sequence: int = 0

    def __post_init__(self) -> None:
        if self.timestamp_ms <= 0:
            object.__setattr__(self, "timestamp_ms", int(time.time() * 1000))
            object.__setattr__(self, "sequence", (self.sequence or 0))


@dataclass(frozen=True)
class GraphSnapshot:
    """Structured read model returned from graph snapshots."""

    graph_id: str
    graph_type: str
    nodes: int
    edges: int
    metadata: Dict[str, Any] | None = None
    node_ids: List[str] | None = None


class IGraph(Protocol):
    """Common protocol for all graph implementations."""

    graph_id: str
    graph_type: str

    @property
    def node_count(self) -> int:
        ...

    @property
    def edge_count(self) -> int:
        ...

    def add_node(self, *args: Any, **kwargs: Any) -> Any:
        ...

    def add_edge(self, *args: Any, **kwargs: Any) -> Any:
        ...

    def get_node(self, *args: Any, **kwargs: Any) -> Any:
        ...

    def all_nodes(self) -> List[Any]:
        ...

    def all_edges(self) -> List[Any]:
        ...


class GraphReadModel(Protocol):
    """Optional read-model protocol for introspection dashboards."""

    def snapshot(self) -> Dict[str, Any]:
        ...


class GraphStore(Protocol):
    """Persistence interface for graph engines and adapters."""

    def save(self, graph: IGraph, event: Optional[GraphEvent] = None) -> None:
        ...

    def load(self, graph_id: str) -> Optional[IGraph]:
        ...

    def list_graphs(self) -> List[str]:
        ...


class InMemoryGraphStore:
    """Simple graph store used for bootstrap and local development."""

    def __init__(self) -> None:
        self._graphs: Dict[str, IGraph] = {}
        self._events: Dict[str, list[GraphEvent]] = {}
        self._sequence = 0

    def save(self, graph: IGraph, event: Optional[GraphEvent] = None) -> None:
        graph_id = graph.graph_id
        self._graphs[graph_id] = graph
        if event:
            self._sequence += 1
            en = event
            if event.timestamp_ms <= 0:
                en = GraphEvent(
                    graph_id=event.graph_id,
                    graph_type=event.graph_type,
                    event_type=event.event_type,
                    payload=event.payload or {},
                    timestamp_ms=int(time.time() * 1000),
                    sequence=self._sequence,
                )
            self._events.setdefault(graph_id, []).append(en)

    def load(self, graph_id: str) -> Optional[IGraph]:
        return self._graphs.get(graph_id)

    def list_graphs(self) -> List[str]:
        return list(self._graphs.keys())

    def events_for(self, graph_id: str) -> list[GraphEvent]:
        return list(self._events.get(graph_id, []))


def stable_event_id(event: GraphEvent) -> str:
    """Deterministic ID for event dedupe / audit traces."""
    payload = json.dumps(event.payload or {}, sort_keys=True, separators=(",", ":"))
    seed = f"{event.graph_id}:{event.event_type}:{payload}:{event.sequence}:{event.timestamp_ms}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
