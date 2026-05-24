"""Registry for graph instances used by the multi-graph runtime."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Dict, Iterable, Optional, TypeVar

from .contracts import IGraph


G = TypeVar("G", bound=IGraph)


@dataclass
class GraphDefinition:
    graph_id: str
    graph_type: str
    graph: IGraph
    description: str = ""


class GraphRegistry:
    """Thread-safe singleton-style registry for active graphs."""

    def __init__(self) -> None:
        self._graphs: Dict[str, GraphDefinition] = {}
        self._lock = RLock()

    def register(self, graph: IGraph) -> None:
        key = f"{graph.graph_type}:{graph.graph_id}"
        with self._lock:
            self._graphs[key] = GraphDefinition(
                graph_id=graph.graph_id,
                graph_type=graph.graph_type,
                graph=graph,
            )

    def unregister(self, graph_type: str, graph_id: str) -> None:
        key = f"{graph_type}:{graph_id}"
        with self._lock:
            self._graphs.pop(key, None)

    def get(self, graph_type: str, graph_id: str) -> Optional[IGraph]:
        key = f"{graph_type}:{graph_id}"
        with self._lock:
            item = self._graphs.get(key)
            return item.graph if item else None

    def by_type(self, graph_type: str) -> Iterable[IGraph]:
        with self._lock:
            return [d.graph for d in self._graphs.values() if d.graph_type == graph_type]

    def all(self) -> Iterable[IGraph]:
        with self._lock:
            return [d.graph for d in self._graphs.values()]

    def contains(self, graph_type: str, graph_id: str) -> bool:
        key = f"{graph_type}:{graph_id}"
        with self._lock:
            return key in self._graphs


GLOBAL_GRAPH_REGISTRY = GraphRegistry()
