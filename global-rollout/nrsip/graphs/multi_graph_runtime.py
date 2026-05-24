"""Utilities to initialize and expose the multi-graph architecture.

This module provides a deterministic graph registry for:
- Reasoning
- Epistemic
- Learning
- Metacognitive
- Calibration
- ToolAction
- Dialogue
- CognitiveDebt
- TrustPolicy
- Temporal
- Ontology
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict

logger = logging.getLogger("nrsip.graphs.multi_graph_runtime")

from nrsip.reasoning_bayesian import GraphConfidenceManager
from nrsip.reasoning_epistemic import EpistemicEngine
from nrsip.reasoning_graph import CausalGraph
from nrsip.reasoning_governance import KnowledgeIngestionGate
from nrsip.reasoning_learning import ConversationalLearner
from .graph_registry import GLOBAL_GRAPH_REGISTRY


@dataclass
class MultiGraphBundle:
    """Collection of active cognitive graphs and graph-specific engines."""

    graphs: Dict[str, CausalGraph] = field(default_factory=dict)
    engines: Dict[str, Any] = field(default_factory=dict)

    def get_graph(self, graph_type: str, graph_id: str = "default") -> CausalGraph | None:
        return self.graphs.get(f"{graph_type}:{graph_id}")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "graphs": {
                key: {
                    "node_count": graph.node_count,
                    "edge_count": graph.edge_count,
                }
                for key, graph in self.graphs.items()
            },
            "engines": list(self.engines.keys()),
        }


def _build_graph(graph_type: str, graph_id: str = "default") -> CausalGraph:
    return CausalGraph(graph_id=graph_id, graph_type=graph_type)


def install_multi_graph_bundle(force: bool = False) -> MultiGraphBundle:
    """Create and register the multi-graph set used across NRS reasoning stages.

    `force=True` re-registers graphs even if they already exist in the
    registry, which is useful when reinitializing a worker in a long-lived
    process where the registry may be pre-populated.
    """
    bundle = MultiGraphBundle()

    definitions = {
        "reasoning": ("reasoning", "core"),
        "epistemic": ("epistemic", "core"),
        "learning": ("learning", "core"),
        "metacognitive": ("metacognitive", "core"),
        "calibration": ("calibration", "core"),
        "tool_action": ("tool_action", "core"),
        "dialogue": ("dialogue", "core"),
        "cognitive_debt": ("cognitive_debt", "core"),
        "trust_policy": ("trust_policy", "core"),
        "temporal": ("temporal", "core"),
        "ontology": ("ontology", "core"),
    }
    graph_profile = os.environ.get("NRS_GRAPH_PROFILE", "full11").strip().lower()
    if graph_profile == "core9":
        for optional in ("temporal", "ontology"):
            definitions.pop(optional, None)

    for graph_type, graph_id in definitions.values():
        if force or not GLOBAL_GRAPH_REGISTRY.contains(graph_type, graph_id):
            GLOBAL_GRAPH_REGISTRY.register(_build_graph(graph_type, graph_id))
        graph = GLOBAL_GRAPH_REGISTRY.get(graph_type, graph_id)
        if graph is not None:
            bundle.graphs[f"{graph_type}:{graph_id}"] = graph

    # Epistemic engine uses a dedicated confidence manager to avoid leakage
    # from the main reasoning confidence model.
    epistemic_graph = bundle.get_graph("epistemic", "core")
    if epistemic_graph is not None:
        bundle.engines["epistemic_engine"] = EpistemicEngine(
            epistemic_graph, GraphConfidenceManager(epistemic_graph),
        )

    # Conversational learner keeps a separate graph for incremental learning.
    learning_graph = bundle.get_graph("learning", "core")
    if learning_graph is not None:
        bundle.engines["learning_engine"] = ConversationalLearner(
            learning_graph, KnowledgeIngestionGate(learning_graph),
        )

    logger.info(
        "Multi-graph bundle installed: %d graphs, %d engines (profile=%s)",
        len(bundle.graphs), len(bundle.engines), graph_profile,
    )
    for key, graph in bundle.graphs.items():
        logger.debug("  %s — %d nodes, %d edges", key, graph.node_count, graph.edge_count)

    return bundle
