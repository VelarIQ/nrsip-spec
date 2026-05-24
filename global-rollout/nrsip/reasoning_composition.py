"""NRS Reasoning — Compositional Concept Formation.

Combines known concepts into novel ones by finding complementary properties,
shared constraints, and emergent interactions.  Uses the CausalGraph to
predict what happens when two concepts interact.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, GraphNode, RelationType
from .reasoning_inference import InferenceEngine, InferenceResult

logger = logging.getLogger("nrs.reasoning-composition")


@dataclass
class ConceptProfile:
    """Enriched view of a concept extracted from graph context."""
    concept: str
    domain: str
    inputs: List[str]
    outputs: List[str]
    properties: Dict[str, Any]
    causes: List[str]
    caused_by: List[str]
    enables: List[str]
    requires: List[str]
    produces: List[str]
    prevents: List[str]

    @property
    def all_connections(self) -> int:
        return (len(self.causes) + len(self.caused_by) + len(self.enables)
                + len(self.requires) + len(self.produces) + len(self.prevents))


@dataclass
class CompositionMatch:
    """A candidate composition where one concept's outputs feed another's inputs."""
    provider: str
    consumer: str
    shared_channel: str
    match_type: str
    confidence: float


@dataclass
class InteractionPrediction:
    """Predicted interaction between two concepts."""
    concept_a: str
    concept_b: str
    interaction_type: str
    description: str
    confidence: float
    supporting_edges: List[GraphEdge] = field(default_factory=list)


@dataclass
class ComposedConcept:
    """A novel concept formed by composing two or more existing concepts."""
    name: str
    components: List[str]
    composition_type: str
    description: str
    confidence: float
    interactions: List[InteractionPrediction] = field(default_factory=list)
    matches: List[CompositionMatch] = field(default_factory=list)
    is_novel: bool = True
    similar_existing: List[str] = field(default_factory=list)


def _build_profile(graph: CausalGraph, concept: str) -> Optional[ConceptProfile]:
    node = graph.get_node(concept)
    if not node:
        return None

    causes = [e.target for e in graph.outgoing(concept, RelationType.CAUSES)]
    caused_by = [e.source for e in graph.incoming(concept, RelationType.CAUSES)]
    enables = [e.target for e in graph.outgoing(concept, RelationType.ENABLES)]
    requires = [e.target for e in graph.outgoing(concept, RelationType.REQUIRES)]
    produces = [e.target for e in graph.outgoing(concept, RelationType.PRODUCES)]
    prevents = [e.target for e in graph.outgoing(concept, RelationType.PREVENTS)]

    return ConceptProfile(
        concept=node.concept, domain=node.domain,
        inputs=node.inputs, outputs=node.outputs,
        properties=node.properties,
        causes=causes, caused_by=caused_by,
        enables=enables, requires=requires,
        produces=produces, prevents=prevents,
    )


# ── Concept Composer ─────────────────────────────────────────────────────────

class ConceptComposer:
    """Find concept pairs where one's outputs match another's inputs,
    or where causal connections suggest a synergy.

    Three composition strategies:
    1. Output-Input matching (one produces what the other needs)
    2. Shared-cause synergy (both address the same root cause)
    3. Complementary-effect (one enables what the other prevents from failing)
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def find_output_input_matches(self, concept_a: str,
                                   concept_b: str) -> List[CompositionMatch]:
        pa = _build_profile(self._graph, concept_a)
        pb = _build_profile(self._graph, concept_b)
        if not pa or not pb:
            return []

        matches: List[CompositionMatch] = []

        a_out = set(pa.outputs + pa.produces)
        b_in = set(pb.inputs + pb.requires)
        for shared in a_out & b_in:
            matches.append(CompositionMatch(
                provider=concept_a, consumer=concept_b,
                shared_channel=shared, match_type="output_feeds_input",
                confidence=0.7,
            ))

        b_out = set(pb.outputs + pb.produces)
        a_in = set(pa.inputs + pa.requires)
        for shared in b_out & a_in:
            matches.append(CompositionMatch(
                provider=concept_b, consumer=concept_a,
                shared_channel=shared, match_type="output_feeds_input",
                confidence=0.7,
            ))

        a_causes_set = set(pa.causes + pa.enables)
        b_requires_set = set(pb.requires)
        for shared in a_causes_set & b_requires_set:
            matches.append(CompositionMatch(
                provider=concept_a, consumer=concept_b,
                shared_channel=shared, match_type="enables_requirement",
                confidence=0.6,
            ))

        return matches

    def find_causal_synergies(self, concept_a: str,
                               concept_b: str) -> List[CompositionMatch]:
        pa = _build_profile(self._graph, concept_a)
        pb = _build_profile(self._graph, concept_b)
        if not pa or not pb:
            return []

        matches: List[CompositionMatch] = []

        shared_causes = set(pa.caused_by) & set(pb.caused_by)
        for cause in shared_causes:
            matches.append(CompositionMatch(
                provider=concept_a, consumer=concept_b,
                shared_channel=cause, match_type="shared_root_cause",
                confidence=0.5,
            ))

        for target in pa.causes:
            if target in pb.prevents:
                matches.append(CompositionMatch(
                    provider=concept_a, consumer=concept_b,
                    shared_channel=target,
                    match_type="cause_prevented_by_partner",
                    confidence=0.55,
                ))

        return matches

    def compose(self, concept_a: str, concept_b: str) -> Optional[ComposedConcept]:
        oi_matches = self.find_output_input_matches(concept_a, concept_b)
        synergies = self.find_causal_synergies(concept_a, concept_b)
        all_matches = oi_matches + synergies

        if not all_matches:
            return None

        best_type = "synergy"
        if oi_matches:
            best_type = "pipeline" if len(oi_matches) > 1 else "enablement"

        avg_conf = sum(m.confidence for m in all_matches) / len(all_matches)
        name = f"{concept_a} + {concept_b}"

        desc_parts = []
        for m in all_matches:
            if m.match_type == "output_feeds_input":
                desc_parts.append(
                    f"{m.provider} provides {m.shared_channel} "
                    f"which {m.consumer} requires"
                )
            elif m.match_type == "enables_requirement":
                desc_parts.append(
                    f"{m.provider} enables {m.shared_channel} "
                    f"needed by {m.consumer}"
                )
            elif m.match_type == "shared_root_cause":
                desc_parts.append(
                    f"both share root cause: {m.shared_channel}"
                )
            elif m.match_type == "cause_prevented_by_partner":
                desc_parts.append(
                    f"{m.provider} causes {m.shared_channel} "
                    f"but {m.consumer} can prevent it"
                )

        return ComposedConcept(
            name=name, components=[concept_a, concept_b],
            composition_type=best_type,
            description="; ".join(desc_parts),
            confidence=avg_conf,
            matches=all_matches,
        )


# ── Interaction Predictor ────────────────────────────────────────────────────

class InteractionPredictor:
    """Predict what happens when two concepts interact by examining shared
    causal neighborhoods in the graph."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._engine = InferenceEngine(graph, max_depth=3, min_confidence=0.1)

    def predict(self, concept_a: str, concept_b: str) -> List[InteractionPrediction]:
        predictions: List[InteractionPrediction] = []

        effects_a = {r.conclusion for r in self._engine.forward(concept_a, 20)}
        effects_b = {r.conclusion for r in self._engine.forward(concept_b, 20)}

        shared = effects_a & effects_b
        for effect in shared:
            predictions.append(InteractionPrediction(
                concept_a=concept_a, concept_b=concept_b,
                interaction_type="amplification",
                description=f"Both {concept_a} and {concept_b} lead to {effect}; "
                            f"combining them may amplify this effect.",
                confidence=0.6,
            ))

        a_prevents = {e.target for e in self._graph.outgoing(concept_a, RelationType.PREVENTS)}
        b_prevents = {e.target for e in self._graph.outgoing(concept_b, RelationType.PREVENTS)}

        a_blocked = effects_a & b_prevents
        for blocked in a_blocked:
            predictions.append(InteractionPrediction(
                concept_a=concept_a, concept_b=concept_b,
                interaction_type="counteraction",
                description=f"{concept_a} causes {blocked} but {concept_b} "
                            f"prevents it; the effect may be neutralized.",
                confidence=0.55,
            ))

        b_blocked = effects_b & a_prevents
        for blocked in b_blocked:
            predictions.append(InteractionPrediction(
                concept_a=concept_b, concept_b=concept_a,
                interaction_type="counteraction",
                description=f"{concept_b} causes {blocked} but {concept_a} "
                            f"prevents it; the effect may be neutralized.",
                confidence=0.55,
            ))

        only_a = effects_a - effects_b - shared
        only_b = effects_b - effects_a - shared
        if only_a and only_b:
            predictions.append(InteractionPrediction(
                concept_a=concept_a, concept_b=concept_b,
                interaction_type="complementary",
                description=f"Unique contributions: {concept_a} brings "
                            f"{', '.join(list(only_a)[:3])}; {concept_b} brings "
                            f"{', '.join(list(only_b)[:3])}.",
                confidence=0.5,
            ))

        return predictions


# ── Novelty Detector ─────────────────────────────────────────────────────────

class NoveltyDetector:
    """Check whether a composed concept already exists in the knowledge base
    or is genuinely new."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def check_novelty(self, composed: ComposedConcept) -> ComposedConcept:
        component_set = set(c.lower().strip() for c in composed.components)
        existing_similar: List[str] = []

        for node in self._graph.all_nodes():
            nid = node.node_id
            node_words = set(nid.split())
            for comp in component_set:
                comp_words = set(comp.split())
                overlap = node_words & comp_words
                if len(overlap) >= 2:
                    existing_similar.append(nid)
                    break

        neighbors_a = self._graph.neighbors(composed.components[0])
        neighbors_b = (self._graph.neighbors(composed.components[1])
                       if len(composed.components) > 1 else set())
        shared_neighbors = neighbors_a & neighbors_b
        for n in shared_neighbors:
            if n not in component_set:
                existing_similar.append(n)

        composed.similar_existing = list(set(existing_similar))[:10]
        composed.is_novel = len(existing_similar) == 0
        return composed
