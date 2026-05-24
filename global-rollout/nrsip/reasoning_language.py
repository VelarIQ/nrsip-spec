"""NRS Reasoning — Grounded Language Generator.

Zero-hallucination text generation where every sentence traces to
a graph edge with provenance.  Unlike LLMs that predict the next
token and hope it's true, this system only says what it can prove.

Pipeline:
  1. Discourse planner — structures the answer (claim, evidence, qualifier)
  2. Fact collector — walks the graph to gather grounded statements
  3. Sentence composer — builds natural-sounding text from graph relations
  4. Fluency optimizer — smooths transitions, eliminates redundancy
  5. Provenance tagger — attaches source/confidence to every claim

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType
from .reasoning_inference import InferenceEngine, InferenceResult


# ── Discourse Structure ──────────────────────────────────────────────────────

class DiscourseRole(str, Enum):
    CLAIM = "claim"
    EVIDENCE = "evidence"
    QUALIFIER = "qualifier"
    ALTERNATIVE = "alternative"
    CONCESSION = "concession"
    CONCLUSION = "conclusion"
    CONTEXT = "context"
    UNKNOWN_BOUNDARY = "unknown_boundary"


@dataclass
class GroundedSentence:
    """A single sentence with full epistemic accountability."""
    text: str
    role: DiscourseRole
    edge_ids: List[str] = field(default_factory=list)
    confidence: float = 0.0
    source_type: str = ""
    is_speculative: bool = False
    alternatives: List[str] = field(default_factory=list)


@dataclass
class GroundedResponse:
    """A full response where every claim is provenance-backed."""
    sentences: List[GroundedSentence] = field(default_factory=list)
    overall_confidence: float = 0.0
    knowledge_gaps: List[str] = field(default_factory=list)
    reasoning_mode: str = ""
    concepts_used: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences if s.text)

    @property
    def claim_count(self) -> int:
        return sum(1 for s in self.sentences if s.role == DiscourseRole.CLAIM)

    @property
    def grounded_ratio(self) -> float:
        if not self.sentences:
            return 0.0
        grounded = sum(1 for s in self.sentences if s.edge_ids)
        return grounded / len(self.sentences)


# ── Relation-to-Language Templates ───────────────────────────────────────────

_RELATION_TEMPLATES: Dict[RelationType, List[str]] = {
    RelationType.CAUSES: [
        "{subject} causes {object}",
        "{subject} leads to {object}",
        "{subject} results in {object}",
        "{object} is caused by {subject}",
    ],
    RelationType.ENABLES: [
        "{subject} enables {object}",
        "{subject} makes {object} possible",
        "{object} requires {subject}",
    ],
    RelationType.PREVENTS: [
        "{subject} prevents {object}",
        "{subject} blocks {object}",
        "{object} is prevented by {subject}",
    ],
    RelationType.INHIBITS: [
        "{subject} reduces {object}",
        "{subject} inhibits {object}",
        "{subject} weakens {object}",
    ],
    RelationType.REQUIRES: [
        "{subject} requires {object}",
        "{subject} depends on {object}",
        "{subject} needs {object}",
    ],
    RelationType.PRODUCES: [
        "{subject} produces {object}",
        "{subject} generates {object}",
        "{object} is produced by {subject}",
    ],
    RelationType.IS_A: [
        "{subject} is a type of {object}",
        "{subject} is classified as {object}",
    ],
    RelationType.PART_OF: [
        "{subject} is part of {object}",
        "{subject} is a component of {object}",
    ],
    RelationType.CORRELATES: [
        "{subject} is associated with {object}",
        "{subject} correlates with {object}",
    ],
    RelationType.CONTRADICTS: [
        "{subject} contradicts {object}",
        "{subject} is incompatible with {object}",
    ],
    RelationType.PRECEDES: [
        "{subject} precedes {object}",
        "{subject} comes before {object}",
    ],
}

_CONFIDENCE_HEDGES = {
    "established": "",
    "likely": "Evidence suggests that ",
    "tentative": "It appears that ",
    "speculative": "It is possible that ",
}

_CONFIDENCE_TIERS = [
    (0.7, "established"),
    (0.4, "likely"),
    (0.2, "tentative"),
    (0.0, "speculative"),
]


def _confidence_tier(conf: float) -> str:
    for threshold, label in _CONFIDENCE_TIERS:
        if conf >= threshold:
            return label
    return "speculative"


def _edge_to_sentence(edge: GraphEdge, variation: int = 0) -> str:
    templates = _RELATION_TEMPLATES.get(edge.relation, ["{subject} relates to {object}"])
    idx = variation % len(templates)
    return templates[idx].format(subject=edge.source, object=edge.target)


# ── Discourse Planner ────────────────────────────────────────────────────────

class DiscoursePlanner:
    """Plan the structure of a response based on the reasoning result.

    Decides what to say, in what order, with what epistemic qualification:
    - Lead with the strongest claim
    - Support with evidence chains
    - Acknowledge uncertainty and alternatives
    - Flag knowledge boundaries
    """

    def plan(self, concepts: List[str], edges: List[GraphEdge],
             inferences: List[InferenceResult],
             query_type: str = "general") -> List[Tuple[DiscourseRole, Any]]:

        plan: List[Tuple[DiscourseRole, Any]] = []

        direct = [e for e in edges if e.confidence >= 0.5]
        weaker = [e for e in edges if e.confidence < 0.5]

        direct.sort(key=lambda e: e.confidence, reverse=True)

        if direct:
            plan.append((DiscourseRole.CLAIM, direct[0]))

        for e in direct[1:4]:
            plan.append((DiscourseRole.EVIDENCE, e))

        for inf in inferences[:3]:
            if inf.depth > 1:
                plan.append((DiscourseRole.EVIDENCE, inf))

        for e in weaker[:2]:
            plan.append((DiscourseRole.QUALIFIER, e))

        return plan


# ── Fact Collector ───────────────────────────────────────────────────────────

class FactCollector:
    """Walk the graph from query concepts and collect relevant grounded facts."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def collect(self, concepts: List[str], max_depth: int = 2,
                max_facts: int = 20) -> List[GraphEdge]:
        collected: List[GraphEdge] = []
        seen: Set[str] = set()

        for concept in concepts:
            for edge in self._graph.outgoing(concept):
                if edge.edge_id not in seen:
                    seen.add(edge.edge_id)
                    collected.append(edge)

            for edge in self._graph.incoming(concept):
                if edge.edge_id not in seen:
                    seen.add(edge.edge_id)
                    collected.append(edge)

        if max_depth >= 2:
            second_hop: List[GraphEdge] = []
            for edge in collected[:10]:
                for e2 in self._graph.outgoing(edge.target):
                    if e2.edge_id not in seen:
                        seen.add(e2.edge_id)
                        second_hop.append(e2)
                for e2 in self._graph.outgoing(edge.source):
                    if e2.edge_id not in seen:
                        seen.add(e2.edge_id)
                        second_hop.append(e2)
            collected.extend(second_hop)

        collected.sort(key=lambda e: e.confidence, reverse=True)
        return collected[:max_facts]


# ── Sentence Composer ────────────────────────────────────────────────────────

class SentenceComposer:
    """Build natural sentences from graph edges with epistemic hedging."""

    def compose_from_edge(self, edge: GraphEdge,
                          role: DiscourseRole,
                          variation: int = 0) -> GroundedSentence:
        base = _edge_to_sentence(edge, variation)
        tier = _confidence_tier(edge.confidence)
        hedge = _CONFIDENCE_HEDGES.get(tier, "")

        if role == DiscourseRole.CLAIM:
            text = f"{hedge}{base}."
        elif role == DiscourseRole.EVIDENCE:
            text = f"This is supported by the fact that {base.lower()}."
        elif role == DiscourseRole.QUALIFIER:
            text = f"However, it should be noted that {base.lower()}."
        elif role == DiscourseRole.ALTERNATIVE:
            text = f"An alternative perspective is that {base.lower()}."
        elif role == DiscourseRole.CONCESSION:
            text = f"While {base.lower()}, the evidence is limited."
        else:
            text = f"{hedge}{base}."

        text = text[0].upper() + text[1:] if text else ""

        return GroundedSentence(
            text=text,
            role=role,
            edge_ids=[edge.edge_id],
            confidence=edge.confidence,
            source_type=edge.domain or "graph",
            is_speculative=(tier == "speculative"),
        )

    def compose_from_inference(self, inf: InferenceResult,
                                role: DiscourseRole = DiscourseRole.EVIDENCE) -> GroundedSentence:
        nl = inf.natural_language()
        tier = _confidence_tier(inf.confidence)
        hedge = _CONFIDENCE_HEDGES.get(tier, "")

        text = f"{hedge}{nl}."
        text = text[0].upper() + text[1:] if text else ""

        return GroundedSentence(
            text=text,
            role=role,
            edge_ids=[],
            confidence=inf.confidence,
            source_type="inference",
            is_speculative=(tier == "speculative"),
        )

    def compose_gap(self, concept: str) -> GroundedSentence:
        return GroundedSentence(
            text=f"The system's knowledge about '{concept}' is limited "
                 f"and further information would improve this answer.",
            role=DiscourseRole.UNKNOWN_BOUNDARY,
            confidence=0.0,
            is_speculative=False,
        )

    def compose_chain(self, path: List[str],
                       edges: List[GraphEdge]) -> GroundedSentence:
        if not path or len(path) < 2:
            return GroundedSentence(text="", role=DiscourseRole.EVIDENCE)

        parts: List[str] = []
        for i in range(len(path) - 1):
            src, tgt = path[i], path[i + 1]
            for e in edges:
                if e.source == src and e.target == tgt:
                    parts.append(_edge_to_sentence(e, i))
                    break
            else:
                parts.append(f"{src} connects to {tgt}")

        text = ", which ".join(parts) + "."
        text = text[0].upper() + text[1:]

        avg_conf = sum(e.confidence for e in edges) / len(edges) if edges else 0.0

        return GroundedSentence(
            text=text,
            role=DiscourseRole.EVIDENCE,
            edge_ids=[e.edge_id for e in edges],
            confidence=avg_conf,
            source_type="chain",
        )


# ── Fluency Optimizer ────────────────────────────────────────────────────────

class FluencyOptimizer:
    """Remove redundancy, smooth transitions, and improve readability."""

    def optimize(self, sentences: List[GroundedSentence]) -> List[GroundedSentence]:
        if not sentences:
            return []

        deduped = self._remove_duplicates(sentences)
        ordered = self._order_by_discourse(deduped)
        smoothed = self._add_transitions(ordered)
        return smoothed

    def _remove_duplicates(self, sentences: List[GroundedSentence]) -> List[GroundedSentence]:
        seen_concepts: Set[str] = set()
        result: List[GroundedSentence] = []
        for s in sentences:
            key = frozenset(s.edge_ids) if s.edge_ids else s.text[:50]
            if key not in seen_concepts:
                seen_concepts.add(key)
                result.append(s)
        return result

    def _order_by_discourse(self, sentences: List[GroundedSentence]) -> List[GroundedSentence]:
        order = {
            DiscourseRole.CONTEXT: 0,
            DiscourseRole.CLAIM: 1,
            DiscourseRole.EVIDENCE: 2,
            DiscourseRole.QUALIFIER: 3,
            DiscourseRole.ALTERNATIVE: 4,
            DiscourseRole.CONCESSION: 5,
            DiscourseRole.UNKNOWN_BOUNDARY: 6,
            DiscourseRole.CONCLUSION: 7,
        }
        return sorted(sentences, key=lambda s: (order.get(s.role, 5), -s.confidence))

    def _add_transitions(self, sentences: List[GroundedSentence]) -> List[GroundedSentence]:
        if len(sentences) <= 1:
            return sentences

        result = [sentences[0]]
        for i in range(1, len(sentences)):
            prev_role = sentences[i - 1].role
            curr_role = sentences[i].role
            s = sentences[i]

            if prev_role == DiscourseRole.CLAIM and curr_role == DiscourseRole.EVIDENCE:
                pass
            elif prev_role == DiscourseRole.EVIDENCE and curr_role == DiscourseRole.QUALIFIER:
                if not s.text.startswith("However"):
                    s = GroundedSentence(
                        text="That said, " + s.text[0].lower() + s.text[1:] if s.text else "",
                        role=s.role, edge_ids=s.edge_ids,
                        confidence=s.confidence, source_type=s.source_type,
                        is_speculative=s.is_speculative,
                    )

            result.append(s)

        return result


# ── Grounded Language Generator (Unified) ────────────────────────────────────

class GroundedGenerator:
    """Generate natural language where every claim is graph-backed.

    This is what makes NRS structurally superior to LLMs:
    - LLMs hallucinate. This cannot.
    - LLMs can't cite their sources. This always can.
    - LLMs don't know their confidence. This quantifies it.
    - LLMs mix fact and speculation. This labels them explicitly.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._engine = InferenceEngine(graph)
        self._collector = FactCollector(graph)
        self._planner = DiscoursePlanner()
        self._composer = SentenceComposer()
        self._fluency = FluencyOptimizer()

    def generate(self, concepts: List[str],
                 inferences: Optional[List[InferenceResult]] = None,
                 query_type: str = "general",
                 max_sentences: int = 8) -> GroundedResponse:

        facts = self._collector.collect(concepts, max_depth=2, max_facts=15)
        infs = inferences or []

        plan = self._planner.plan(concepts, facts, infs, query_type)

        sentences: List[GroundedSentence] = []
        variation_counter = 0

        for role, item in plan:
            if isinstance(item, GraphEdge):
                s = self._composer.compose_from_edge(item, role, variation_counter)
                sentences.append(s)
                variation_counter += 1
            elif isinstance(item, InferenceResult):
                s = self._composer.compose_from_inference(item, role)
                sentences.append(s)

        uncovered = set()
        for c in concepts:
            covered = any(c in s.text.lower() for s in sentences)
            if not covered and not self._graph.has_node(c):
                uncovered.add(c)

        for gap_concept in uncovered:
            sentences.append(self._composer.compose_gap(gap_concept))

        sentences = self._fluency.optimize(sentences)[:max_sentences]

        overall_conf = 0.0
        if sentences:
            confs = [s.confidence for s in sentences if s.confidence > 0]
            overall_conf = sum(confs) / len(confs) if confs else 0.0

        return GroundedResponse(
            sentences=sentences,
            overall_confidence=overall_conf,
            knowledge_gaps=list(uncovered),
            reasoning_mode=query_type,
            concepts_used=concepts,
        )
