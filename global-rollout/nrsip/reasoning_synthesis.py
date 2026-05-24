"""NRS Reasoning — Multi-Modal Reasoning Synthesizer.

Fuses causal + temporal + quantitative + social + common-sense
reasoning into structured, multi-dimensional answers that no LLM
can produce.

LLMs blend everything into undifferentiated text.  This system
explicitly separates and labels each dimension of its answer:
  - Causal chain (why)
  - Temporal context (when)
  - Quantitative evidence (how much)
  - Social/epistemic context (who thinks what)
  - Common-sense grounding (what everyone knows)
  - Confidence calibration (how sure)

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType
from .reasoning_inference import InferenceEngine, InferenceResult
from .reasoning_temporal import TemporalReasoner, QuantitativeReasoner, TemporalFact, QuantityFact
from .reasoning_social import SocialCognition
from .reasoning_commonsense import DefaultReasoner
from .reasoning_bayesian import GraphConfidenceManager


# ── Multi-Dimensional Answer Components ──────────────────────────────────────

@dataclass
class CausalDimension:
    chains: List[List[str]] = field(default_factory=list)
    root_causes: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)
    confidence: float = 0.0

    def text(self) -> str:
        parts: List[str] = []
        if self.root_causes:
            parts.append(f"Root causes: {', '.join(self.root_causes[:3])}")
        if self.chains:
            for chain in self.chains[:2]:
                parts.append(f"  Chain: {' → '.join(chain)}")
        if self.effects:
            parts.append(f"Effects: {', '.join(self.effects[:3])}")
        return "\n".join(parts) if parts else "No causal information available."


@dataclass
class TemporalDimension:
    facts: List[Dict[str, Any]] = field(default_factory=list)
    timeline: List[Tuple[str, Optional[int]]] = field(default_factory=list)
    is_current: Optional[bool] = None

    def text(self) -> str:
        parts: List[str] = []
        if self.is_current is not None:
            parts.append(f"Currently active: {'yes' if self.is_current else 'no'}")
        if self.timeline:
            tl = [f"{name} ({yr or '?'})" for name, yr in self.timeline[:5]]
            parts.append(f"Timeline: {' → '.join(tl)}")
        for f in self.facts[:3]:
            parts.append(f"{f.get('concept', '')}: {f.get('info', '')}")
        return "\n".join(parts) if parts else "No temporal information available."


@dataclass
class QuantitativeDimension:
    quantities: List[Dict[str, Any]] = field(default_factory=list)
    comparisons: List[str] = field(default_factory=list)

    def text(self) -> str:
        parts: List[str] = []
        for q in self.quantities[:5]:
            parts.append(f"{q.get('concept', '')}: {q.get('value', '')}")
        for c in self.comparisons[:3]:
            parts.append(c)
        return "\n".join(parts) if parts else "No quantitative data available."


@dataclass
class SocialDimension:
    perspectives: Dict[str, str] = field(default_factory=dict)
    consensus: Optional[str] = None
    disagreements: List[str] = field(default_factory=list)

    def text(self) -> str:
        parts: List[str] = []
        if self.consensus:
            parts.append(f"Consensus: {self.consensus}")
        for agent, view in list(self.perspectives.items())[:3]:
            parts.append(f"  {agent}: {view}")
        if self.disagreements:
            parts.append(f"Disagreements: {'; '.join(self.disagreements[:2])}")
        return "\n".join(parts) if parts else "No social context available."


@dataclass
class CommonSenseDimension:
    properties: List[Tuple[str, str]] = field(default_factory=list)
    defaults: List[str] = field(default_factory=list)

    def text(self) -> str:
        parts: List[str] = []
        for concept, prop in self.properties[:5]:
            parts.append(f"  {concept}: {prop}")
        if self.defaults:
            parts.append(f"Background: {'; '.join(self.defaults[:3])}")
        return "\n".join(parts) if parts else ""


@dataclass
class ConfidenceDimension:
    overall: float = 0.0
    per_dimension: Dict[str, float] = field(default_factory=dict)
    weakest_link: str = ""
    strongest_link: str = ""

    def text(self) -> str:
        label = "established" if self.overall >= 0.7 else (
            "likely" if self.overall >= 0.4 else (
                "tentative" if self.overall >= 0.2 else "speculative"))
        parts = [f"Overall confidence: {self.overall:.0%} ({label})"]
        if self.weakest_link:
            parts.append(f"Weakest evidence: {self.weakest_link}")
        if self.strongest_link:
            parts.append(f"Strongest evidence: {self.strongest_link}")
        return "\n".join(parts)


# ── Synthesized Answer ───────────────────────────────────────────────────────

@dataclass
class SynthesizedAnswer:
    """A multi-dimensional answer that explicitly separates each reasoning mode."""
    query: str
    causal: CausalDimension = field(default_factory=CausalDimension)
    temporal: TemporalDimension = field(default_factory=TemporalDimension)
    quantitative: QuantitativeDimension = field(default_factory=QuantitativeDimension)
    social: SocialDimension = field(default_factory=SocialDimension)
    common_sense: CommonSenseDimension = field(default_factory=CommonSenseDimension)
    confidence: ConfidenceDimension = field(default_factory=ConfidenceDimension)

    def full_text(self) -> str:
        sections: List[str] = []

        causal_text = self.causal.text()
        if "No causal" not in causal_text:
            sections.append(f"[CAUSAL]\n{causal_text}")

        temporal_text = self.temporal.text()
        if "No temporal" not in temporal_text:
            sections.append(f"[TEMPORAL]\n{temporal_text}")

        quant_text = self.quantitative.text()
        if "No quantitative" not in quant_text:
            sections.append(f"[QUANTITATIVE]\n{quant_text}")

        social_text = self.social.text()
        if "No social" not in social_text:
            sections.append(f"[SOCIAL]\n{social_text}")

        cs_text = self.common_sense.text()
        if cs_text:
            sections.append(f"[COMMON SENSE]\n{cs_text}")

        sections.append(f"[CONFIDENCE]\n{self.confidence.text()}")

        return "\n\n".join(sections)

    def flat_text(self) -> str:
        """Single-paragraph summary blending all dimensions."""
        parts: List[str] = []

        if self.causal.root_causes:
            parts.append(f"This is primarily caused by {', '.join(self.causal.root_causes[:2])}")
        if self.causal.effects:
            parts.append(f"leading to {', '.join(self.causal.effects[:2])}")
        if self.temporal.is_current is not None:
            status = "ongoing" if self.temporal.is_current else "historical"
            parts.append(f"({status})")
        if self.quantitative.quantities:
            q = self.quantitative.quantities[0]
            parts.append(f"with measured value {q.get('value', '?')}")
        if self.social.consensus:
            parts.append(f"[{self.social.consensus}]")

        label = "established" if self.confidence.overall >= 0.7 else (
            "likely" if self.confidence.overall >= 0.4 else "uncertain")
        parts.append(f"(confidence: {label})")

        return " ".join(parts) + "." if parts else "Insufficient information to synthesize."

    @property
    def dimension_count(self) -> int:
        count = 0
        if self.causal.chains or self.causal.root_causes:
            count += 1
        if self.temporal.facts or self.temporal.timeline:
            count += 1
        if self.quantitative.quantities or self.quantitative.comparisons:
            count += 1
        if self.social.perspectives or self.social.consensus:
            count += 1
        if self.common_sense.properties:
            count += 1
        return count


# ── Multi-Modal Synthesizer ──────────────────────────────────────────────────

class ReasoningSynthesizer:
    """Fuse all reasoning dimensions into a single structured answer.

    This is structurally impossible for LLMs because they cannot:
    1. Separate causal chains from correlations
    2. Attach calibrated confidence to each dimension
    3. Explicitly label what's temporal vs quantitative vs social
    4. Track which dimensions they're missing data for
    """

    def __init__(self, graph: CausalGraph,
                 temporal: Optional[TemporalReasoner] = None,
                 quantitative: Optional[QuantitativeReasoner] = None,
                 social: Optional[SocialCognition] = None,
                 commonsense: Optional[DefaultReasoner] = None,
                 confidence_mgr: Optional[GraphConfidenceManager] = None) -> None:
        self._graph = graph
        self._engine = InferenceEngine(graph)
        self._temporal = temporal or TemporalReasoner()
        self._quantitative = quantitative or QuantitativeReasoner()
        self._social = social or SocialCognition()
        self._commonsense = commonsense
        self._confidence = confidence_mgr

    def synthesize(self, concepts: List[str],
                   user_id: str = "") -> SynthesizedAnswer:
        answer = SynthesizedAnswer(query=" ".join(concepts))

        dim_confidences: Dict[str, float] = {}

        # 1. Causal dimension
        answer.causal = self._build_causal(concepts)
        if answer.causal.chains or answer.causal.root_causes:
            dim_confidences["causal"] = answer.causal.confidence

        # 2. Temporal dimension
        answer.temporal = self._build_temporal(concepts)
        if answer.temporal.facts:
            dim_confidences["temporal"] = 0.7

        # 3. Quantitative dimension
        answer.quantitative = self._build_quantitative(concepts)
        if answer.quantitative.quantities:
            dim_confidences["quantitative"] = 0.7

        # 4. Social dimension
        answer.social = self._build_social(concepts, user_id)
        if answer.social.perspectives:
            dim_confidences["social"] = 0.5

        # 5. Common-sense dimension
        answer.common_sense = self._build_commonsense(concepts)
        if answer.common_sense.properties:
            dim_confidences["common_sense"] = 0.8

        # 6. Confidence dimension
        all_confs = list(dim_confidences.values()) or [0.0]
        answer.confidence = ConfidenceDimension(
            overall=sum(all_confs) / len(all_confs),
            per_dimension=dim_confidences,
            weakest_link=min(dim_confidences, key=dim_confidences.get)
            if dim_confidences else "",
            strongest_link=max(dim_confidences, key=dim_confidences.get)
            if dim_confidences else "",
        )

        return answer

    def _build_causal(self, concepts: List[str]) -> CausalDimension:
        dim = CausalDimension()
        confs: List[float] = []

        for c in concepts[:3]:
            causes = self._graph.incoming(c, RelationType.CAUSES)
            for e in causes:
                dim.root_causes.append(e.source)
                confs.append(e.confidence)

            effects = self._graph.outgoing(c, RelationType.CAUSES)
            for e in effects:
                dim.effects.append(e.target)
                confs.append(e.confidence)

            fwd = self._engine.forward(c, max_results=3)
            for inf in fwd:
                if inf.path and len(inf.path) > 1:
                    dim.chains.append(inf.path)
                    confs.append(inf.confidence)

        dim.confidence = sum(confs) / len(confs) if confs else 0.0
        return dim

    def _build_temporal(self, concepts: List[str]) -> TemporalDimension:
        dim = TemporalDimension()

        for c in concepts[:3]:
            tf = self._temporal.get_fact(c)
            if tf and tf.has_time:
                dim.facts.append({
                    "concept": c,
                    "info": f"{tf.year_start or '?'}–{tf.year_end or 'present'}",
                })
                if dim.is_current is None:
                    dim.is_current = tf.is_current()

        if concepts:
            dim.timeline = self._temporal.timeline(concepts)

        return dim

    def _build_quantitative(self, concepts: List[str]) -> QuantitativeDimension:
        dim = QuantitativeDimension()

        for c in concepts[:3]:
            qs = self._quantitative.get_quantities(c)
            for q in qs[:2]:
                dim.quantities.append({"concept": c, "value": str(q)})

        if len(concepts) >= 2:
            comp = self._quantitative.compare(concepts[0], concepts[1])
            if comp:
                dim.comparisons.append(comp)

        return dim

    def _build_social(self, concepts: List[str],
                      user_id: str) -> SocialDimension:
        dim = SocialDimension()

        for agent_id, agent_model in self._social.beliefs._agents.items():
            for c in concepts:
                belief = agent_model.beliefs.get(c)
                if belief:
                    dim.perspectives[agent_id] = (
                        f"{belief.belief.value} (conf {belief.confidence:.2f})")

        return dim

    def _build_commonsense(self, concepts: List[str]) -> CommonSenseDimension:
        dim = CommonSenseDimension()

        if not self._commonsense:
            return dim

        for c in concepts[:3]:
            props = self._commonsense.what_properties(c)
            for prop, conf, source in props[:3]:
                dim.properties.append((c, f"{prop} ({conf:.2f}, {source})"))

        return dim
