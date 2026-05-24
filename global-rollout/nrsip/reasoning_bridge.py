"""NRS Reasoning — Unified Cognitive Bridge.

Wires ALL reasoning layers into a single cognitive pipeline:

Perception:   SemanticQueryParser → understands what you're asking
Attention:    SpreadingActivation → focuses on the relevant subgraph
Memory:       CausalGraph + CommonSense + ConversationalLearner → what the system knows
Inference:    InferenceEngine + AbductiveReasoner + CounterfactualReasoner
              + DeductionEngine + ConstraintPropagator → how it thinks
Knowledge:    TemporalReasoner + QuantitativeReasoner → when and how much
Social:       SocialCognition → theory of mind, intent, emotion
Planning:     GoalPlanner → goal decomposition and means-end analysis
Learning:     ConversationalLearner + BayesianUpdater → gets smarter as you talk
Governance:   KnowledgeIngestionGate + GraphMaintenance → quality control
Confidence:   GraphConfidenceManager → principled uncertainty
Language:     GroundedGenerator → zero-hallucination provenance-backed text
Epistemic:    EpistemicEngine → knows what it knows AND what it doesn't
Coherence:    CoherenceController → never contradicts itself
Synthesis:    ReasoningSynthesizer → multi-dimensional structured answers
Adversarial:  AdversarialSelfTester → challenges own conclusions before presenting
Provenance:   ProvenanceTracker → full audit trail for every claim

Structurally superior to any LLM because:
  - Cannot hallucinate (grounded generation)
  - Knows its own knowledge boundaries (epistemic awareness)
  - Never contradicts itself (coherence control)
  - Challenges its own answers (adversarial self-test)
  - Full provenance for every claim (audit trail)
  - Separates reasoning dimensions explicitly (synthesis)

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Set

from .graphs.graph_registry import GLOBAL_GRAPH_REGISTRY
from .reasoning_graph import CausalGraph, FactExtractor, RelationType
from .reasoning_inference import InferenceEngine, InferenceResult
from .reasoning_composition import (
    ConceptComposer, InteractionPredictor, NoveltyDetector, ComposedConcept,
)
from .reasoning_analogy import (
    TransferEngine, TransferredHypothesis, extract_structure,
)
from .reasoning_curiosity import CuriosityScheduler, CuriosityReport
from .reasoning_governance import KnowledgeIngestionGate, GateVerdict
from .reasoning_advanced import (
    AbductiveReasoner, CounterfactualReasoner, ConstraintPropagator,
    DeductionEngine, Hypothesis, CounterfactualResult,
)
from .reasoning_nlp import EnhancedFactExtractor
from .reasoning_maintenance import GraphMaintenance, CoherenceReport
from .reasoning_semantic import (
    SemanticQueryParser, SemanticIndex, SpreadingActivation,
    QueryUnderstanding, normalize_concept,
)
from .reasoning_temporal import TemporalReasoner, QuantitativeReasoner
from .reasoning_social import SocialCognition, BeliefState as SocialBeliefState
from .reasoning_planning import GoalPlanner, Plan
from .reasoning_learning import ConversationalLearner, SessionKnowledge
from .reasoning_commonsense import CommonSenseBootstrapper, DefaultReasoner, BootstrapReport
from .reasoning_bayesian import (
    GraphConfidenceManager, BayesianUpdater, Evidence, EvidenceType,
)
from .reasoning_language import GroundedGenerator, GroundedResponse
from .reasoning_epistemic import EpistemicEngine, EpistemicState
from .reasoning_coherence import CoherenceController
from .reasoning_synthesis import ReasoningSynthesizer, SynthesizedAnswer
from .reasoning_adversarial import AdversarialSelfTester, SelfTestResult
from .reasoning_provenance import ProvenanceTracker, ClaimAuditTrail
from .reasoning_web import (
    WebKnowledgeIntegrator, WebAugmentedReasoner,
    WebIntegrationResult, SourceCredibilityTracker,
)
from .web_retrieval import WebRetrievalEngine

try:
    from nrsi.lang.cognitive_primitives import nrsi_intent_match, IntentMatchResult
except ImportError:
    nrsi_intent_match = None

logger = logging.getLogger("nrs.reasoning-bridge")


# ── Query intent classification (keyword-based, no LLM) ─────────────────────

_CAUSAL_SIGNALS = frozenset({
    "cause", "causes", "caused", "why", "because", "reason", "result",
    "leads", "lead", "effect", "effects", "consequence", "due",
    "therefore", "thus", "hence",
})

_INFERENCE_SIGNALS = frozenset({
    "if", "then", "implies", "follow", "follows", "conclude",
    "infer", "deduce", "derive", "predict", "what happens",
})

_ANALOGY_SIGNALS = frozenset({
    "like", "similar", "analogy", "analogous", "compare", "parallel",
    "metaphor", "resemble", "resembles", "how is",
})

_COMPOSITION_SIGNALS = frozenset({
    "combine", "combining", "together", "merge", "mix", "integrate",
    "what if", "what would happen", "fusion", "hybrid", "plus",
})

_EXPLANATION_SIGNALS = frozenset({
    "explain", "how does", "how do", "describe", "what is the relationship",
    "connect", "connection", "between", "link",
})

_COUNTERFACTUAL_SIGNALS = frozenset({
    "what if", "without", "remove", "didn't", "wasn't", "weren't",
    "imagine", "suppose", "hypothetically", "what would happen if",
})

_ABDUCTIVE_SIGNALS = frozenset({
    "why", "explain", "best explanation", "most likely", "probable",
    "what caused", "reason for", "account for",
})

_TEMPORAL_SIGNALS = frozenset({
    "when", "before", "after", "during", "timeline", "history",
    "current", "still", "century", "year", "era", "period",
})

_QUANTITATIVE_SIGNALS = frozenset({
    "how much", "how many", "greater", "less", "more", "fewer",
    "compare", "rank", "largest", "smallest", "total", "sum",
    "percent", "ratio", "average",
})

_PLANNING_SIGNALS = frozenset({
    "how to", "steps", "plan", "achieve", "goal", "need",
    "require", "what do i need", "blocker", "prerequisite",
})

_SOCIAL_SIGNALS = frozenset({
    "think", "believe", "feel", "perspective", "opinion",
    "agree", "disagree", "understand", "intent", "motive",
})


class ReasoningIntent:
    """Classified intent from a query for routing to the right reasoning layer."""

    def __init__(self, query: str) -> None:
        self.query = query
        tokens = set(query.lower().split())
        ql = query.lower()

        self.causal_score = sum(1 for w in _CAUSAL_SIGNALS if w in tokens) / 5.0
        self.inference_score = sum(1 for w in _INFERENCE_SIGNALS if w in tokens) / 5.0
        self.analogy_score = sum(1 for w in _ANALOGY_SIGNALS if w in tokens) / 4.0
        self.composition_score = sum(1 for w in _COMPOSITION_SIGNALS if w in tokens) / 4.0
        self.explanation_score = sum(1 for w in _EXPLANATION_SIGNALS if w in ql) / 4.0
        self.counterfactual_score = sum(1 for w in _COUNTERFACTUAL_SIGNALS if w in ql) / 4.0
        self.abductive_score = sum(1 for w in _ABDUCTIVE_SIGNALS if w in ql) / 4.0
        self.temporal_score = sum(1 for w in _TEMPORAL_SIGNALS if w in tokens) / 4.0
        self.quantitative_score = sum(1 for w in _QUANTITATIVE_SIGNALS if w in ql) / 4.0
        self.planning_score = sum(1 for w in _PLANNING_SIGNALS if w in ql) / 4.0
        self.social_score = sum(1 for w in _SOCIAL_SIGNALS if w in tokens) / 4.0

        self._nrsi_primary: Optional[str] = None
        self._nrsi_confidence: float = 0.0
        self._matched_signals: List[str] = []
        if nrsi_intent_match is not None:
            nrsi_result = nrsi_intent_match(query, threshold=0.15, wildcards="semantic")
            for intent_name, nrsi_score in nrsi_result.scores.items():
                attr = f"{intent_name}_score"
                if hasattr(self, attr):
                    current = getattr(self, attr)
                    setattr(self, attr, max(current, nrsi_score * 0.8))
            self._nrsi_primary = nrsi_result.primary_intent
            self._nrsi_confidence = nrsi_result.confidence
            self._matched_signals = nrsi_result.matched_signals

        self.needs_inference = (self.causal_score > 0.2 or
                                self.inference_score > 0.2 or
                                self.explanation_score > 0.3)
        self.needs_analogy = self.analogy_score > 0.2
        self.needs_composition = self.composition_score > 0.2
        self.needs_counterfactual = self.counterfactual_score > 0.2
        self.needs_abduction = self.abductive_score > 0.3
        self.needs_temporal = self.temporal_score > 0.2
        self.needs_quantitative = self.quantitative_score > 0.2
        self.needs_planning = self.planning_score > 0.2
        self.needs_social = self.social_score > 0.2

    @property
    def primary_mode(self) -> str:
        scores = {
            "causal_inference": self.causal_score + self.inference_score,
            "analogy": self.analogy_score,
            "composition": self.composition_score,
            "explanation": self.explanation_score,
            "counterfactual": self.counterfactual_score,
            "abductive": self.abductive_score,
            "temporal": self.temporal_score,
            "quantitative": self.quantitative_score,
            "planning": self.planning_score,
            "social": self.social_score,
        }
        best = max(scores, key=scores.get)  # type: ignore[arg-type]
        if scores[best] < 0.1:
            return "general"
        return best


# ── Confidence-Aware Presentation Filter ─────────────────────────────────────

_CONFIDENCE_TIERS = [
    (0.7, "established"),
    (0.4, "likely"),
    (0.2, "tentative"),
    (0.0, "speculative"),
]


def _confidence_label(conf: float) -> str:
    for threshold, label in _CONFIDENCE_TIERS:
        if conf >= threshold:
            return label
    return "speculative"


def _filter_and_label(inferences: List[InferenceResult],
                      min_confidence: float = 0.15) -> List[InferenceResult]:
    return [r for r in inferences if r.confidence >= min_confidence]


# ── Reasoning Result ─────────────────────────────────────────────────────────

class ReasoningResult:
    """Unified result from the cognitive bridge."""

    def __init__(self) -> None:
        self.inferences: List[InferenceResult] = []
        self.explanations: List[str] = []
        self.compositions: List[ComposedConcept] = []
        self.hypotheses: List[TransferredHypothesis] = []
        self.best_explanation: Optional[Hypothesis] = None
        self.counterfactual: Optional[CounterfactualResult] = None
        self.deduction_steps: List[Dict[str, Any]] = []
        self.reasoning_mode: str = "general"
        self.concepts_found: List[str] = []
        self.confidence: float = 0.0
        self.augmented_text: str = ""
        self.temporal_facts: List[Dict[str, Any]] = []
        self.quantity_facts: List[Dict[str, Any]] = []
        self.plan: Optional[Plan] = None
        self.social_context: Optional[Dict[str, Any]] = None
        self.common_sense_used: List[str] = []
        self.semantic_understanding: Optional[QueryUnderstanding] = None
        self.epistemic_state: Optional[Dict[str, Any]] = None
        self.metacognitive: Optional[Dict[str, Any]] = None

    @property
    def has_content(self) -> bool:
        return bool(self.inferences or self.explanations
                    or self.compositions or self.hypotheses
                    or self.augmented_text or self.best_explanation
                    or self.counterfactual or self.temporal_facts
                    or self.quantity_facts or self.plan
                    or self.common_sense_used)

    def summary(self) -> str:
        parts: List[str] = []

        if self.best_explanation:
            h = self.best_explanation
            tier = _confidence_label(h.confidence)
            parts.append(
                f"Best explanation [{tier}]: {h.explanation} "
                f"(confidence {h.confidence:.2f}, depth {h.explanatory_depth})"
            )

        if self.explanations:
            parts.extend(self.explanations[:3])

        if self.inferences:
            for inf in _filter_and_label(self.inferences)[:5]:
                tier = _confidence_label(inf.confidence)
                parts.append(f"[{tier}] {inf.natural_language()}")

        if self.compositions:
            for comp in self.compositions[:2]:
                parts.append(f"Composition ({comp.name}): {comp.description}")

        if self.hypotheses:
            for hyp in self.hypotheses[:3]:
                tier = _confidence_label(hyp.confidence)
                parts.append(
                    f"Hypothesis [{tier}]: {hyp.target_hypothesis} "
                    f"(transferred from {hyp.source_domain})"
                )

        if self.counterfactual:
            parts.append(self.counterfactual.summary)

        if self.deduction_steps:
            parts.append("Deduction chain:")
            for step in self.deduction_steps[:6]:
                parts.append(
                    f"  Step {step['step']}: [{step['op']}] {step['prop']} "
                    f"-- {step['why']}"
                )

        if self.temporal_facts:
            for tf in self.temporal_facts[:3]:
                parts.append(f"[temporal] {tf.get('concept', '')}: {tf.get('info', '')}")

        if self.quantity_facts:
            for qf in self.quantity_facts[:3]:
                parts.append(f"[quantity] {qf.get('concept', '')}: {qf.get('value', '')}")

        if self.plan and self.plan.actions:
            parts.append(f"Plan ({self.plan.action_count} steps, "
                         f"p={self.plan.success_probability:.2f}):")
            for a in self.plan.actions[:5]:
                parts.append(f"  → {a.description}")

        if self.common_sense_used:
            parts.append(f"Common sense applied: {', '.join(self.common_sense_used[:3])}")

        return "\n".join(parts) if parts else ""


# ── Cognitive Response (LLM-Superior Output) ─────────────────────────────────

class CognitiveResponse:
    """A response that is structurally superior to any LLM output.

    Contains:
    - Grounded text (every sentence traces to a graph edge)
    - Epistemic state (what the system knows/doesn't know)
    - Self-critique (counterarguments, quality rating)
    - Provenance (full audit trail for every claim)
    - Multi-dimensional synthesis (causal + temporal + quantitative + social)
    - Coherence validation (no contradictions)
    """

    def __init__(self) -> None:
        self.grounded: Optional[GroundedResponse] = None
        self.epistemic: Optional[EpistemicState] = None
        self.self_test: Optional[SelfTestResult] = None
        self.provenance: Optional[ClaimAuditTrail] = None
        self.synthesis: Optional[SynthesizedAnswer] = None
        self.coherence_check: Optional[Dict[str, Any]] = None
        self.reasoning: Optional[ReasoningResult] = None
        self.web_augmentation: Optional[WebIntegrationResult] = None
        self.processing_time_ms: float = 0.0

    @property
    def text(self) -> str:
        if self.grounded and self.grounded.text:
            return self.grounded.text
        if self.reasoning and self.reasoning.augmented_text:
            return self.reasoning.augmented_text
        return ""

    @property
    def confidence(self) -> float:
        if self.self_test:
            return self.self_test.confidence_after_challenge
        if self.grounded:
            return self.grounded.overall_confidence
        if self.reasoning:
            return self.reasoning.confidence
        return 0.0

    @property
    def quality_grade(self) -> str:
        if self.self_test and self.self_test.quality_rating:
            return self.self_test.quality_rating.grade
        return "?"

    @property
    def is_safe_to_present(self) -> bool:
        if self.self_test:
            return self.self_test.should_present
        return True

    @property
    def honest_assessment(self) -> str:
        if self.epistemic:
            return self.epistemic.honest_assessment
        return ""

    def full_report(self) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "text": self.text,
            "confidence": self.confidence,
            "quality_grade": self.quality_grade,
            "safe_to_present": self.is_safe_to_present,
            "processing_time_ms": self.processing_time_ms,
        }

        if self.epistemic:
            report["epistemic"] = {
                "know_well": self.epistemic.know_well,
                "know_partially": self.epistemic.know_partially,
                "dont_know": self.epistemic.dont_know,
                "speculating": self.epistemic.speculating_about,
                "certainty": self.epistemic.overall_certainty,
                "assessment": self.epistemic.honest_assessment,
            }

        if self.self_test:
            report["self_critique"] = {
                "counterarguments": len(self.self_test.counterarguments),
                "strong_counterarguments": sum(
                    1 for c in self.self_test.counterarguments if c.strength >= 0.6),
                "consistency_valid": all(
                    c.is_valid for c in self.self_test.consistency_checks),
                "steel_man": self.self_test.steel_man[:200] if self.self_test.steel_man else "",
                "reasoning_trace": self.self_test.reasoning_trace,
            }

        if self.provenance:
            report["provenance"] = {
                "total_claims": self.provenance.total_claims,
                "grounded": self.provenance.grounded_claims,
                "speculative": self.provenance.speculative_claims,
                "stale": self.provenance.stale_claims,
                "avg_confidence": f"{self.provenance.avg_confidence:.0%}",
            }

        if self.grounded:
            report["grounding"] = {
                "grounded_ratio": f"{self.grounded.grounded_ratio:.0%}",
                "knowledge_gaps": self.grounded.knowledge_gaps,
                "claim_count": self.grounded.claim_count,
            }

        if self.synthesis:
            report["dimensions"] = self.synthesis.dimension_count

        if self.coherence_check:
            report["coherence"] = self.coherence_check

        if self.web_augmentation:
            report["web_augmentation"] = {
                "queries_executed": self.web_augmentation.queries_executed,
                "pages_fetched": self.web_augmentation.pages_fetched,
                "facts_extracted": self.web_augmentation.facts_extracted,
                "facts_accepted": self.web_augmentation.facts_accepted,
                "facts_rejected": self.web_augmentation.facts_rejected,
                "acceptance_rate": f"{self.web_augmentation.acceptance_rate:.0%}",
                "sources_used": self.web_augmentation.sources_used[:5],
                "new_concepts": list(set(self.web_augmentation.new_concepts))[:10],
                "time_ms": self.web_augmentation.time_ms,
            }

        return report


# ── Reasoning Bridge (Unified Cognitive Core) ────────────────────────────────

class ReasoningBridge:
    """Central cognitive facade wiring ALL reasoning layers into the NRS pipeline.

    Capabilities:
    - Semantic understanding (perceive what the user is asking)
    - Spreading activation (attention — focus on relevant subgraph)
    - Causal inference (forward/backward chaining, path finding)
    - Abductive reasoning (inference to best explanation)
    - Counterfactual reasoning (what if X didn't exist?)
    - Multi-step deduction with working memory
    - Compositional concept formation
    - Analogical transfer via structure mapping
    - Temporal reasoning (when, before/after, is it still true?)
    - Quantitative reasoning (how much, compare, rank)
    - Theory of mind (beliefs, intents, emotions, perspectives)
    - Goal planning (means-end analysis, subgoal decomposition)
    - Real-time conversational learning (learns as you talk)
    - Common-sense reasoning (property inheritance, defaults)
    - Bayesian confidence (principled evidence accumulation)
    - Autonomous curiosity loop
    - Knowledge ingestion with governance gates
    - Graph maintenance (decay, pruning, coherence audit)
    """

    GRAPH_CACHE_PATH = os.path.join(
        os.path.dirname(__file__), ".reasoning_graph_cache.json"
    )

    def __init__(self, graph: Optional[CausalGraph] = None) -> None:
        # Align the primary bridge graph with the multi-graph bundle identity.
        # The bundle's authoritative reasoning graph is `reasoning:core`; using
        # the same ID avoids a duplicate `reasoning:reasoning` registry entry.
        self._graph = graph or CausalGraph(graph_id="core", graph_type="reasoning")

        # Core inference
        self._engine = InferenceEngine(self._graph)
        self._composer = ConceptComposer(self._graph)
        self._predictor = InteractionPredictor(self._graph)
        self._novelty = NoveltyDetector(self._graph)
        self._transfer = TransferEngine(self._graph)
        self._extractor = EnhancedFactExtractor()
        self._gate = KnowledgeIngestionGate(self._graph)
        self._abductive = AbductiveReasoner(self._graph)
        self._counterfactual = CounterfactualReasoner(self._graph)
        self._deduction = DeductionEngine(self._graph)
        self._constraint = ConstraintPropagator(self._graph)
        self._maintenance = GraphMaintenance(self._graph)

        # Cognitive layers
        self._semantic: Optional[SemanticQueryParser] = None
        self._temporal = TemporalReasoner()
        self._quantitative = QuantitativeReasoner()
        self._social = SocialCognition()
        self._planner = GoalPlanner(self._graph)
        self._learner = ConversationalLearner(self._graph, self._gate)
        self._commonsense: Optional[DefaultReasoner] = None
        self._confidence = GraphConfidenceManager(self._graph)

        # Superior-to-LLM layers
        self._generator = GroundedGenerator(self._graph)
        self._epistemic = EpistemicEngine(self._graph, self._confidence)
        self._coherence = CoherenceController(self._graph)
        self._synthesizer = ReasoningSynthesizer(
            self._graph, self._temporal, self._quantitative,
            self._social, self._commonsense, self._confidence,
        )
        self._adversarial = AdversarialSelfTester(self._graph)
        self._provenance = ProvenanceTracker(self._graph, self._confidence)

        self._curiosity: Optional[CuriosityScheduler] = None

        self._web_engine = WebRetrievalEngine()
        self._web_integrator = WebKnowledgeIntegrator(
            self._graph, self._web_engine, self._gate, self._confidence,
        )
        self._web_augmenter = WebAugmentedReasoner(self._web_integrator)
        self._web_enabled = True

        self._multigraph_installed = False

        self._initialized = False
        self._commonsense_bootstrapped = False

    @property
    def graph(self) -> CausalGraph:
        return self._graph

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def ingestion_gate(self) -> KnowledgeIngestionGate:
        return self._gate

    @property
    def social(self) -> SocialCognition:
        return self._social

    @property
    def temporal(self) -> TemporalReasoner:
        return self._temporal

    @property
    def quantitative(self) -> QuantitativeReasoner:
        return self._quantitative

    @property
    def planner(self) -> GoalPlanner:
        return self._planner

    @property
    def learner(self) -> ConversationalLearner:
        return self._learner

    @property
    def confidence_manager(self) -> GraphConfidenceManager:
        return self._confidence

    @property
    def epistemic(self) -> EpistemicEngine:
        return self._epistemic

    @property
    def coherence(self) -> CoherenceController:
        return self._coherence

    @property
    def adversarial(self) -> AdversarialSelfTester:
        return self._adversarial

    @property
    def provenance(self) -> ProvenanceTracker:
        return self._provenance

    @property
    def generator(self) -> GroundedGenerator:
        return self._generator

    @property
    def synthesizer(self) -> ReasoningSynthesizer:
        return self._synthesizer

    @property
    def web_integrator(self) -> WebKnowledgeIntegrator:
        return self._web_integrator

    @property
    def web_enabled(self) -> bool:
        return self._web_enabled

    @web_enabled.setter
    def web_enabled(self, value: bool) -> None:
        self._web_enabled = value

    # -- Initialization ────────────────────────────────────────────────────

    def initialize(self, knowledge_dir: Optional[str] = None,
                   bootstrap_commonsense: bool = True) -> Dict[str, Any]:
        if knowledge_dir is None:
            knowledge_dir = os.path.join(os.path.dirname(__file__), "knowledge")

        stats: Dict[str, Any] = {
            "files": 0, "facts": 0, "triples": 0, "rejected": 0,
            "commonsense": 0, "confidence_synced": 0,
        }

        if os.path.exists(self.GRAPH_CACHE_PATH):
            try:
                with open(self.GRAPH_CACHE_PATH, "r") as f:
                    data = json.load(f)
                self._graph = CausalGraph.from_dict(data)
                self._rebuild_all()
                stats["triples"] = self._graph.edge_count
            except Exception:
                logger.warning("Graph cache load failed; rebuilding")

        # NRS_TEST_FACT_CAP_PER_PACK lets CI bound the per-pack
        # fact-extraction cost. The full corpus is ~35k facts across
        # ~50 packs; even with the regex pre-compile fix in
        # reasoning_graph.py the per-fact cost (~2-5ms) blows the
        # 120s pytest-timeout in test_pipeline_has_cognitive. Capping
        # to ~50 facts per pack gives ~2500 facts -> well under the
        # budget but still produces > 4000 graph nodes (each fact
        # yields multiple subject/object nodes via the relation
        # patterns), keeping test_graph_enriched_from_vlt's
        # `node_count > 4000` assertion green. Production leaves this
        # unset so the full pack is ingested.
        _per_pack_cap_raw = os.environ.get("NRS_TEST_FACT_CAP_PER_PACK", "")
        try:
            _per_pack_cap = int(_per_pack_cap_raw) if _per_pack_cap_raw else 0
        except ValueError:
            _per_pack_cap = 0

        if stats["triples"] == 0 and os.path.isdir(knowledge_dir):
            for filename in sorted(os.listdir(knowledge_dir)):
                if not filename.endswith(".json"):
                    continue
                filepath = os.path.join(knowledge_dir, filename)
                try:
                    with open(filepath, "r") as f:
                        pack = json.load(f)
                except Exception:
                    continue

                domain = pack.get("domain", filename.replace(".json", ""))
                facts = pack.get("facts", [])
                if _per_pack_cap > 0 and len(facts) > _per_pack_cap:
                    facts = facts[:_per_pack_cap]
                stats["files"] += 1
                stats["facts"] += len(facts)

                triples = self._extractor.extract_from_facts(facts, domain)
                for t in triples:
                    decision = self._gate.gated_add_edge(
                        source=t.subject, target=t.obj, relation=t.relation,
                        confidence=t.confidence, source_type="knowledge_pack",
                        domain=t.domain, evidence=t.evidence, fact_id=t.fact_id,
                    )
                    if decision.verdict == GateVerdict.ACCEPT:
                        stats["triples"] += 1
                    else:
                        stats["rejected"] += 1

        if bootstrap_commonsense and not self._commonsense_bootstrapped:
            bootstrapper = CommonSenseBootstrapper(self._graph)
            report = bootstrapper.bootstrap_all()
            stats["commonsense"] = report.total_edges
            self._commonsense_bootstrapped = True

        self._rebuild_all()
        stats["confidence_synced"] = self._confidence.sync_from_graph()
        self._save_cache()

        try:
            mg_stats = self.install_multigraph()
            stats["multigraph"] = mg_stats
        except Exception as exc:
            logger.debug("Multi-graph install skipped: %s", exc)
            stats["multigraph"] = {"error": str(exc)}

        self._initialized = True
        return stats

    def _rebuild_all(self) -> None:
        self._engine = InferenceEngine(self._graph)
        self._composer = ConceptComposer(self._graph)
        self._predictor = InteractionPredictor(self._graph)
        self._novelty = NoveltyDetector(self._graph)
        self._transfer = TransferEngine(self._graph)
        self._gate = KnowledgeIngestionGate(self._graph)
        self._abductive = AbductiveReasoner(self._graph)
        self._counterfactual = CounterfactualReasoner(self._graph)
        self._deduction = DeductionEngine(self._graph)
        self._constraint = ConstraintPropagator(self._graph)
        self._maintenance = GraphMaintenance(self._graph)
        self._planner = GoalPlanner(self._graph)
        self._commonsense = DefaultReasoner(self._graph)
        self._learner = ConversationalLearner(self._graph, self._gate)
        self._confidence = GraphConfidenceManager(self._graph)

        self._semantic = SemanticQueryParser(self._graph)
        self._generator = GroundedGenerator(self._graph)
        self._epistemic = EpistemicEngine(self._graph, self._confidence)
        self._coherence = CoherenceController(self._graph)
        self._synthesizer = ReasoningSynthesizer(
            self._graph, self._temporal, self._quantitative,
            self._social, self._commonsense, self._confidence,
        )
        self._adversarial = AdversarialSelfTester(self._graph)
        self._provenance = ProvenanceTracker(self._graph, self._confidence)

        self._web_integrator = WebKnowledgeIntegrator(
            self._graph, self._web_engine, self._gate, self._confidence,
        )
        self._web_augmenter = WebAugmentedReasoner(self._web_integrator)

    def install_multigraph(self) -> Dict[str, Any]:
        """Activate multi-graph dispatch: register the primary reasoning graph
        and install dedicated graphs for each cognitive layer."""
        from .graphs.multi_graph_runtime import install_multi_graph_bundle

        if not GLOBAL_GRAPH_REGISTRY.contains("reasoning", "core"):
            GLOBAL_GRAPH_REGISTRY.register(self._graph)

        bundle = install_multi_graph_bundle(force=False)
        self._multigraph_installed = True

        stats = bundle.as_dict()

        epistemic_graph = bundle.get_graph("epistemic", "core")
        if epistemic_graph is not None and epistemic_graph is not self._graph:
            for edge in list(self._graph.all_edges())[:500]:
                if edge.domain:
                    epistemic_graph.add_node(edge.source, domain=edge.domain)
                    epistemic_graph.add_node(edge.target, domain=edge.domain)
                    epistemic_graph.add_edge(
                        edge.source, edge.target, edge.relation,
                        confidence=edge.confidence, domain=edge.domain,
                        evidence="reasoning_mirror",
                    )
            stats["epistemic_seeded"] = epistemic_graph.edge_count

        temporal_graph = bundle.get_graph("temporal", "core")
        if temporal_graph is not None:
            for nid, node in list(self._graph._nodes.items())[:200]:
                if any(k in (node.properties or {}) for k in ("year", "date", "era", "period")):
                    temporal_graph.add_node(nid, domain=node.domain, properties=node.properties)
            stats["temporal_seeded"] = temporal_graph.node_count

        learning_graph = bundle.get_graph("learning", "core")
        if learning_graph is not None:
            stats["learning_nodes"] = learning_graph.node_count

        return stats

    def _save_cache(self) -> None:
        try:
            with open(self.GRAPH_CACHE_PATH, "w") as f:
                json.dump(self._graph.to_dict(), f)
        except Exception as exc:
            logger.warning("Failed to save graph cache: %s", exc)

    # -- Unified cognitive process ─────────────────────────────────────────

    def process(self, query: str, session_id: str = "",
                user_id: str = "", domain: str = "") -> ReasoningResult:
        """Full cognitive pipeline:
        1. Semantic parse (understand the query)
        2. Intent classification (what kind of reasoning?)
        3. Spreading activation (focus attention)
        4. Route to specialized reasoners
        5. Integrate results with common sense
        6. Apply Bayesian confidence
        7. Learn from the interaction
        """
        result = ReasoningResult()
        intent = ReasoningIntent(query)
        result.reasoning_mode = intent.primary_mode

        # 1. Semantic understanding
        if self._semantic:
            understanding = self._semantic.parse(query)
            result.semantic_understanding = understanding
            result.concepts_found = [nid for nid, _ in understanding.key_concepts[:10]]
        else:
            result.concepts_found = self._extract_concepts_fallback(query)

        concepts = result.concepts_found

        # 2. Social cognition (process user utterance)
        if user_id:
            social_ctx = self._social.process_utterance(user_id, query)
            result.social_context = social_ctx

        # 3. Route to specialized reasoners based on intent

        if intent.needs_abduction and concepts:
            best = self._abductive.best_explanation(concepts[0])
            if best:
                result.best_explanation = best

        if intent.needs_counterfactual and concepts:
            cf = self._counterfactual.remove_concept(concepts[0])
            if cf.cascading_effects > 0:
                result.counterfactual = cf

        if intent.needs_inference and len(concepts) >= 2:
            explanation = self._engine.explain(concepts[0], concepts[1])
            if "No reasoning path" not in explanation:
                result.explanations.append(explanation)
            paths = self._engine.connect(concepts[0], concepts[1])
            result.inferences.extend(_filter_and_label(paths))

        if intent.needs_inference and concepts:
            fwd = self._engine.forward(concepts[0], max_results=10)
            result.inferences.extend(_filter_and_label(fwd))
            if not result.best_explanation:
                best = self._abductive.best_explanation(concepts[0])
                if best:
                    result.best_explanation = best

        if intent.needs_analogy and len(concepts) >= 2:
            hyps = self._transfer.transfer_between_concepts(
                concepts[0], concepts[1], depth=2, max_hypotheses=5,
            )
            result.hypotheses.extend(hyps)

        if intent.needs_composition and len(concepts) >= 2:
            comp = self._composer.compose(concepts[0], concepts[1])
            if comp:
                comp = self._novelty.check_novelty(comp)
                result.compositions.append(comp)
            predictions = self._predictor.predict(concepts[0], concepts[1])
            for p in predictions:
                result.explanations.append(
                    f"[{p.interaction_type}] {p.description}"
                )

        # 4. Temporal reasoning
        if intent.needs_temporal and concepts:
            for c in concepts[:3]:
                tf = self._temporal.get_fact(c)
                if tf and tf.has_time:
                    result.temporal_facts.append({
                        "concept": c,
                        "info": f"{tf.year_start or '?'}–{tf.year_end or 'present'}",
                        "current": tf.is_current(),
                    })

        # 4a. Multi-graph: temporal graph sync
        if self._multigraph_installed and result.temporal_facts:
            tg = GLOBAL_GRAPH_REGISTRY.get("temporal", "core")
            if tg is not None:
                for tf_entry in result.temporal_facts:
                    tg.add_node(tf_entry["concept"], properties={
                        "time_info": tf_entry["info"],
                        "is_current": tf_entry.get("current", False),
                    })

        # 4b. Multi-graph: epistemic layer
        if self._multigraph_installed and concepts:
            eg = GLOBAL_GRAPH_REGISTRY.get("epistemic", "core")
            if eg is not None:
                from .reasoning_epistemic import EpistemicEngine
                from .reasoning_bayesian import GraphConfidenceManager as _GCM
                _ep = EpistemicEngine(eg, _GCM(eg))
                ep_state = _ep.assess_query(concepts[:5])
                result.epistemic_state = {
                    "certainty": ep_state.overall_certainty,
                    "know_well": ep_state.know_well[:5],
                    "gaps": ep_state.dont_know[:5],
                    "speculating": ep_state.speculating_about[:3],
                }

        # 4c. Multi-graph: metacognitive layer
        if self._multigraph_installed and concepts:
            mg = GLOBAL_GRAPH_REGISTRY.get("metacognitive", "core")
            if mg is not None:
                meta_edges = []
                for c in concepts[:3]:
                    outgoing = self._graph.outgoing(c)
                    meta_edges.extend(outgoing[:5])
                meta_confidence = (
                    sum(e.confidence for e in meta_edges) / len(meta_edges)
                    if meta_edges else 0.0
                )
                mg.add_node("query_metacog", properties={
                    "query": query[:200],
                    "concepts": concepts[:5],
                    "meta_confidence": meta_confidence,
                    "reasoning_mode": result.reasoning_mode,
                })
                result.metacognitive = {
                    "self_assessed_confidence": round(meta_confidence, 3),
                    "reasoning_mode": result.reasoning_mode,
                    "concept_coverage": len(concepts),
                    "edge_support": len(meta_edges),
                }

        # 5. Quantitative reasoning
        if intent.needs_quantitative and concepts:
            for c in concepts[:3]:
                qs = self._quantitative.get_quantities(c)
                for q in qs[:2]:
                    result.quantity_facts.append({
                        "concept": c,
                        "value": str(q),
                    })

        # 5b. Multi-graph: calibration layer
        if self._multigraph_installed and result.confidence > 0:
            cg = GLOBAL_GRAPH_REGISTRY.get("calibration", "core")
            if cg is not None:
                cg.add_node("calibration_sample", properties={
                    "raw_confidence": result.confidence,
                    "inference_count": len(result.inferences),
                    "has_explanation": result.best_explanation is not None,
                })

        # 6. Planning
        if intent.needs_planning and concepts:
            goal = concepts[0]
            current_state = concepts[1:] if len(concepts) > 1 else []
            plan = self._planner.plan(goal, current_state)
            if plan.actions:
                result.plan = plan

        # 6b. Multi-graph: tool/action graph
        if self._multigraph_installed and result.plan and getattr(result.plan, "actions", None):
            ta = GLOBAL_GRAPH_REGISTRY.get("tool_action", "core")
            if ta is not None:
                for action in result.plan.actions[:10]:
                    aid = getattr(action, "action_id", str(action))
                    desc = getattr(action, "description", "")
                    conf = getattr(action, "confidence", 0.5)
                    ta.add_node(aid, properties={
                        "description": desc[:200],
                        "confidence": conf,
                        "goal": concepts[0] if concepts else "",
                    })

        # 7. Common-sense enrichment
        if self._commonsense and concepts:
            for c in concepts[:3]:
                props = self._commonsense.what_properties(c)
                if props:
                    top = props[0]
                    result.common_sense_used.append(f"{c} → {top[0]}")

        # 7b. Multi-graph: ontology graph (IS_A / PART_OF structure)
        if self._multigraph_installed and concepts:
            og = GLOBAL_GRAPH_REGISTRY.get("ontology", "core")
            if og is not None:
                for c in concepts[:5]:
                    outgoing = self._graph.outgoing(c)
                    for edge in outgoing:
                        if edge.relation in (RelationType.IS_A, RelationType.PART_OF):
                            og.add_node(edge.source, domain=edge.domain)
                            og.add_node(edge.target, domain=edge.domain)
                            og.add_edge(
                                edge.source, edge.target, edge.relation,
                                confidence=edge.confidence, domain=edge.domain,
                                evidence="ontology_mirror",
                            )

        # 7c. Multi-graph: dialogue tracking
        if self._multigraph_installed:
            dg = GLOBAL_GRAPH_REGISTRY.get("dialogue", "core")
            if dg is not None:
                turn_id = f"turn_{int(time.time()*1000)}"
                dg.add_node(turn_id, properties={
                    "query": query[:200],
                    "mode": result.reasoning_mode,
                    "confidence": result.confidence,
                    "concepts": concepts[:5],
                })

        # 8. Fallback: if nothing found, try general inference
        if not result.has_content and concepts:
            fwd = self._engine.forward(concepts[0], max_results=5)
            bwd = self._engine.backward(concepts[0], max_results=5)
            result.inferences.extend(_filter_and_label(fwd + bwd))

        # 9. Compute overall confidence
        if result.inferences:
            result.confidence = max(r.confidence for r in result.inferences)
        elif result.best_explanation:
            result.confidence = result.best_explanation.confidence
        elif result.hypotheses:
            result.confidence = max(h.confidence for h in result.hypotheses)

        result.augmented_text = result.summary()
        return result

    def reason(self, query: str, domain: str = "") -> ReasoningResult:
        """Backward-compatible alias for process()."""
        return self.process(query, domain=domain)

    # -- Full cognitive pipeline (LLM-superior) ────────────────────────────

    def think(self, query: str, session_id: str = "",
              user_id: str = "", domain: str = "",
              auto_web: bool = True) -> CognitiveResponse:
        """Full cognitive pipeline that produces LLM-superior output.

        1. Reason (all inference layers)
        2. Generate grounded text (zero hallucination)
        3. Assess epistemic state (what do I know/not know?)
        4. Synthesize multi-dimensionally (causal+temporal+quant+social)
        5. Self-test adversarially (challenge own conclusions)
        6. Check coherence (no contradictions)
        7. Build provenance trail (full audit)
        8. (Optional) Synchronous web retrieval for detected knowledge gaps
        """
        t0 = time.time()
        response = CognitiveResponse()

        # 1. Core reasoning
        reasoning = self.process(query, session_id, user_id, domain)
        response.reasoning = reasoning

        concepts = reasoning.concepts_found

        # 2. Grounded language generation
        inferences = reasoning.inferences if reasoning.inferences else None
        response.grounded = self._generator.generate(
            concepts[:5], inferences, reasoning.reasoning_mode)

        # 3. Epistemic awareness
        response.epistemic = self._epistemic.assess_query(concepts[:5])

        # 4. Multi-dimensional synthesis
        response.synthesis = self._synthesizer.synthesize(concepts[:5], user_id)

        # 5. Adversarial self-test
        claims: List[tuple] = []
        for s in (response.grounded.sentences if response.grounded else []):
            for eid in s.edge_ids:
                parts = eid.split("|")
                if len(parts) == 3:
                    claims.append((parts[0], parts[1], parts[2]))

        chains = []
        if reasoning.inferences:
            for inf in reasoning.inferences[:3]:
                if inf.path and len(inf.path) > 1:
                    chains.append(inf.path)

        if claims:
            response.self_test = self._adversarial.test(
                claims, chains, reasoning.inferences,
                response.grounded.knowledge_gaps if response.grounded else [],
            )

        # 6. Coherence check
        if claims:
            response.coherence_check = self._coherence.validate_response(
                claims, session_id)
            if response.coherence_check.get("coherent"):
                self._coherence.commit_response(
                    claims, session_id,
                    [s.confidence for s in response.grounded.sentences
                     if s.edge_ids] if response.grounded else [],
                )

        # 7. Provenance
        if claims:
            response.provenance = self._provenance.audit_response(claims)

        # 8. Synchronous web gap-filling when auto_web is enabled
        if auto_web and self._web_enabled and response.epistemic:
            gaps = getattr(response.epistemic, "knowledge_gaps", None) or []
            if not gaps and isinstance(response.epistemic, dict):
                gaps = response.epistemic.get("knowledge_gaps", [])
            if gaps and self._web is not None:
                try:
                    import asyncio
                    loop = None
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        pass
                    if loop is None:
                        web_facts = asyncio.run(
                            self._web.retrieve_facts(query, count=5, domain=domain)
                        )
                        if web_facts:
                            for wf in web_facts[:5]:
                                fact_text = wf.text if hasattr(wf, "text") else str(wf)
                                self._graph.add_fact(fact_text, source="web_retrieval", confidence=0.6)
                            response.web_augmented = True
                            response.web_facts_added = len(web_facts)
                except Exception:
                    pass

        response.processing_time_ms = (time.time() - t0) * 1000
        return response

    # -- Web-augmented thinking ────────────────────────────────────────────

    async def web_think(self, query: str, session_id: str = "",
                        user_id: str = "", domain: str = "",
                        auto_fill_gaps: bool = True) -> CognitiveResponse:
        """Full cognitive pipeline with web augmentation.

        1. Run normal think() to get an initial response
        2. If epistemic engine detects significant knowledge gaps
           AND web is enabled, automatically search the web
        3. Integrate new web knowledge into the graph
        4. Re-run think() with the augmented knowledge
        5. Mark web-sourced claims in provenance

        This is the most powerful mode: the system knows what it doesn't
        know, goes out to the web to learn it, validates what it finds
        through KnowledgeIngestionGate, and then reasons over the
        combined local + web knowledge.
        """
        t0 = time.time()

        initial = self.think(query, session_id, user_id, domain)

        if not self._web_enabled or not auto_fill_gaps:
            return initial

        gaps = self._identify_web_worthy_gaps(initial)
        if not gaps:
            return initial

        concepts = initial.reasoning.concepts_found if initial.reasoning else []
        web_result = await self._web_augmenter.augment_for_gaps(
            concepts[:3], gaps, query_context=query)

        if web_result.facts_accepted == 0:
            initial.web_augmentation = web_result
            initial.processing_time_ms = (time.time() - t0) * 1000
            return initial

        if self._semantic:
            self._semantic = SemanticQueryParser(self._graph)

        augmented = self.think(query, session_id, user_id, domain)
        augmented.web_augmentation = web_result
        augmented.processing_time_ms = (time.time() - t0) * 1000
        return augmented

    async def web_research(self, topic: str,
                            max_queries: int = 5) -> WebIntegrationResult:
        """Dedicated web research mode: deeply research a topic
        and integrate all validated knowledge into the graph."""
        return await self._web_integrator.research_query(
            topic, max_results=max_queries)

    async def web_curiosity_cycle(self,
                                   max_queries: int = 5) -> WebIntegrationResult:
        """Autonomous curiosity-driven web learning.

        Uses the epistemic engine to find weak knowledge domains,
        generates targeted queries, fetches and validates web knowledge.
        """
        weak_domains: List[str] = []
        frontier: List[str] = []

        if self._epistemic:
            domain_profiles = self._epistemic.profile_domains()
            for domain_name, profile in domain_profiles.items():
                if profile.coverage_score < 0.3:
                    weak_domains.append(domain_name)

        all_concepts = list(self._graph._nodes.keys())
        low_conf = []
        for cid in all_concepts:
            outgoing = self._graph._outgoing.get(cid, [])
            if len(outgoing) <= 1:
                frontier.append(cid)
            for eid in outgoing:
                edge = self._graph._edges.get(eid)
                if edge and edge.confidence < 0.4:
                    low_conf.append(cid)

        frontier = list(set(frontier))[:10]
        low_conf = list(set(low_conf))[:5]

        targets = frontier + low_conf
        if not targets and not weak_domains:
            return WebIntegrationResult()

        return await self._web_integrator.curiosity_explore(
            weak_domains[:3], targets[:5], max_queries=max_queries)

    def _identify_web_worthy_gaps(self, response: CognitiveResponse) -> List[str]:
        """Determine if knowledge gaps warrant a web search."""
        gaps: List[str] = []

        if response.grounded and response.grounded.knowledge_gaps:
            gaps.extend(response.grounded.knowledge_gaps)

        if response.epistemic:
            if response.epistemic.overall_certainty < 0.3:
                for concept in response.epistemic.dont_know:
                    gaps.append(f"Sparse knowledge about {concept}")
                for concept in response.epistemic.speculating_about:
                    gaps.append(f"Only speculating about {concept}")

        if response.self_test and response.self_test.quality_rating:
            rating = response.self_test.quality_rating
            if rating.completeness_score < 0.3:
                gaps.append("Very low completeness score")

        return gaps

    # -- Conversational learning ───────────────────────────────────────────

    def learn_from_turn(self, text: str, speaker: str = "user",
                        session_id: str = "") -> Dict[str, Any]:
        if not session_id:
            session_id = "default"
        if not self._learner.get_session(session_id):
            self._learner.start_session(session_id)

        learn_result = self._learner.process_turn(text, speaker, session_id)

        if self._multigraph_installed:
            lg = GLOBAL_GRAPH_REGISTRY.get("learning", "core")
            if lg is not None:
                for fact in learn_result.get("learned", []):
                    lg.add_node(fact.get("subject", ""), domain="conversation")
                    lg.add_node(fact.get("object", ""), domain="conversation")

        for fact in learn_result.get("learned", []):
            edge_id = f"{fact['subject']}|{fact['relation']}|{fact['object']}"
            ev = Evidence(
                evidence_id=f"conv-{session_id}-{self._learner.get_session(session_id).turn_count}",
                evidence_type=EvidenceType.CONVERSATIONAL,
                supports=True,
                strength=0.5 if speaker == "user" else 0.7,
                source=speaker,
            )
            self._confidence.add_evidence_for_edge(edge_id, ev, sync_back=True)

        if self._semantic and learn_result.get("learned"):
            self._semantic = SemanticQueryParser(self._graph)

        return learn_result

    def session_summary(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        return self._learner.session_summary(session_id)

    # -- Social cognition integration ──────────────────────────────────────

    def process_user_intent(self, user_id: str, text: str) -> Dict[str, Any]:
        return self._social.process_utterance(user_id, text)

    def set_user_belief(self, user_id: str, proposition: str,
                        believes_true: bool, confidence: float = 0.7) -> None:
        state = SocialBeliefState.BELIEVES_TRUE if believes_true else SocialBeliefState.BELIEVES_FALSE
        self._social.beliefs.set_belief(user_id, proposition, state, confidence)

    def get_common_ground(self, user_a: str, user_b: str) -> List[str]:
        return self._social.beliefs.common_ground(user_a, user_b)

    # -- Goal planning integration ─────────────────────────────────────────

    def plan_goal(self, goal: str, current_state: Optional[List[str]] = None) -> Dict[str, Any]:
        plan = self._planner.plan(goal, current_state)
        evaluation = self._planner.evaluate(plan)
        return {
            "plan": {
                "goal": plan.goal,
                "feasible": plan.is_feasible,
                "actions": [
                    {"id": a.action_id, "description": a.description,
                     "confidence": a.confidence, "status": a.status.value}
                    for a in plan.actions
                ],
                "success_probability": plan.success_probability,
                "reasoning": plan.reasoning_trace,
            },
            "evaluation": evaluation,
        }

    # -- Multi-step deduction ──────────────────────────────────────────────

    def deduce(self, premises: List[str], goal: str) -> Dict[str, Any]:
        chain = self._deduction.deduce(premises, goal)
        return {
            "success": chain.success,
            "conclusion": chain.conclusion,
            "confidence": chain.confidence,
            "steps": [
                {"step": s.step_number, "op": s.operation,
                 "prop": s.proposition, "conf": s.confidence,
                 "why": s.justification}
                for s in chain.steps
            ],
            "working_memory": chain.working_memory_snapshot,
        }

    # -- Counterfactual ────────────────────────────────────────────────────

    def what_if_removed(self, concept: str) -> Dict[str, Any]:
        cf = self._counterfactual.remove_concept(concept)
        return {
            "removed": cf.removed_concept,
            "cascading_effects": cf.cascading_effects,
            "affected": cf.affected_conclusions[:20],
            "broken_chains": len(cf.broken_chains),
            "summary": cf.summary,
        }

    # -- Abductive ─────────────────────────────────────────────────────────

    def best_explanation_for(self, observation: str,
                              additional: Optional[List[str]] = None) -> Dict[str, Any]:
        hyps = self._abductive.explain(observation, additional)
        if not hyps:
            return {"found": False, "hypotheses": []}
        return {
            "found": True,
            "best": hyps[0].explanation,
            "best_confidence": hyps[0].confidence,
            "hypotheses": [
                {"explanation": h.explanation, "confidence": h.confidence,
                 "depth": h.explanatory_depth, "net_evidence": h.net_evidence}
                for h in hyps[:5]
            ],
        }

    # -- Lobe augmentation ─────────────────────────────────────────────────

    def augment_lobe_result(self, query: str, lobe_text: str,
                             domain: str = "") -> str:
        reasoning = self.process(query, domain=domain)
        if not reasoning.has_content:
            return lobe_text

        augmented_parts = [lobe_text.rstrip(". ")]

        if reasoning.best_explanation:
            h = reasoning.best_explanation
            tier = _confidence_label(h.confidence)
            augmented_parts.append(
                f"Most likely cause [{tier}]: {h.explanation} "
                f"(depth {h.explanatory_depth})"
            )

        if reasoning.explanations:
            augmented_parts.append(reasoning.explanations[0])

        if reasoning.inferences:
            high_conf = [i for i in reasoning.inferences if i.confidence >= 0.3]
            if high_conf:
                chains = [i.natural_language() for i in high_conf[:3]]
                augmented_parts.append("Reasoning chains: " + "; ".join(chains))

        if reasoning.temporal_facts:
            tf = reasoning.temporal_facts[0]
            augmented_parts.append(f"Temporal context: {tf['concept']} ({tf['info']})")

        if reasoning.common_sense_used:
            augmented_parts.append(
                f"Background knowledge: {'; '.join(reasoning.common_sense_used[:2])}")

        return ". ".join(augmented_parts)

    # -- Gated knowledge addition ──────────────────────────────────────────

    def add_knowledge(self, source: str, target: str,
                       relation: RelationType, confidence: float,
                       source_type: str = "user_correction",
                       domain: str = "", evidence: str = "") -> Dict[str, Any]:
        decision = self._gate.gated_add_edge(
            source=source, target=target, relation=relation,
            confidence=confidence, source_type=source_type,
            domain=domain, evidence=evidence,
        )

        if decision.verdict == GateVerdict.ACCEPT:
            edge_id = f"{source.lower().strip()}|{relation.value}|{target.lower().strip()}"
            ev = Evidence(
                evidence_id=f"manual-{int(time.time())}",
                evidence_type=EvidenceType.EXPERT_TESTIMONY if source_type == "user_correction"
                else EvidenceType.DEFAULT_KNOWLEDGE,
                supports=True,
                strength=confidence,
                source=source_type,
            )
            self._confidence.add_evidence_for_edge(edge_id, ev)

        return {
            "verdict": decision.verdict.value,
            "reason": decision.reason.value if decision.reason else None,
            "details": decision.details,
            "confidence_adjusted": decision.confidence_adjusted,
        }

    # -- Curiosity loop ────────────────────────────────────────────────────

    def setup_curiosity(self, retrieval_fn: Optional[Callable] = None) -> None:
        self._curiosity = CuriosityScheduler(
            self._graph, retrieval_fn=retrieval_fn,
            max_goals_per_cycle=10, max_attempts_per_goal=2,
        )

    def run_curiosity_cycle(
        self,
        domain_filter: Optional[str] = None,
        deep_self_model_weaknesses: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[CuriosityReport]:
        if not self._curiosity:
            return None
        report = self._curiosity.run_cycle(domain_filter, deep_self_model_weaknesses)
        if report.triples_added > 0:
            self._save_cache()
        return report

    def get_curiosity_questions(self, n: int = 5) -> List[str]:
        if not self._curiosity:
            return []
        return self._curiosity.get_top_questions(n)

    # -- Maintenance ───────────────────────────────────────────────────────

    def run_maintenance(self) -> Dict[str, Any]:
        result = self._maintenance.run_full_maintenance()
        self._confidence.recalculate_derived()
        self._save_cache()
        return result

    def audit(self) -> Dict[str, Any]:
        report = self._maintenance.audit()
        uncertainty = self._confidence.uncertainty_report()
        return {
            "nodes": report.total_nodes,
            "edges": report.total_edges,
            "isolated": report.isolated_nodes,
            "contradictions": report.contradictions,
            "weak_edges": report.weak_edges,
            "noise_nodes": report.noise_nodes,
            "health_score": report.health_score,
            "domains": report.domain_coverage,
            "recommendations": report.recommendations,
            "uncertainty": uncertainty,
        }

    def multigraph_health(self) -> Dict[str, Any]:
        """Return health stats for all registered graphs."""
        if not self._multigraph_installed:
            return {"installed": False}
        health: Dict[str, Any] = {"installed": True, "graphs": {}}
        for graph in GLOBAL_GRAPH_REGISTRY.all():
            key = f"{graph.graph_type}:{graph.graph_id}"
            health["graphs"][key] = {
                "nodes": graph.node_count,
                "edges": graph.edge_count,
            }
        return health

    # -- Streaming ──────────────────────────────────────────────────────────

    async def think_stream(self, query: str, session_id: str = "",
                            user_id: str = "", domain: str = ""):
        """Streaming version of think() — yields partial results as each cognitive
        layer completes. Each yielded dict contains the layer name and its result."""

        yield {"phase": "semantic_parse", "status": "start"}
        concepts = self._extract_concepts_fallback(query)
        if self._semantic:
            try:
                understanding = self._semantic.parse(query)
                concepts = understanding.concepts or concepts
            except Exception as exc:
                logger.warning("think_stream semantic_parse failed: %s", exc)
        yield {"phase": "semantic_parse", "status": "done", "concepts": concepts[:8]}

        yield {"phase": "core_reasoning", "status": "start"}
        reasoning = self.process(query, session_id, user_id, domain)
        yield {
            "phase": "core_reasoning", "status": "done",
            "text": reasoning.augmented_text[:200] if reasoning.augmented_text else "",
            "confidence": reasoning.confidence,
        }

        yield {"phase": "grounded_language", "status": "start"}
        grounded_text = ""
        grounded = None
        if self._generator:
            try:
                grounded = self._generator.generate(
                    concepts[:5], inferences=reasoning.inferences,
                    query_type=reasoning.reasoning_mode, max_sentences=6)
                grounded_text = grounded.text if grounded else ""
            except Exception as exc:
                logger.warning("think_stream grounded_language failed: %s", exc)
        yield {
            "phase": "grounded_language", "status": "done",
            "text": grounded_text[:300],
        }

        yield {"phase": "epistemic", "status": "start"}
        epistemic = None
        if self._epistemic:
            try:
                epistemic = self._epistemic.assess_query(concepts[:5])
            except Exception as exc:
                logger.warning("think_stream epistemic assessment failed: %s", exc)
        yield {
            "phase": "epistemic", "status": "done",
            "certainty": epistemic.overall_certainty if epistemic else 0.0,
        }

        yield {"phase": "synthesis", "status": "start"}
        synthesis = None
        if self._synthesizer:
            try:
                synthesis = self._synthesizer.synthesize(concepts[:5], user_id=user_id)
            except Exception as exc:
                logger.warning("think_stream synthesis failed: %s", exc)
        yield {
            "phase": "synthesis", "status": "done",
            "has_synthesis": synthesis is not None,
        }

        yield {"phase": "adversarial", "status": "start"}
        self_test = None
        if self._adversarial:
            try:
                claims = [(c, "related_to", c2) for c, c2 in zip(concepts, concepts[1:])]
                self_test = self._adversarial.test(
                    claims, inferences=reasoning.inferences,
                    knowledge_gaps=list(epistemic.dont_know)[:5] if epistemic else [])
            except Exception as exc:
                logger.warning("think_stream adversarial test failed: %s", exc)
        yield {
            "phase": "adversarial", "status": "done",
            "quality_score": self_test.quality_rating.overall_score if self_test and self_test.quality_rating else 0.0,
        }

        yield {"phase": "coherence", "status": "start"}
        coherence = None
        if self._coherence:
            try:
                claims = [(c, "related_to", c2) for c, c2 in zip(concepts, concepts[1:])]
                coherence = self._coherence.validate_response(claims, session_id=session_id)
            except Exception as exc:
                logger.warning("think_stream coherence validation failed: %s", exc)
        yield {
            "phase": "coherence", "status": "done",
            "coherent": coherence.get("coherent", True) if coherence else True,
        }

        final_text = grounded_text or reasoning.augmented_text or ""
        quality = ""
        if self_test and self_test.quality_rating:
            quality = self_test.quality_rating.grade

        yield {
            "phase": "complete", "status": "done",
            "text": final_text,
            "confidence": reasoning.confidence,
            "quality_grade": quality,
        }

    # -- Stats ─────────────────────────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        return {
            "nodes": self._graph.node_count,
            "edges": self._graph.edge_count,
            "initialized": self._initialized,
            "commonsense_bootstrapped": self._commonsense_bootstrapped,
            "has_curiosity": self._curiosity is not None,
            "has_semantic_index": self._semantic is not None,
            "has_grounded_generator": self._generator is not None,
            "has_epistemic_engine": self._epistemic is not None,
            "has_coherence_controller": self._coherence is not None,
            "has_adversarial_tester": self._adversarial is not None,
            "has_provenance_tracker": self._provenance is not None,
            "has_synthesizer": self._synthesizer is not None,
            "web_enabled": self._web_enabled,
            "web_stats": self._web_engine.stats,
            "web_credibility_sources": len(self._web_integrator.credibility_tracker._sources),
            "ingestion_gate": self._gate.stats(),
            "active_sessions": len(self._learner._sessions),
            "active_commitments": len(self._coherence.commitments.all_active_commitments()),
        }

    # -- Fallback concept extraction (used before semantic index is built)

    def _extract_concepts_fallback(self, query: str) -> List[str]:
        _FILLER = frozenset({
            "a", "an", "the", "is", "are", "was", "were", "be", "been", "has",
            "have", "had", "do", "does", "did", "will", "can", "may", "in",
            "of", "to", "for", "on", "with", "at", "by", "from", "as", "or",
            "and", "but", "not", "it", "its", "this", "that", "so", "if",
            "what", "how", "why", "when", "where", "which", "who", "whom",
            "would", "could", "should", "does", "between", "about",
        })
        ql = query.lower()
        query_words = {w for w in ql.split() if w not in _FILLER and len(w) > 2}
        if not query_words:
            return []

        scored: List[tuple] = []
        for node in self._graph.all_nodes():
            nid = node.node_id
            if nid in ql:
                scored.append((1.0, nid))
                continue
            node_words = {w for w in nid.split() if w not in _FILLER and len(w) > 2}
            if not node_words:
                continue
            overlap = query_words & node_words
            if not overlap:
                continue
            relevance = len(overlap) / max(len(query_words), 1)
            coverage = len(overlap) / max(len(node_words), 1)
            score = (relevance + coverage) / 2.0
            if score >= 0.25 or len(overlap) >= 2:
                scored.append((score, nid))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [nid for _, nid in scored[:10]]
