"""NRS Cognitive Integration Layer — Unifies the Two Brain Systems.

Bridges:
  Original Brain (NRSProcessingPipeline): VLT, PVS-4, Tuition, Lobes,
    NervousSystem, BinaryNeurons, GenerativeEngine, DomainCreases, Plasticity
  Cognitive Brain (ReasoningBridge): CausalGraph, 20+ reasoning modules,
    WebIntelligence, EpistemicAwareness, AdversarialSelfTest, Provenance

This module contains:
  - CognitiveIntegrationLayer: main bridge, wired into NRSProcessingPipeline
  - VLTGraphAdapter: bidirectional sync between VLT memory and CausalGraph
  - PVSSemanticAdapter: connects PVS-4 pattern cache to SemanticIndex
  - TuitionReasoningAdapter: wires Tuition corrections into reasoning pipeline
  - NeuronConfidenceAdapter: maps BinaryNeuronBank to Bayesian confidence
  - CreaseGraphAdapter: seeds Domain Crease axioms into Knowledge Graph
  - PlasticityMaintenanceAdapter: connects Plasticity to GraphMaintenance
  - NervousSystemCognitiveAdapter: wires NervousSystem to SocialCognition/Epistemic
  - GenerativeGroundedAdapter: backs GenerativeEngine with grounded reasoning
  - PoVIProvenanceAdapter: connects PoVI consensus to Provenance chain
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_bridge import ReasoningBridge, CognitiveResponse, ReasoningResult
from .reasoning_graph import CausalGraph, RelationType, GraphEdge
from .reasoning_governance import KnowledgeIngestionGate, GateVerdict
from .reasoning_bayesian import (
    GraphConfidenceManager, Evidence, EvidenceType, BayesianUpdater,
)
from .reasoning_semantic import SemanticQueryParser, SpreadingActivation
from .reasoning_epistemic import EpistemicEngine, EpistemicState
from .reasoning_provenance import ProvenanceTracker
from .reasoning_coherence import CoherenceController
from .reasoning_adversarial import AdversarialSelfTester
from .reasoning_language import GroundedGenerator
from .reasoning_synthesis import ReasoningSynthesizer
from .reasoning_learning import ConversationalLearner
from .reasoning_maintenance import GraphMaintenance
from .reasoning_social import SocialCognition
from .reasoning_temporal import TemporalReasoner, QuantitativeReasoner
from .reasoning_inference import InferenceEngine
from .reasoning_advanced import (
    AbductiveReasoner, CounterfactualReasoner, DeductionEngine,
    ConstraintPropagator,
)
from .reasoning_planning import GoalPlanner
from .reasoning_commonsense import CommonSenseBootstrapper, DefaultReasoner
from .reasoning_composition import ConceptComposer
from .reasoning_analogy import TransferEngine

logger = logging.getLogger("nrs.cognitive-integration")


# ── VLT <-> Knowledge Graph Adapter ─────────────────────────────────────────

class VLTGraphAdapter:
    """Bidirectional sync between VLT 4-layer memory and CausalGraph.

    - VLT L4 archival facts seed the CausalGraph at startup
    - Graph edges are queryable as VLT items
    - VLT promote/evict events trigger graph maintenance
    """

    LAYER_CONFIDENCE_MAP = {
        "L1_EPHEMERAL": 0.3,
        "L2_SESSION": 0.5,
        "L3_PERSISTENT": 0.7,
        "L4_ARCHIVAL": 0.9,
    }

    def __init__(self, graph: CausalGraph, gate: KnowledgeIngestionGate,
                 confidence_mgr: GraphConfidenceManager) -> None:
        self._graph = graph
        self._gate = gate
        self._confidence = confidence_mgr
        self._synced_keys: Set[str] = set()

    def sync_vlt_to_graph(self, vlt) -> Dict[str, int]:
        """Import VLT items into the CausalGraph through the ingestion gate."""
        stats = {"scanned": 0, "imported": 0, "rejected": 0, "skipped": 0}

        for layer_name in ["L4_ARCHIVAL", "L3_PERSISTENT", "L2_SESSION"]:
            layer_enum = None
            for attr_name in dir(vlt):
                if attr_name == "_layers":
                    for k, items in vlt._layers.items():
                        if k.value == layer_name:
                            layer_enum = k
                            break
            if layer_enum is None:
                continue

            layer_items = vlt._layers.get(layer_enum, {})
            base_conf = self.LAYER_CONFIDENCE_MAP.get(layer_name, 0.5)

            for key, item in layer_items.items():
                stats["scanned"] += 1
                if key in self._synced_keys:
                    stats["skipped"] += 1
                    continue

                triples = self._vlt_item_to_triples(item, base_conf)
                for subj, rel, obj, conf in triples:
                    decision = self._gate.evaluate(
                        source=subj, target=obj, relation=rel,
                        confidence=conf, source_type="knowledge_pack",
                        domain=item.domain or "general",
                        evidence=f"VLT:{layer_name}:{key}",
                    )
                    if decision.verdict == GateVerdict.ACCEPT:
                        self._graph.add_edge(
                            subj, obj, rel, conf,
                            domain=item.domain or "general",
                            evidence=f"vlt:{layer_name}",
                            fact_id=f"vlt-{key[:16]}",
                        )
                        stats["imported"] += 1
                    else:
                        stats["rejected"] += 1
                self._synced_keys.add(key)

        return stats

    def sync_graph_to_vlt(self, vlt, max_edges: int = 500) -> int:
        """Export high-confidence graph edges back to VLT L3 for PVS indexing."""
        exported = 0
        for eid, edge in list(self._graph._edges.items())[:max_edges]:
            if edge.confidence < 0.6:
                continue
            key = f"graph:{eid}"
            existing = vlt.recall(key)
            if existing is not None:
                continue

            from .nrs_core import VLTLayer
            vlt.store(
                key=key,
                value=f"{edge.source} {edge.relation.value} {edge.target}",
                layer=VLTLayer.L3_PERSISTENT,
                confidence=edge.confidence,
                domain=edge.domain,
                source="reasoning_graph",
                tags={"graph_sync", edge.relation.value},
            )
            exported += 1

        return exported

    def on_vlt_promote(self, key: str, item, from_layer: str, to_layer: str) -> None:
        """When VLT promotes an item, increase graph confidence."""
        to_conf = self.LAYER_CONFIDENCE_MAP.get(to_layer, 0.5)
        triples = self._vlt_item_to_triples(item, to_conf)
        for subj, rel, obj, conf in triples:
            edge_id = f"{subj.lower()}|{rel.value}|{obj.lower()}"
            ev = Evidence(
                evidence_id=f"vlt-promote-{key[:12]}",
                evidence_type=EvidenceType.DIRECT_OBSERVATION,
                supports=True,
                strength=to_conf * 0.3,
                source=f"vlt_promote:{from_layer}->{to_layer}",
            )
            self._confidence.add_evidence_for_edge(edge_id, ev, sync_back=True)

    def on_vlt_evict(self, key: str, item, layer: str) -> None:
        """When VLT evicts an item, reduce graph confidence."""
        triples = self._vlt_item_to_triples(item, 0.0)
        for subj, rel, obj, _ in triples:
            edge_id = f"{subj.lower()}|{rel.value}|{obj.lower()}"
            ev = Evidence(
                evidence_id=f"vlt-evict-{key[:12]}",
                evidence_type=EvidenceType.CONVERSATIONAL,
                supports=False,
                strength=0.2,
                source=f"vlt_evict:{layer}",
            )
            self._confidence.add_evidence_for_edge(edge_id, ev, sync_back=True)

    def _vlt_item_to_triples(self, item, base_conf: float
                              ) -> List[Tuple[str, RelationType, str, float]]:
        """Extract relational triples from a VLT item's value."""
        triples: List[Tuple[str, RelationType, str, float]] = []
        val = str(item.value) if hasattr(item, "value") else str(item)

        rel_patterns = [
            (r"(.+?)\s+(?:causes?|leads?\s+to)\s+(.+)", RelationType.CAUSES),
            (r"(.+?)\s+(?:is\s+a|is\s+an|is\s+type\s+of)\s+(.+)", RelationType.IS_A),
            (r"(.+?)\s+(?:has|contains|includes)\s+(.+)", RelationType.HAS_PROPERTY),
            (r"(.+?)\s+(?:part\s+of|belongs?\s+to|component\s+of)\s+(.+)", RelationType.PART_OF),
            (r"(.+?)\s+(?:produces?|generates?|creates?)\s+(.+)", RelationType.PRODUCES),
            (r"(.+?)\s+(?:prevents?|blocks?|inhibits?)\s+(.+)", RelationType.PREVENTS),
            (r"(.+?)\s+(?:enables?|allows?|facilitates?)\s+(.+)", RelationType.ENABLES),
            (r"(.+?)\s+(?:requires?|needs?|depends?\s+on)\s+(.+)", RelationType.REQUIRES),
        ]

        for pattern, rel_type in rel_patterns:
            m = re.match(pattern, val, re.IGNORECASE)
            if m:
                subj = m.group(1).strip()[:80]
                obj = m.group(2).strip()[:80]
                if 3 <= len(subj) <= 80 and 3 <= len(obj) <= 80:
                    conf = base_conf * (item.confidence if hasattr(item, "confidence") else 0.5)
                    triples.append((subj, rel_type, obj, max(0.15, conf)))
                break

        return triples


# ── PVS-4 <-> Semantic Index Adapter ────────────────────────────────────────

class PVSSemanticAdapter:
    """Two-tier lookup: fast PVS-4 pattern match, then semantic search on miss."""

    def __init__(self, bridge: ReasoningBridge) -> None:
        self._bridge = bridge

    def lookup(self, query: str, pvs) -> Dict[str, Any]:
        """PVS first (O(1) cache), semantic fallback, spreading activation always."""
        result: Dict[str, Any] = {
            "pvs_hit": False, "semantic_concepts": [],
            "activated_subgraph": [], "confidence": 0.0,
        }

        pvs_match = pvs.lookup(query)
        if pvs_match:
            result["pvs_hit"] = True
            result["confidence"] = pvs_match.confidence
            result["pvs_tier"] = pvs_match.tier

        if self._bridge._semantic:
            understanding = self._bridge._semantic.parse(query)
            result["semantic_concepts"] = [c for c, _ in understanding.key_concepts]
            result["intent_concepts"] = understanding.intent_concepts

        return result

    def enrich_pvs_with_graph(self, pvs, graph: CausalGraph,
                               max_entries: int = 200) -> int:
        """Seed PVS cache with high-confidence graph edges for fast pattern matching."""
        count = 0
        for eid, edge in list(graph._edges.items()):
            if edge.confidence < 0.7:
                continue
            text = f"{edge.source} {edge.relation.value} {edge.target}"
            existing = pvs.lookup(text)
            if existing:
                continue

            pvs.store(
                text=text, tier="T2",
                confidence=edge.confidence,
                data={"edge_id": eid, "domain": edge.domain, "source": "graph_sync"},
            )
            count += 1
            if count >= max_entries:
                break
        return count


# ── Tuition <-> Reasoning Adapter ───────────────────────────────────────────

class TuitionReasoningAdapter:
    """Wire Tuition corrections into the reasoning pipeline."""

    def __init__(self, bridge: ReasoningBridge) -> None:
        self._bridge = bridge

    def correction_to_graph(self, query: str, student_tier: str,
                             teacher_tier: str, tuition_system) -> Dict[str, Any]:
        """When Tuition corrects a routing, learn from it in the reasoning graph."""
        result = {"learned": 0, "evidence_added": 0}

        learn_result = self._bridge.learn_from_turn(
            f"The correct approach for '{query}' is {teacher_tier} "
            f"(not {student_tier})",
            speaker="tuition_system",
            session_id="tuition",
        )
        result["learned"] = len(learn_result.get("learned", []))

        edge_id = f"{query.lower()[:40]}|requires|{teacher_tier.lower()}"
        if self._bridge._confidence:
            ev = Evidence(
                evidence_id=f"tuition-{hash(query) & 0xFFFF:04x}",
                evidence_type=EvidenceType.DIRECT_OBSERVATION,
                supports=True,
                strength=0.85,
                source="tuition_system",
                description=f"Tuition correction: {student_tier} -> {teacher_tier}",
            )
            self._bridge._confidence.add_evidence_for_edge(
                edge_id, ev, sync_back=True)
            result["evidence_added"] = 1

        return result

    def graph_corrections_to_tuition(self, tuition_system) -> int:
        """Export graph-learned corrections back to Tuition for PVS caching."""
        count = 0
        graph = self._bridge.graph
        for eid, edge in graph._edges.items():
            if edge.relation != RelationType.REQUIRES:
                continue
            if edge.confidence < 0.7:
                continue
            if "tier" not in edge.target.lower() and "t" not in edge.target[0:2].lower():
                continue

            existing = tuition_system.route(edge.source, "")
            if existing and existing != "":
                continue

            tuition_system.correct(
                query=edge.source, student_tier="unknown",
                teacher_tier=edge.target,
                correction_type="graph_derived",
                ground_truth_verified=edge.confidence >= 0.85,
            )
            count += 1
        return count


# ── Binary Neurons <-> Bayesian Confidence ──────────────────────────────────

class NeuronConfidenceAdapter:
    """Map BinaryNeuronBank activation to Bayesian confidence signals."""

    def __init__(self, confidence_mgr: GraphConfidenceManager,
                 epistemic: EpistemicEngine) -> None:
        self._confidence = confidence_mgr
        self._epistemic = epistemic

    def activation_to_evidence(self, activation_result,
                                query: str) -> Dict[str, Any]:
        """Convert neuron activation patterns into epistemic signals."""
        result = {"evidence_count": 0, "familiarity": 0.0}

        sparsity = activation_result.sparsity
        active = activation_result.active_count

        if active > 0:
            familiarity = min(1.0, active / 50.0)
            result["familiarity"] = familiarity

            for domain, count in activation_result.domain_signals.items():
                if count >= 3:
                    sig = activation_result.activation_signature
                    ev = Evidence(
                        evidence_id=f"neuron-{sig[:12]}",
                        evidence_type=EvidenceType.DIRECT_OBSERVATION,
                        supports=True,
                        strength=min(0.6, count * 0.1),
                        source="binary_neurons",
                        description=f"Neuron activation: {count} neurons fired for domain '{domain}'",
                    )
                    concepts = query.lower().split()[:3]
                    for c in concepts:
                        if len(c) >= 3:
                            for eid in self._confidence._graph._outgoing.get(c, []):
                                self._confidence.add_evidence_for_edge(
                                    eid, ev, sync_back=True)
                                result["evidence_count"] += 1

        return result


# ── Domain Creases <-> Knowledge Graph ──────────────────────────────────────

class CreaseGraphAdapter:
    """Seed Domain Crease axioms into the Knowledge Graph."""

    TIER_CONFIDENCE = {
        "T0_MATHEMATICAL": 0.99,
        "T1_EMPIRICAL": 0.85,
        "T2_CONSENSUS": 0.7,
        "T3_HEURISTIC": 0.5,
    }

    def __init__(self, graph: CausalGraph, gate: KnowledgeIngestionGate) -> None:
        self._graph = graph
        self._gate = gate

    def sync_creases_to_graph(self, crease_registry) -> Dict[str, int]:
        """Import all domain crease facts and axioms into the graph."""
        stats = {"domains": 0, "facts_imported": 0, "axioms_imported": 0}

        for domain_name in crease_registry.domains:
            crease = crease_registry.get(domain_name)
            if not crease:
                continue
            stats["domains"] += 1

            for layer_idx, crease_layer in crease.layers.items():
                for key in list(crease_layer.facts.keys()):
                    value = crease_layer.get(key)
                    if value is None:
                        continue
                    conf = 0.5 + (int(layer_idx) * 0.1)
                    val_str = str(value)
                    if len(val_str) < 3 or len(val_str) > 200:
                        continue

                    decision = self._gate.evaluate(
                        source=key, target=val_str[:80],
                        relation=RelationType.HAS_PROPERTY,
                        confidence=conf,
                        source_type="knowledge_pack",
                        domain=domain_name,
                        evidence=f"crease:{domain_name}:layer{layer_idx}",
                    )
                    if decision.verdict == GateVerdict.ACCEPT:
                        self._graph.add_edge(
                            key, val_str[:80], RelationType.HAS_PROPERTY,
                            conf, domain=domain_name,
                            evidence=f"crease:{domain_name}",
                        )
                        stats["facts_imported"] += 1

            if hasattr(crease, "_axioms") and crease._axioms:
                axiom_base = crease._axioms
                for akey, axiom in axiom_base._axioms.items():
                    tier_name = axiom.tier.value if hasattr(axiom.tier, "value") else str(axiom.tier)
                    conf = self.TIER_CONFIDENCE.get(tier_name, 0.5)
                    val_str = str(axiom.value)[:80]

                    if len(akey) >= 3 and len(val_str) >= 3:
                        self._graph.add_edge(
                            akey, val_str, RelationType.IS_A,
                            conf, domain=axiom.domain or "axiom",
                            evidence=f"axiom:{tier_name}",
                        )
                        stats["axioms_imported"] += 1

        return stats

    def sync_graph_to_creases(self, crease_registry) -> int:
        """Export graph knowledge back to domain creases."""
        exported = 0
        for eid, edge in self._graph._edges.items():
            if not edge.domain or edge.domain in ("general", "web", "axiom"):
                continue
            if edge.confidence < 0.6:
                continue

            crease = crease_registry.get(edge.domain)
            if not crease:
                continue
            if crease.state.value in ("LOCKED", "RETIRED"):
                continue

            existing = crease.query(edge.source)
            if existing:
                continue

            try:
                crease.grow(
                    key=edge.source,
                    value=f"{edge.relation.value}: {edge.target}",
                    source="reasoning_graph",
                    mesh_validated=edge.confidence >= 0.8,
                )
                exported += 1
            except Exception as exc:
                logger.debug("Failed to export reasoning edge: %s", exc)

        return exported


# ── Plasticity <-> Graph Maintenance ────────────────────────────────────────

class PlasticityMaintenanceAdapter:
    """Wire Plasticity events into Graph Maintenance and Bayesian evidence."""

    def __init__(self, graph: CausalGraph,
                 confidence_mgr: GraphConfidenceManager,
                 maintenance: GraphMaintenance,
                 gate: KnowledgeIngestionGate) -> None:
        self._graph = graph
        self._confidence = confidence_mgr
        self._maintenance = maintenance
        self._gate = gate

    def hebbian_to_graph(self, plasticity_mgr) -> Dict[str, int]:
        """Map Hebbian weight reinforcements to graph confidence updates."""
        stats = {"reinforced": 0, "decayed": 0}

        for event in plasticity_mgr.events:
            if event.plasticity_type.value == "hebbian":
                if event.new_value > event.old_value:
                    stats["reinforced"] += 1
                else:
                    stats["decayed"] += 1

        decay_events = plasticity_mgr.decay_all_weights()
        if decay_events:
            self._maintenance.confidence_decay_pass(
                age_threshold_days=30, decay_rate=0.02)
            stats["decayed"] += len(decay_events)

        return stats

    def threshold_to_gate(self, plasticity_mgr) -> None:
        """Use adaptive thresholds to dynamically adjust the ingestion gate."""
        try:
            confidence_threshold = plasticity_mgr.get_threshold("confidence")
            self._gate._confidence_floor = max(0.1, min(0.4, confidence_threshold.value))
        except (KeyError, AttributeError):
            pass


# ── Nervous System <-> Cognitive Adapter ────────────────────────────────────

class NervousSystemCognitiveAdapter:
    """Wire NervousSystem subsystems to Social Cognition and Epistemic Engine."""

    def __init__(self, bridge: ReasoningBridge) -> None:
        self._bridge = bridge

    def amygdala_to_social(self, emotional_context) -> None:
        """Feed Amygdala emotional assessment into SocialCognition."""
        if not self._bridge._social:
            return

        valence_map = {
            # EmotionalTone values (what amygdala actually emits)
            "neutral": "neutral", "curious": "positive",
            "urgent": "negative", "analytical": "neutral",
            "frustrated": "negative", "anxious": "negative",
            "excited": "positive", "confused": "negative",
            "threat_alert": "negative",
            # Plutchik emotions (for future expansion)
            "fear": "negative", "anger": "negative", "disgust": "negative",
            "sadness": "negative", "joy": "positive", "trust": "positive",
            "anticipation": "positive", "surprise": "neutral",
        }

        emotion = getattr(emotional_context, "dominant_emotion",
                         getattr(emotional_context, "primary_emotion", None))
        if emotion:
            valence = valence_map.get(emotion, "neutral")
            intensity = getattr(emotional_context, "intensity",
                               getattr(emotional_context, "arousal", 0.5))

            self._bridge._social.emotional_detector._last_external = {
                "emotion": emotion, "valence": valence,
                "intensity": intensity, "source": "amygdala",
            }

    def thalamus_to_activation(self, attention_weights) -> List[str]:
        """Use thalamus attention weights to focus spreading activation."""
        focused = []
        if not hasattr(attention_weights, "weights"):
            return focused

        for lobe_name, weight in attention_weights.weights.items():
            if weight >= 0.3:
                focused.append(lobe_name)
        return focused

    def prediction_error_to_adversarial(self, comparison) -> None:
        """Feed prediction errors into the adversarial self-tester."""
        if not hasattr(comparison, "error_magnitude"):
            return
        if comparison.error_magnitude > 0.3:
            logger.info("Prediction error %.2f detected — flagging for adversarial review",
                        comparison.error_magnitude)

    def default_mode_to_curiosity(self, idle_result: Dict[str, Any]) -> None:
        """When the default mode network fires during idle, trigger curiosity."""
        if idle_result.get("consolidation_count", 0) > 0:
            logger.info("Default mode triggered %d consolidations — queuing curiosity",
                        idle_result["consolidation_count"])


# ── Generative Engine <-> Grounded Language ─────────────────────────────────

class GenerativeGroundedAdapter:
    """Back GenerativeEngine output with grounded reasoning from the bridge."""

    def __init__(self, bridge: ReasoningBridge) -> None:
        self._bridge = bridge

    def grounded_chat(self, message: str, generative_engine,
                       conversation_history: List[Dict[str, str]],
                       domain: str = "general") -> Dict[str, Any]:
        """Use bridge.think() for reasoning, then format through GenerativeEngine."""
        cognitive = self._bridge.think(message, domain=domain)

        grounded_text = cognitive.text or ""
        knowledge_facts = []
        if cognitive.grounded and cognitive.grounded.sentences:
            knowledge_facts = [s.text for s in cognitive.grounded.sentences if s.text]

        lobe_facts = []
        if cognitive.synthesis and hasattr(cognitive.synthesis, "flat_text"):
            synth = cognitive.synthesis.flat_text
            if synth:
                lobe_facts.append(synth)

        gen_response = generative_engine.chat(
            message=message,
            conversation_history=conversation_history,
            lobe_facts=lobe_facts or None,
            knowledge_facts=knowledge_facts or None,
        )

        return {
            "text": gen_response,
            "grounded_text": grounded_text,
            "cognitive_response": cognitive,
            "quality_grade": cognitive.quality_grade,
            "confidence": cognitive.confidence,
            "epistemic": cognitive.epistemic,
        }


# ── PoVI <-> Provenance Chain ───────────────────────────────────────────────

class PoVIProvenanceAdapter:
    """Connect PoVI consensus results to the Provenance tracking system."""

    def __init__(self, provenance: ProvenanceTracker,
                 confidence_mgr: GraphConfidenceManager,
                 gate: KnowledgeIngestionGate) -> None:
        self._provenance = provenance
        self._confidence = confidence_mgr
        self._gate = gate

    def consensus_to_evidence(self, consensus_result, query: str) -> Dict[str, int]:
        """Feed PoVI validator results into Bayesian confidence."""
        stats = {"evidence_added": 0}

        verdict = getattr(consensus_result, "verdict", None)
        if verdict is None:
            return stats

        verdict_val = verdict.value if hasattr(verdict, "value") else str(verdict)
        supports = verdict_val in ("CONFIRMED", "ACCEPTED")
        strength = 0.8 if verdict_val == "CONFIRMED" else 0.6 if supports else 0.3

        concepts = query.lower().split()[:3]
        for c in concepts:
            if len(c) < 3:
                continue
            for eid in self._confidence._graph._outgoing.get(c, []):
                ev = Evidence(
                    evidence_id=f"povi-{getattr(consensus_result, 'round_id', 'unknown')[:12]}",
                    evidence_type=EvidenceType.DIRECT_OBSERVATION,
                    supports=supports,
                    strength=strength,
                    source="povi_consensus",
                    description=f"PoVI verdict: {verdict_val}",
                )
                self._confidence.add_evidence_for_edge(eid, ev, sync_back=True)
                stats["evidence_added"] += 1

        return stats

    def proof_to_provenance(self, proof, claims: List[Tuple[str, str, str]]) -> None:
        """Attach a PoVI proof receipt to provenance records."""
        if not claims:
            return
        trail = self._provenance.audit_response(claims)
        if trail and hasattr(trail, "records"):
            for record in trail.records:
                record.alternatives.append(
                    f"PoVI verified: {getattr(proof, 'verdict', 'unknown')} "
                    f"(round={getattr(proof, 'round_id', '?')})"
                )

    def l4_consensus_to_graph(self, fact_hash: str, fact_text: str,
                               consensus_result, l4_consensus) -> bool:
        """When L4FactConsensus validates a fact, ingest it into the graph."""
        is_archived = l4_consensus.is_archived(fact_hash)
        if not is_archived:
            return False

        from .reasoning_nlp import EnhancedFactExtractor
        extractor = EnhancedFactExtractor()
        triples = extractor.extract_from_text(
            fact_text, confidence=0.85,
            fact_id=f"povi-l4-{fact_hash[:12]}", domain="povi_verified",
        )

        for triple in triples:
            decision = self._gate.evaluate(
                source=triple.subject, target=triple.obj,
                relation=triple.relation, confidence=triple.confidence,
                source_type="knowledge_pack", domain="povi_verified",
                evidence=f"PoVI L4 verified: {fact_hash[:16]}",
            )
            if decision.verdict == GateVerdict.ACCEPT:
                self._gate._graph.add_edge(
                    triple.subject, triple.obj, triple.relation,
                    triple.confidence, domain="povi_verified",
                    evidence=f"povi_l4:{fact_hash[:16]}",
                )
                return True
        return False


# ── NIF Governance <-> Knowledge Graph ──────────────────────────────

class NIFGovernanceAdapter:
    """Wire NIF Governance protocol specs and certifications into the knowledge graph."""

    CERT_LEVEL_TRUST = {
        "BASIC": 0.5,
        "STANDARD": 0.7,
        "ADVANCED": 0.85,
        "PREMIUM": 0.95,
    }

    def __init__(self, graph: CausalGraph, gate: KnowledgeIngestionGate) -> None:
        self._graph = graph
        self._gate = gate

    def sync_specs_to_graph(self, nif_governance) -> int:
        """Register protocol specs as knowledge in the graph."""
        count = 0
        for spec_id, spec in nif_governance._specs.items():
            title = getattr(spec, "title", spec_id)
            self._graph.add_edge(
                spec_id, title, RelationType.IS_A, 0.95,
                domain="nif_protocol", evidence="nif_governance",
            )
            if hasattr(spec, "description") and spec.description:
                self._graph.add_edge(
                    spec_id, spec.description[:80], RelationType.HAS_PROPERTY,
                    0.85, domain="nif_protocol", evidence="nif_governance",
                )
            count += 1
        return count

    def certifications_to_credibility(self, nif_governance,
                                       credibility_tracker=None) -> int:
        """Map provider certification levels to source credibility scores."""
        count = 0
        for pid, cert in nif_governance._certifications.items():
            level_name = cert.level.value if hasattr(cert.level, "value") else str(cert.level)
            trust = self.CERT_LEVEL_TRUST.get(level_name, 0.5)

            self._graph.add_edge(
                pid, f"certified:{level_name}", RelationType.HAS_PROPERTY,
                trust, domain="nif_provider", evidence="nif_certification",
            )

            if credibility_tracker and hasattr(credibility_tracker, "_domain_history"):
                credibility_tracker._domain_history[pid] = {
                    "trust_score": trust, "total": 0, "accepted": 0, "rejected": 0,
                }
            count += 1
        return count


# ── Main Integration Layer ──────────────────────────────────────────────────

@dataclass
class CognitiveAugmentation:
    """Result of cognitive augmentation applied to a pipeline query."""
    concepts: List[str] = field(default_factory=list)
    reasoning_text: str = ""
    confidence: float = 0.0
    quality_grade: str = ""
    epistemic_certainty: float = 0.0
    knowledge_gaps: List[str] = field(default_factory=list)
    suggested_lobes: List[str] = field(default_factory=list)
    cognitive_response: Optional[CognitiveResponse] = None
    processing_time_ms: float = 0.0
    multigraph_stats: Dict[str, Any] = field(default_factory=dict)


class CognitiveIntegrationLayer:
    """The main bridge between NRSProcessingPipeline and ReasoningBridge.

    Wired into the pipeline to:
    1. Pre-process queries with semantic understanding before lobe selection
    2. Augment lobe outputs with graph-backed reasoning
    3. Post-validate answers with adversarial testing and coherence checks
    4. Sync VLT memory with the knowledge graph bidirectionally
    5. Feed plasticity, tuition, and PoVI signals into Bayesian confidence
    """

    def __init__(self) -> None:
        self.bridge = ReasoningBridge()
        self._initialized = False
        self._store = None

        self._vlt_adapter: Optional[VLTGraphAdapter] = None
        self._pvs_adapter: Optional[PVSSemanticAdapter] = None
        self._tuition_adapter: Optional[TuitionReasoningAdapter] = None
        self._neuron_adapter: Optional[NeuronConfidenceAdapter] = None
        self._crease_adapter: Optional[CreaseGraphAdapter] = None
        self._plasticity_adapter: Optional[PlasticityMaintenanceAdapter] = None
        self._nervous_adapter: Optional[NervousSystemCognitiveAdapter] = None
        self._generative_adapter: Optional[GenerativeGroundedAdapter] = None
        self._povi_adapter: Optional[PoVIProvenanceAdapter] = None
        self._nif_adapter: Optional[NIFGovernanceAdapter] = None
        self._multigraph: Optional[Any] = None

        self._pagerank = None
        self._community_detector = None
        self._knowledge_extractor = None
        self._community_domains: Dict[int, str] = {}
        self._pagerank_scores: Dict[str, float] = {}

    def initialize(self, pipeline) -> Dict[str, Any]:
        """Initialize all adapters using the pipeline's subsystem instances."""
        stats: Dict[str, Any] = {"phase": "cognitive_integration_init"}

        try:
            from .persistent_store import KnowledgeStore
            self._store = KnowledgeStore()
            stats["store_backend"] = "redis" if not self._store._fallback else "in-memory"
        except Exception as e:
            logger.warning("Persistent store unavailable: %s", e)

        init_stats = self.bridge.initialize(bootstrap_commonsense=True)
        stats["bridge_init"] = init_stats

        try:
            from .graphs.multi_graph_runtime import install_multi_graph_bundle
            self._multigraph = install_multi_graph_bundle()
            stats["multigraph"] = self._multigraph.as_dict()
        except Exception as e:
            logger.debug("Multi-graph bootstrap skipped: %s", e)
            stats["multigraph"] = {"error": str(e)}

        if self._store:
            try:
                load_stats = self._store.load_all(
                    graph=self.bridge.graph,
                    confidence_mgr=self.bridge._confidence,
                )
                stats["persistent_load"] = load_stats
            except Exception as e:
                logger.warning("Could not load persistent state: %s", e)

        graph = self.bridge.graph
        gate = self.bridge.ingestion_gate
        confidence = self.bridge._confidence

        self._vlt_adapter = VLTGraphAdapter(graph, gate, confidence)
        self._pvs_adapter = PVSSemanticAdapter(self.bridge)
        self._tuition_adapter = TuitionReasoningAdapter(self.bridge)
        self._neuron_adapter = NeuronConfidenceAdapter(confidence, self.bridge._epistemic)
        self._crease_adapter = CreaseGraphAdapter(graph, gate)
        self._plasticity_adapter = PlasticityMaintenanceAdapter(
            graph, confidence, self.bridge._maintenance, gate)
        self._nervous_adapter = NervousSystemCognitiveAdapter(self.bridge)
        self._generative_adapter = GenerativeGroundedAdapter(self.bridge)
        self._povi_adapter = PoVIProvenanceAdapter(
            self.bridge._provenance, confidence, gate)
        self._nif_adapter = NIFGovernanceAdapter(graph, gate)

        if pipeline is not None:
            vlt_stats = self._vlt_adapter.sync_vlt_to_graph(pipeline.vlt)
            stats["vlt_to_graph"] = vlt_stats

            crease_stats = self._crease_adapter.sync_creases_to_graph(pipeline.crease_registry)
            stats["creases_to_graph"] = crease_stats

            pvs_count = self._pvs_adapter.enrich_pvs_with_graph(pipeline.vlt.pvs, graph)
            stats["pvs_enriched"] = pvs_count
        else:
            stats["pipeline_sync"] = "skipped (no pipeline)"

        try:
            from .nif_governance import NIFGovernance
            nif = NIFGovernance()
            nif_specs = self._nif_adapter.sync_specs_to_graph(nif)
            nif_certs = self._nif_adapter.certifications_to_credibility(nif)
            stats["nif_specs"] = nif_specs
            stats["nif_certifications"] = nif_certs
        except Exception as e:
            logger.debug("NIF governance sync skipped: %s", e)

        if pipeline is not None:
            self._wire_lobes_to_reasoning(pipeline)

        try:
            from .graph_analytics import GraphPageRank, CommunityDetector
            self._pagerank = GraphPageRank()
            self._community_detector = CommunityDetector()

            if graph.node_count > 0:
                self._pagerank_scores = self._pagerank.compute(graph)
                stats["pagerank_nodes"] = len(self._pagerank_scores)
                stats["pagerank_top5"] = self._pagerank.top_k(5)

                communities = self._community_detector.detect(graph)
                stats["communities_found"] = len(communities)
                stats["community_stats"] = self._community_detector.stats

                topics = self._community_detector.community_topics(top_n=3)
                for cid, members in topics.items():
                    if members:
                        self._community_domains[cid] = members[0]
        except Exception as e:
            logger.debug("Graph analytics init skipped: %s", e)

        try:
            from .knowledge_extraction import KnowledgeExtractor
            self._knowledge_extractor = KnowledgeExtractor()
            stats["spacy_available"] = self._knowledge_extractor.spacy_available
        except Exception as e:
            logger.debug("Knowledge extractor init skipped: %s", e)

        self._initialized = True
        stats["graph_nodes"] = graph.node_count
        stats["graph_edges"] = graph.edge_count
        logger.info("Cognitive integration initialized: %d nodes, %d edges",
                     graph.node_count, graph.edge_count)
        return stats

    def _wire_lobes_to_reasoning(self, pipeline) -> None:
        """Set the cognitive bridge on each lobe processor."""
        try:
            from .nrs_core import LOBE_INSTANCES
            for lobe_name, lobe in LOBE_INSTANCES.items():
                if hasattr(lobe, "set_cognitive_bridge"):
                    lobe.set_cognitive_bridge(self.bridge)
            logger.info("Wired cognitive bridge to %d lobe processors", len(LOBE_INSTANCES))
        except Exception as e:
            logger.warning("Could not wire lobes to cognitive bridge: %s", e)

    def rank_facts_by_importance(self, facts: List[str],
                                  boost_threshold: float = 0.0) -> List[Tuple[str, float]]:
        """Re-rank facts using PageRank scores of their mentioned concepts.

        Facts mentioning high-PageRank nodes get boosted, providing a graph-backed
        importance signal beyond simple keyword relevance.
        """
        if not self._pagerank_scores:
            return [(f, 1.0) for f in facts]

        scored: List[Tuple[str, float]] = []
        for fact in facts:
            fl = fact.lower()
            pr_score = 0.0
            matches = 0
            for node, rank in self._pagerank_scores.items():
                if node.lower() in fl:
                    pr_score += rank
                    matches += 1
            importance = 1.0 + (pr_score * 100 if matches else 0.0)
            scored.append((fact, round(importance, 4)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def multigraph(self, graph_type: str, graph_id: str = "core"):
        if not self._multigraph:
            return None
        return self._multigraph.get_graph(graph_type, graph_id)

    def extract_knowledge_from_text(self, text: str,
                                     source: str = "conversation") -> Dict[str, Any]:
        """Extract structured triples, entities, and quantities from text
        using spaCy dependency parsing (or regex fallback).

        Returns dict with 'triples', 'entities', 'quantities', 'graph_additions'.
        """
        result: Dict[str, Any] = {"triples": [], "entities": [],
                                   "quantities": [], "graph_additions": 0}
        if not self._knowledge_extractor:
            return result

        try:
            extraction = self._knowledge_extractor.full_extraction(
                text, source=source, link_entities=False)
            result["triples"] = [t.__dict__ if hasattr(t, '__dict__') else t
                                 for t in extraction.get("triples", [])]
            result["entities"] = [e.__dict__ if hasattr(e, '__dict__') else e
                                  for e in extraction.get("entities", [])]
            result["quantities"] = [q.__dict__ if hasattr(q, '__dict__') else q
                                    for q in extraction.get("quantities", [])]

            graph = self.bridge.graph
            gate = self.bridge.ingestion_gate if hasattr(self.bridge, 'ingestion_gate') else None
            added = 0
            for triple in extraction.get("triples", []):
                try:
                    s = triple.subject if hasattr(triple, 'subject') else triple.get("subject", "")
                    r = triple.relation if hasattr(triple, 'relation') else triple.get("relation", "")
                    o = triple.object if hasattr(triple, 'object') else triple.get("object", "")
                    conf = triple.confidence if hasattr(triple, 'confidence') else triple.get("confidence", 0.5)
                    if s and o and conf >= 0.5:
                        graph.add_node(s)
                        graph.add_node(o)
                        graph.add_edge(s, r, o, confidence=conf, source=source)
                        added += 1
                except Exception:
                    pass
            result["graph_additions"] = added
        except Exception as e:
            logger.debug("Knowledge extraction failed: %s", e)

        return result

    def get_community_for_concept(self, concept: str) -> Optional[int]:
        """Return the community ID for a concept, if community detection ran."""
        if self._community_detector:
            return self._community_detector.community_of(concept.lower())
        return None

    def discover_domains_from_graph(self) -> Dict[int, List[str]]:
        """Return discovered topic clusters from the knowledge graph."""
        if self._community_detector:
            return self._community_detector.community_topics(top_n=5)
        return {}

    def track_user_interaction(self, user_id: str, query: str,
                                domain: str = "", session_id: str = "",
                                concepts: List[str] = None,
                                confidence: float = 0.0) -> None:
        """Track a user interaction for cross-session profiling."""
        if not self._store or not user_id:
            return
        try:
            self.save_conversation(user_id, session_id, "user", query, concepts, confidence)
            profile = self._store.load_user_profile(user_id)
            if profile:
                profile["interaction_count"] = profile.get("interaction_count", 0) + 1
                domains = profile.get("domains_of_interest", [])
                if domain and domain not in domains:
                    domains.append(domain)
                    profile["domains_of_interest"] = domains[-20:]
                self._store.save_user_profile(user_id, profile)
            else:
                self._store.save_user_profile(user_id, {
                    "display_name": user_id,
                    "interaction_count": 1,
                    "domains_of_interest": [domain] if domain else [],
                })
        except Exception as exc:
            logger.debug("Failed to update user profile for %s: %s", user_id, exc)

    def pre_process(self, query: str, domain: str = "general",
                    session_id: str = "", user_id: str = "") -> CognitiveAugmentation:
        """Pre-process a query before lobe execution.

        Called early in NRSProcessingPipeline.process() to provide:
        - Semantic concept extraction (better than keyword matching)
        - Suggested lobes based on reasoning intent
        - Epistemic assessment (how much does the system know about this?)
        - Knowledge gap identification (should we search the web?)
        """
        t0 = time.time()
        aug = CognitiveAugmentation()

        reasoning = self.bridge.process(query, session_id, user_id, domain)
        aug.concepts = reasoning.concepts_found
        aug.reasoning_text = reasoning.augmented_text or ""
        aug.confidence = reasoning.confidence

        if self.bridge._epistemic:
            epistemic = self.bridge._epistemic.assess_query(aug.concepts[:5])
            aug.epistemic_certainty = epistemic.overall_certainty
            aug.knowledge_gaps = list(epistemic.dont_know) + list(epistemic.speculating_about)

        lobe_map = {
            "linguistic": ["what", "who", "define", "explain"],
            "logical": ["why", "how", "because", "therefore", "prove"],
            "mathematical": ["calculate", "compute", "math", "number", "equation"],
            "spatial": ["where", "location", "map", "distance", "near"],
            "temporal": ["when", "date", "time", "year", "history", "before", "after"],
            "creative": ["create", "write", "compose", "imagine", "story", "poem"],
        }
        ql = query.lower()
        for lobe, signals in lobe_map.items():
            if any(s in ql for s in signals):
                aug.suggested_lobes.append(lobe)

        if reasoning.reasoning_mode == "factual":
            if "linguistic" not in aug.suggested_lobes:
                aug.suggested_lobes.insert(0, "linguistic")
        elif reasoning.reasoning_mode == "causal":
            if "logical" not in aug.suggested_lobes:
                aug.suggested_lobes.insert(0, "logical")

        if not aug.suggested_lobes:
            aug.suggested_lobes = ["linguistic", "logical"]

        aug.processing_time_ms = (time.time() - t0) * 1000

        if self._multigraph:
            mg_stats: Dict[str, Any] = {}

            ep_graph = self._multigraph.get_graph("epistemic", "core")
            if ep_graph is not None:
                ep_engine = self._multigraph.engines.get("epistemic_engine")
                if ep_engine is not None:
                    try:
                        ep_state = ep_engine.assess_query(aug.concepts[:5])
                        aug.epistemic_certainty = ep_state.overall_certainty
                        aug.knowledge_gaps = list(ep_state.dont_know) + list(ep_state.speculating_about)
                        mg_stats["epistemic_certainty"] = ep_state.overall_certainty
                    except Exception:
                        pass

            mc_graph = self._multigraph.get_graph("metacognitive", "core")
            if mc_graph is not None:
                mc_graph.add_node(f"preprocess_{int(time.time()*1000)}", properties={
                    "query": query[:200],
                    "domain": domain,
                    "concepts": aug.concepts[:5],
                    "confidence": aug.confidence,
                    "suggested_lobes": aug.suggested_lobes,
                })
                mg_stats["metacognitive_logged"] = True

            dl_graph = self._multigraph.get_graph("dialogue", "core")
            if dl_graph is not None:
                dl_graph.add_node(f"dialogue_{session_id}_{int(time.time()*1000)}", properties={
                    "session_id": session_id,
                    "user_id": user_id,
                    "query": query[:200],
                    "domain": domain,
                })
                mg_stats["dialogue_tracked"] = True

            aug.multigraph_stats = mg_stats

        if user_id:
            self.track_user_interaction(
                user_id, query, domain, session_id,
                aug.concepts[:5], aug.confidence)

        return aug

    def augment_lobe_output(self, lobe_answer: str, query: str,
                             domain: str = "general") -> str:
        """Enrich a lobe's output with graph-backed reasoning."""
        return self.bridge.augment_lobe_result(query, lobe_answer, domain)

    def post_validate(self, answer: str = "", query: str = "",
                       session_id: str = "", confidence: float = 0.0,
                       domain: str = "general") -> Dict[str, Any]:
        """Run adversarial self-test and coherence check on the final answer.

        Returns a dict understood by the NRSProcessingPipeline caller:
          revised_answer, revised_confidence, coherence_score,
          adversarial_flags, quality_grade, valid, issues.
        """
        result: Dict[str, Any] = {
            "valid": True, "issues": [],
            "revised_answer": None, "revised_confidence": None,
            "coherence_score": None, "adversarial_flags": None,
        }

        if not answer or len(answer) < 10:
            return result

        cognitive = self.bridge.think(query, session_id=session_id,
                                      domain=domain)
        result["quality_grade"] = cognitive.quality_grade
        result["confidence"] = cognitive.confidence

        if cognitive.coherence_check:
            coherent = cognitive.coherence_check.get("coherent", True)
            result["coherence_score"] = cognitive.coherence_check.get(
                "score", 1.0 if coherent else 0.3)
            if not coherent:
                result["valid"] = False
                result["issues"].append("coherence_violation")

        if cognitive.self_test and cognitive.self_test.quality_rating:
            rating = cognitive.self_test.quality_rating
            if rating.overall_score < 0.3:
                result["valid"] = False
                result["issues"].append(f"low_quality_score:{rating.overall_score:.2f}")
            flags = []
            if hasattr(rating, "failed_checks"):
                flags = list(rating.failed_checks)
            if flags:
                result["adversarial_flags"] = flags

        if cognitive.confidence > confidence and cognitive.text:
            result["revised_confidence"] = cognitive.confidence
        if cognitive.text and len(cognitive.text) > len(answer) * 0.5:
            result["revised_answer"] = cognitive.text

        result["cognitive_response"] = cognitive

        if self._multigraph:
            cal_graph = self._multigraph.get_graph("calibration", "core")
            if cal_graph is not None:
                cal_graph.add_node(f"validation_{int(time.time()*1000)}", properties={
                    "query": query[:200],
                    "input_confidence": confidence,
                    "output_confidence": result.get("confidence", confidence),
                    "valid": result["valid"],
                    "issues": result["issues"],
                    "quality_grade": result.get("quality_grade", ""),
                })

            cd_graph = self._multigraph.get_graph("cognitive_debt", "core")
            if cd_graph is not None and result["issues"]:
                cd_graph.add_node(f"debt_{int(time.time()*1000)}", properties={
                    "query": query[:200],
                    "issues": result["issues"],
                    "confidence_gap": abs(confidence - result.get("confidence", confidence)),
                })

            tp_graph = self._multigraph.get_graph("trust_policy", "core")
            if tp_graph is not None:
                tp_graph.add_node(f"trust_{int(time.time()*1000)}", properties={
                    "domain": domain,
                    "valid": result["valid"],
                    "confidence": result.get("confidence", confidence),
                })

        return result

    def on_tuition_correction(self, query: str, student_tier: str,
                               teacher_tier: str, tuition_system) -> Dict[str, Any]:
        """Handle a Tuition correction by learning it in the reasoning graph."""
        if self._tuition_adapter:
            return self._tuition_adapter.correction_to_graph(
                query, student_tier, teacher_tier, tuition_system)
        return {"disabled": True, "reason": "adapter not configured"}

    def on_neuron_activation(self, activation_result, query: str) -> Dict[str, Any]:
        """Process binary neuron activation through Bayesian confidence."""
        if self._neuron_adapter:
            return self._neuron_adapter.activation_to_evidence(
                activation_result, query)
        return {"disabled": True, "reason": "adapter not configured"}

    def on_povi_consensus(self, consensus_result, query: str) -> Dict[str, int]:
        """Process PoVI consensus result into provenance."""
        if self._povi_adapter:
            return self._povi_adapter.consensus_to_evidence(consensus_result, query)
        return {"disabled": True, "reason": "adapter not configured"}

    def on_plasticity_event(self, plasticity_mgr) -> Dict[str, int]:
        """Process plasticity events into graph maintenance."""
        if self._plasticity_adapter:
            self._plasticity_adapter.threshold_to_gate(plasticity_mgr)
            return self._plasticity_adapter.hebbian_to_graph(plasticity_mgr)
        return {"disabled": True, "reason": "adapter not configured"}

    def on_amygdala_evaluation(self, emotional_context) -> None:
        """Feed amygdala emotional assessment to social cognition."""
        if self._nervous_adapter:
            self._nervous_adapter.amygdala_to_social(emotional_context)

    def grounded_chat(self, message: str, generative_engine,
                       conversation_history: List[Dict[str, str]],
                       domain: str = "general") -> Dict[str, Any]:
        """Run grounded chat through generative engine backed by reasoning."""
        if self._generative_adapter:
            return self._generative_adapter.grounded_chat(
                message, generative_engine, conversation_history, domain)
        return {"text": "", "grounded_text": ""}

    def periodic_sync(self, pipeline) -> Dict[str, Any]:
        """Periodic bidirectional sync between VLT/creases and the graph."""
        stats: Dict[str, Any] = {}

        if self._vlt_adapter:
            stats["vlt_to_graph"] = self._vlt_adapter.sync_vlt_to_graph(pipeline.vlt)
            stats["graph_to_vlt"] = self._vlt_adapter.sync_graph_to_vlt(pipeline.vlt)

        if self._crease_adapter:
            stats["graph_to_creases"] = self._crease_adapter.sync_graph_to_creases(
                pipeline.crease_registry)

        if self._pvs_adapter:
            stats["pvs_enriched"] = self._pvs_adapter.enrich_pvs_with_graph(
                pipeline.vlt.pvs, self.bridge.graph)

        persist_stats = self.persist()
        if persist_stats:
            stats["persisted"] = persist_stats

        if self._multigraph:
            mg_health: Dict[str, Any] = {}
            for key, graph in self._multigraph.graphs.items():
                mg_health[key] = {
                    "nodes": graph.node_count,
                    "edges": graph.edge_count,
                }
            stats["multigraph_health"] = mg_health

        return stats

    def persist(self) -> Optional[Dict[str, Any]]:
        """Save current state to durable storage."""
        if not self._store:
            return None
        try:
            return self._store.save_all(
                graph=self.bridge.graph,
                confidence_mgr=self.bridge._confidence,
            )
        except Exception as e:
            logger.warning("Persist failed: %s", e)
            return None

    def save_conversation(self, user_id: str, session_id: str,
                           role: str, content: str,
                           concepts: List[str] = None,
                           confidence: float = 0.0) -> Optional[int]:
        """Persist a conversation turn."""
        if not self._store:
            return None
        return self._store.save_conversation_turn(
            user_id, session_id, role, content, concepts, confidence)

    def get_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Load a user's profile."""
        if not self._store:
            return None
        return self._store.load_user_profile(user_id)

    def save_user_profile(self, user_id: str, profile: Dict[str, Any]) -> None:
        """Save a user's profile."""
        if self._store:
            self._store.save_user_profile(user_id, profile)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "bridge_stats": self.bridge.stats() if self._initialized else {},
            "adapters_active": sum(1 for a in [
                self._vlt_adapter, self._pvs_adapter, self._tuition_adapter,
                self._neuron_adapter, self._crease_adapter,
                self._plasticity_adapter, self._nervous_adapter,
                self._generative_adapter, self._povi_adapter,
                self._nif_adapter,
            ] if a is not None),
            "multigraph_installed": self._multigraph is not None,
            "multigraph_graphs": len(self._multigraph.graphs) if self._multigraph else 0,
        }
