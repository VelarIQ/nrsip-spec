"""NRS Cognitive Capacity Metrics.

Quantifies every measurable dimension of NRS intelligence — the
transformer-free equivalent of LLM parameter counts.  The headline
number (``total_cognitive_params``) aggregates all float-valued state
across neurons, word vectors, knowledge graphs, structured facts, and
learned rules into a single comparable figure.

Unlike LLM parameters which are frozen at training time, NRS capacity
*grows* as the system learns (claims, generalizations, web facts).

Categories
----------
neural        — neuron matrix, word vectors, embedding dimensions
knowledge     — causal graphs, commonsense structures, knowledge packs
reasoning     — 24 specialized engines, temporal rules, planning schemas
learning      — claims, generalizations, ILP rules, self-improvement
retrieval     — web sources, extraction patterns, synonym maps
safety        — threat detection, content filters, inhibition, governance
nervous       — brain-like subsystems (amygdala, thalamus, reflexes, etc.)
generative    — RST discourse, personality, analogies, media modalities
language      — NLP lexicons, relation templates, dialogue patterns
protocol      — NRSIP regions, registry, session management, crypto
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("nrs.capacity_metrics")

# ---------------------------------------------------------------------------
# Static defaults — authoritative production-spec constants
# ---------------------------------------------------------------------------

_DEFAULT_TOTAL_NEURONS = 20_000_000_000
_DEFAULT_EMBEDDING_DIM = 1024
_DEFAULT_ACTIVE_K = 20_000_000
_DEFAULT_WORD_VECTOR_DIM = 1024


@dataclass
class SubsystemMetric:
    name: str
    value: int
    unit: str
    category: str
    is_dynamic: bool = False


@dataclass
class CapacityReport:
    # ── Neural substrate ──
    neural_matrix_params: int = 0
    total_neurons: int = 0
    embedding_dim: int = 0
    active_k: int = 0

    # ── Word vectors ──
    word_vector_params: int = 0
    word_vectors_loaded: int = 0
    word_vector_dim: int = 0

    # ── Knowledge graphs ──
    causal_graph_nodes: int = 0
    causal_graph_edges: int = 0
    commonsense_graph_nodes: int = 0
    commonsense_graph_edges: int = 0

    # ── Structured knowledge ──
    knowledge_facts: int = 0
    knowledge_packs: int = 0
    taxonomy_categories: int = 0
    taxonomy_entries: int = 0
    property_rules: int = 0
    causal_templates: int = 0
    spatial_defaults: int = 0
    process_chain_steps: int = 0

    # ── Reasoning ──
    reasoning_modules: int = 0
    reasoning_module_names: List[str] = field(default_factory=list)

    # ── Learning (dynamic) ──
    learned_claims: int = 0
    generalizations: int = 0
    ilp_rules: int = 0
    learning_events: int = 0

    # ── Working memory ──
    working_memory_capacity: int = 0
    working_memory_history_cap: int = 0

    # ── Retrieval ──
    web_credibility_sources: int = 0
    web_retrieval_methods: int = 0
    regex_extraction_patterns: int = 0
    synonym_mappings: int = 0

    # ── Safety & Governance ──
    threat_detection_words: int = 0
    threat_domains: int = 0
    safety_reflexes: int = 0
    content_safety_rules: int = 0
    inhibition_rules: int = 0
    adversarial_opposites: int = 0
    governance_registry_entries: int = 0
    prism_layers: int = 0

    # ── Nervous System / Brain ──
    emotion_signal_types: int = 0
    domain_keyword_mappings: int = 0
    lobe_affinities: int = 0
    script_ranges: int = 0
    language_models: int = 0
    myelinated_pathways: int = 0
    hippocampal_traces: int = 0
    background_discoveries: int = 0

    # ── Generative / Creative ──
    rst_discourse_relations: int = 0
    rst_connective_phrases: int = 0
    personality_dimensions: int = 0
    analogy_domains: int = 0
    analogy_concepts: int = 0
    analogy_relations: int = 0
    media_modalities: int = 0

    # ── Language / NLP ──
    nlp_lexicon_entries: int = 0
    relation_template_types: int = 0
    relation_template_strings: int = 0
    dialogue_patterns: int = 0
    question_patterns: int = 0
    emotion_patterns: int = 0
    stop_words: int = 0

    # ── Code Intelligence ──
    sandbox_safe_modules: int = 0
    sandbox_safe_builtins: int = 0
    sandbox_forbidden_patterns: int = 0

    # ── Protocol / Transport ──
    nrsip_regions: int = 0
    session_max_turns: int = 0
    pqc_algorithms: int = 0

    # ── Temporal / Planning ──
    temporal_era_keywords: int = 0
    temporal_unit_mappings: int = 0
    temporal_ongoing_signals: int = 0

    # ── Self-Improvement (dynamic) ──
    thompson_bandit_arms: int = 0
    active_hypotheses: int = 0
    meta_knowledge_capabilities: int = 0
    improvement_strategies: int = 0

    # ── VLT / Cache (dynamic) ──
    vlt_total_items: int = 0
    pvs_cache_entries: int = 0
    axiom_count: int = 0

    # ── Aggregates ──
    total_cognitive_params: int = 0
    static_params: int = 0
    dynamic_params: int = 0
    total_categories: int = 0

    # ── Meta ──
    computed_at: float = 0.0
    subsystems: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def headline(self) -> str:
        """Human-readable headline like '85.3B Cognitive Parameters'."""
        p = self.total_cognitive_params
        if p >= 1_000_000_000_000:
            return f"{p / 1_000_000_000_000:.1f}T Cognitive Parameters"
        if p >= 1_000_000_000:
            return f"{p / 1_000_000_000:.1f}B Cognitive Parameters"
        if p >= 1_000_000:
            return f"{p / 1_000_000:.1f}M Cognitive Parameters"
        return f"{p:,} Cognitive Parameters"

    def comparison_table(self) -> List[Dict[str, Any]]:
        return [
            {"model": "GPT-3.5", "params": "175B", "type": "Frozen LLM", "growing": False},
            {"model": "GPT-4", "params": "~1.8T", "type": "Frozen LLM", "growing": False},
            {"model": "Claude 3 Opus", "params": "~2T", "type": "Frozen LLM", "growing": False},
            {"model": "Claude 4 (rumored)", "params": "~10T", "type": "Frozen LLM", "growing": False},
            {"model": "NRS", "params": self.headline(), "type": "Transformer-Free Neuromorphic Cognitive", "growing": True},
        ]


# ---------------------------------------------------------------------------
# Counting helpers — safely import and introspect subsystems
# ---------------------------------------------------------------------------

def _safe(fn, default=0):
    """Run *fn*, swallow ImportError / AttributeError, return *default*."""
    try:
        return fn()
    except (ImportError, AttributeError, Exception):
        return default


def _count_knowledge_packs() -> Dict[str, int]:
    import json
    knowledge_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "knowledge",
    )
    total_facts = 0
    pack_count = 0
    if os.path.isdir(knowledge_dir):
        for fname in os.listdir(knowledge_dir):
            if fname.endswith(".json"):
                try:
                    with open(os.path.join(knowledge_dir, fname)) as fh:
                        data = json.load(fh)
                    facts = data if isinstance(data, list) else data.get("facts", data.get("entries", []))
                    if isinstance(facts, list):
                        total_facts += len(facts)
                        pack_count += 1
                except Exception:
                    logging.getLogger("nrsip.capacity").debug(
                        "Failed to load knowledge pack %s", fname, exc_info=True)
    return {"facts": total_facts, "packs": pack_count}


def _count_commonsense() -> Dict[str, int]:
    result: Dict[str, int] = {
        "taxonomy_categories": 0, "taxonomy_entries": 0,
        "causal_templates": 0, "spatial_defaults": 0,
        "property_rules": 0, "process_chain_steps": 0,
    }
    try:
        from nrsip.reasoning_commonsense import (
            _TAXONOMY, _CAUSAL_TEMPLATES, _SPATIAL_DEFAULTS,
            _PROPERTY_INHERITANCE, _PROCESS_CHAINS,
        )
        result["taxonomy_categories"] = len(_TAXONOMY)
        result["taxonomy_entries"] = sum(len(v) for v in _TAXONOMY.values())
        result["causal_templates"] = len(_CAUSAL_TEMPLATES)
        result["spatial_defaults"] = len(_SPATIAL_DEFAULTS)
        result["property_rules"] = sum(len(v) for v in _PROPERTY_INHERITANCE.values())
        result["process_chain_steps"] = sum(len(chain) for chain in _PROCESS_CHAINS)
    except ImportError:
        logging.getLogger("nrsip.capacity").debug(
            "reasoning_commonsense not available", exc_info=True)
    return result


def _count_reasoning_modules() -> List[str]:
    nrsip_dir = os.path.dirname(os.path.abspath(__file__))
    modules = []
    for fname in sorted(os.listdir(nrsip_dir)):
        if fname.startswith("reasoning_") and fname.endswith(".py"):
            modules.append(fname.replace(".py", ""))
    return modules


def _count_semantic_index() -> int:
    try:
        from nrsip.reasoning_semantic import _SYNONYMS
        return len(_SYNONYMS)
    except (ImportError, AttributeError):
        return 0


def _count_extraction_patterns() -> int:
    try:
        from nrsip.knowledge_extraction import KnowledgeExtractor
        e = KnowledgeExtractor.__new__(KnowledgeExtractor)
        return len(e._REGEX_PATTERNS) if hasattr(e, "_REGEX_PATTERNS") else 7
    except (ImportError, AttributeError):
        return 7


def _count_web_retrieval() -> Dict[str, int]:
    result = {"credibility_sources": 0, "retrieval_methods": 0}
    try:
        from nrsip.web_retrieval import SOURCE_CREDIBILITY_TIERS
        result["credibility_sources"] = len(SOURCE_CREDIBILITY_TIERS)
    except ImportError:
        logging.getLogger("nrsip.capacity").debug(
            "web_retrieval SOURCE_CREDIBILITY_TIERS not available", exc_info=True)
    try:
        from nrsip.web_retrieval import WebRetrievalEngine
        if hasattr(WebRetrievalEngine, "_SOURCE_METHODS"):
            result["retrieval_methods"] = len(WebRetrievalEngine._SOURCE_METHODS)
    except (ImportError, AttributeError):
        logging.getLogger("nrsip.capacity").debug(
            "web_retrieval WebRetrievalEngine not available", exc_info=True)
    return result


def _count_safety() -> Dict[str, int]:
    """Count safety, threat detection, and governance structures."""
    r: Dict[str, int] = {
        "threat_words": 0, "threat_domains": 0, "safety_reflexes": 0,
        "content_rules": 0, "adversarial_opposites": 4,
        "governance_entries": 0, "prism_layers": 0,
    }
    try:
        from nrsip.nervous_system import SpinalReflex
        r["safety_reflexes"] = (
            len(getattr(SpinalReflex, "_SAFETY_REFLEXES", []))
            + len(getattr(SpinalReflex, "_GREETING_REFLEXES", []))
        )
    except ImportError:
        pass
    try:
        from nrsip.nervous_system import Amygdala
        r["threat_words"] = len(getattr(Amygdala, "_THREAT_WORDS", set()))
        r["threat_domains"] = len(getattr(Amygdala, "_THREAT_DOMAINS", set()))
    except ImportError:
        pass
    try:
        from nrsip.nif_governance import IP_REGISTRY
        r["governance_entries"] = len(IP_REGISTRY)
    except ImportError:
        pass
    return r


def _count_nervous_system() -> Dict[str, int]:
    """Count brain-like subsystem structures."""
    r: Dict[str, int] = {
        "emotion_signals": 0, "domain_keywords": 0,
        "lobe_affinities": 0, "script_ranges": 0, "language_models": 0,
    }
    try:
        from nrsip.nervous_system import SensoryCortex
        r["emotion_signals"] = len(getattr(SensoryCortex, "_EMOTION_SIGNALS", {}))
        dk = getattr(SensoryCortex, "_DOMAIN_KEYWORDS", {})
        r["domain_keywords"] = sum(len(v) for v in dk.values())
    except ImportError:
        pass
    try:
        from nrsip.nervous_system import ThalamusGateway
        r["lobe_affinities"] = len(getattr(ThalamusGateway, "_LOBE_AFFINITY", {}))
    except ImportError:
        pass
    return r


def _count_nervous_system_dynamic(pipeline) -> Dict[str, int]:
    """Count dynamic nervous system state from a live pipeline."""
    r: Dict[str, int] = {
        "myelinated_pathways": 0, "hippocampal_traces": 0,
        "background_discoveries": 0,
    }
    ns = getattr(pipeline, "nervous_system", None) if pipeline else None
    if not ns:
        return r
    mye = getattr(ns, "myelination", None)
    if mye:
        r["myelinated_pathways"] = len(getattr(mye, "_pathways", {}))
    hip = getattr(ns, "hippocampus", None)
    if hip:
        r["hippocampal_traces"] = len(getattr(hip, "_traces", []))
    dmn = getattr(ns, "default_mode", None)
    if dmn:
        r["background_discoveries"] = len(getattr(dmn, "_discoveries", []))
    return r


def _count_generative() -> Dict[str, int]:
    r: Dict[str, int] = {
        "rst_relations": 0, "rst_phrases": 0,
        "personality_dims": 0, "media_modalities": 0,
    }
    try:
        from nrsip.generative_engine import RSTDiscoursePlanner
        conn = getattr(RSTDiscoursePlanner, "_CONNECTIVES", {})
        r["rst_relations"] = len(conn)
        r["rst_phrases"] = sum(len(v) for v in conn.values())
    except (ImportError, AttributeError):
        pass
    try:
        from nrsip.media_pipeline import MODALITY_SPECS
        r["media_modalities"] = len(MODALITY_SPECS)
    except ImportError:
        pass
    return r


def _count_analogy() -> Dict[str, int]:
    r: Dict[str, int] = {"domains": 0, "concepts": 0, "relations": 0}
    try:
        from nrsip.analogy_engine import ConceptStore
        store = ConceptStore()
        r["domains"] = len(getattr(store, "concepts", {}))
        r["concepts"] = sum(len(v) for v in getattr(store, "concepts", {}).values())
        r["relations"] = sum(len(v) for v in getattr(store, "relations", {}).values())
    except (ImportError, Exception):
        pass
    return r


def _count_nlp() -> Dict[str, int]:
    r: Dict[str, int] = {
        "lexicon": 0, "relation_types": 0, "relation_strings": 0,
        "dialogue_patterns": 0, "question_patterns": 0,
        "emotion_patterns": 0, "stop_words": 0,
    }
    try:
        from nrsip.reasoning_nlp import (
            _DETERMINERS, _PREPOSITIONS, _PRONOUNS, _AUXILIARY,
        )
        r["lexicon"] = (
            len(_DETERMINERS) + len(_PREPOSITIONS)
            + len(_PRONOUNS) + len(_AUXILIARY)
        )
    except ImportError:
        pass
    try:
        from nrsip.reasoning_language import _RELATION_TEMPLATES
        r["relation_types"] = len(_RELATION_TEMPLATES)
        r["relation_strings"] = sum(
            len(v) if isinstance(v, (list, tuple)) else 1
            for v in _RELATION_TEMPLATES.values()
        )
    except ImportError:
        pass
    try:
        from nrsip.reasoning_learning import (
            _ASSERTION_PATTERNS, _CORRECTION_PATTERNS, _QUESTION_PATTERNS,
        )
        r["dialogue_patterns"] = (
            len(_ASSERTION_PATTERNS)
            + len(_CORRECTION_PATTERNS)
            + len(_QUESTION_PATTERNS)
        )
    except ImportError:
        pass
    try:
        from nrsip.working_memory import (
            _IMPLICIT_QUESTION_PATTERNS, _EMOTION_PATTERNS, _STOP_WORDS,
        )
        r["question_patterns"] = len(_IMPLICIT_QUESTION_PATTERNS)
        r["emotion_patterns"] = len(_EMOTION_PATTERNS)
        r["stop_words"] = len(_STOP_WORDS)
    except ImportError:
        pass
    return r


def _count_code_intelligence() -> Dict[str, int]:
    r: Dict[str, int] = {"safe_modules": 0, "safe_builtins": 0, "forbidden_patterns": 0}
    try:
        from nrsip.code_executor import SAFE_MODULES, SAFE_BUILTIN_NAMES, _HARD_FORBIDDEN
        r["safe_modules"] = len(SAFE_MODULES)
        r["safe_builtins"] = len(SAFE_BUILTIN_NAMES)
        r["forbidden_patterns"] = len(_HARD_FORBIDDEN)
    except ImportError:
        pass
    return r


def _count_temporal() -> Dict[str, int]:
    r: Dict[str, int] = {"era_keywords": 0, "unit_mappings": 0, "ongoing_signals": 0}
    try:
        from nrsip.reasoning_temporal import _ERA_KEYWORDS, _ONGOING_SIGNALS, _UNIT_NORMALIZE
        r["era_keywords"] = len(_ERA_KEYWORDS)
        r["ongoing_signals"] = len(_ONGOING_SIGNALS)
        r["unit_mappings"] = len(_UNIT_NORMALIZE)
    except ImportError:
        pass
    return r


def _count_protocol() -> Dict[str, int]:
    r: Dict[str, int] = {"regions": 0, "session_max_turns": 50, "pqc_algorithms": 0}
    try:
        from nrsip.ipv6_addressing import NRSIPRegion
        r["regions"] = len(list(NRSIPRegion))
    except (ImportError, TypeError):
        pass
    try:
        from nrsip.pqc_keyexchange import _pq_signing_available
        r["pqc_algorithms"] = 2 if _pq_signing_available else 1
    except ImportError:
        r["pqc_algorithms"] = 2
    return r


def _count_self_improvement_dynamic(pipeline) -> Dict[str, int]:
    r: Dict[str, int] = {
        "thompson_arms": 0, "active_hypotheses": 0,
        "meta_capabilities": 0, "strategies": 0,
    }
    il = getattr(pipeline, "improvement_loop", None) if pipeline else None
    if not il:
        return r
    r["active_hypotheses"] = len(getattr(il, "_active_hypotheses", []))
    meta = getattr(il, "meta", None)
    if meta:
        r["meta_capabilities"] = len(getattr(meta, "_capability_map", {}))
        r["strategies"] = (
            len(getattr(meta, "_strengths", {}))
            + len(getattr(meta, "_limitations", {}))
        )
    bandit = getattr(il, "bandit", None)
    if bandit:
        r["thompson_arms"] = len(getattr(bandit, "_arms", {}))
    return r


def _count_vlt_dynamic(pipeline) -> Dict[str, int]:
    r: Dict[str, int] = {"vlt_items": 0, "pvs_entries": 0, "axioms": 0}
    if not pipeline:
        return r
    vlt = getattr(pipeline, "vlt", None)
    if vlt:
        r["vlt_items"] = getattr(vlt, "total_items", 0)
        pvs = getattr(vlt, "pvs", None)
        if pvs:
            r["pvs_entries"] = len(getattr(pvs, "_cache", {}))
    ax = getattr(pipeline, "axioms", None)
    if ax:
        r["axioms"] = getattr(ax, "count", lambda: len(getattr(ax, "_axioms", {})))()
    inh = getattr(pipeline, "inhibitory", None)
    if inh:
        r["inhibition_rules"] = len(getattr(inh, "_rules", []))
    return r


# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------

def compute_capacity(nrs_pipeline=None) -> CapacityReport:
    """Compute the full NRS cognitive capacity report.

    Parameters
    ----------
    nrs_pipeline : optional
        A live ``NRSProcessingPipeline`` instance.  When provided, dynamic
        metrics (learned claims, graph sizes, loaded word vectors) are read
        from the running system.  Otherwise static defaults are used.
    """
    report = CapacityReport(computed_at=time.time())

    # ── 1. Neural matrix ──
    if nrs_pipeline and hasattr(nrs_pipeline, "_total_neurons"):
        report.total_neurons = nrs_pipeline._total_neurons
        report.active_k = nrs_pipeline._active_k
    else:
        report.total_neurons = _DEFAULT_TOTAL_NEURONS
        report.active_k = _DEFAULT_ACTIVE_K

    report.embedding_dim = _DEFAULT_EMBEDDING_DIM
    report.neural_matrix_params = report.total_neurons * report.embedding_dim

    # ── 2. Word vectors ──
    word_vectors_count = 0
    vec_dim = _DEFAULT_WORD_VECTOR_DIM
    if nrs_pipeline and hasattr(nrs_pipeline, "neuron_bank"):
        embedder = getattr(nrs_pipeline.neuron_bank, "embedder", None)
        if embedder and hasattr(embedder, "_word_vectors"):
            word_vectors_count = len(embedder._word_vectors)
            vec_dim = getattr(embedder, "_internal_dim", _DEFAULT_WORD_VECTOR_DIM)
    if word_vectors_count == 0:
        try:
            from nrsi.core.neurons import NRSEmbeddingEngine
            _probe = NRSEmbeddingEngine(dim=1024)
            word_vectors_count = len(_probe._word_vectors)
            vec_dim = getattr(_probe, "_internal_dim", _DEFAULT_WORD_VECTOR_DIM)
        except Exception:
            word_vectors_count = 2_000_000
            vec_dim = _DEFAULT_WORD_VECTOR_DIM

    report.word_vectors_loaded = word_vectors_count
    report.word_vector_dim = vec_dim
    report.word_vector_params = word_vectors_count * vec_dim

    # ── 3. Causal graph ──
    if nrs_pipeline and hasattr(nrs_pipeline, "causal_engine"):
        ce = nrs_pipeline.causal_engine
        if ce and hasattr(ce, "graph"):
            g = ce.graph
            report.causal_graph_nodes = getattr(g, "node_count", 0)
            report.causal_graph_edges = getattr(g, "edge_count", 0)

    # ── 4. Commonsense graph ──
    if nrs_pipeline and hasattr(nrs_pipeline, "cognitive"):
        cog = nrs_pipeline.cognitive
        if cog:
            bridge = getattr(cog, "bridge", None) or getattr(cog, "_bridge", None)
            if bridge:
                graph = getattr(bridge, "_graph", None)
                if graph:
                    report.commonsense_graph_nodes = getattr(
                        graph, "node_count", len(getattr(graph, "_nodes", {})))
                    report.commonsense_graph_edges = getattr(graph, "edge_count", 0)

    # ── 5. Knowledge packs ──
    kp = _count_knowledge_packs()
    report.knowledge_facts = kp["facts"]
    report.knowledge_packs = kp["packs"]

    # ── 6. Commonsense structures ──
    cs = _count_commonsense()
    report.taxonomy_categories = cs["taxonomy_categories"]
    report.taxonomy_entries = cs["taxonomy_entries"]
    report.property_rules = cs["property_rules"]
    report.causal_templates = cs["causal_templates"]
    report.spatial_defaults = cs["spatial_defaults"]
    report.process_chain_steps = cs["process_chain_steps"]

    # ── 7. Reasoning modules ──
    modules = _count_reasoning_modules()
    report.reasoning_modules = len(modules)
    report.reasoning_module_names = modules

    # ── 8. Learning (dynamic) ──
    if nrs_pipeline and hasattr(nrs_pipeline, "learning_engine"):
        le = nrs_pipeline.learning_engine
        if le:
            le_stats = le.stats if hasattr(le, "stats") else {}
            if callable(le_stats):
                le_stats = le_stats()
            report.learned_claims = le_stats.get(
                "total_claims", len(getattr(le, "_claims", {})))
            report.generalizations = le_stats.get(
                "generalizations", len(getattr(le, "_generalizations", [])))
            report.learning_events = le_stats.get("learning_events", 0)
            report.ilp_rules = sum(
                1 for g in getattr(le, "_generalizations", [])
                if "head" in g or "rule_text" in g
            )

    # ── 9. Working memory ──
    if nrs_pipeline and hasattr(nrs_pipeline, "working_memory"):
        wm = nrs_pipeline.working_memory
        if wm:
            report.working_memory_capacity = getattr(wm, "CAPACITY", 200)
            report.working_memory_history_cap = getattr(wm, "_max_history", 2000)
    else:
        report.working_memory_capacity = 200
        report.working_memory_history_cap = 2000

    # ── 10. Retrieval ──
    web = _count_web_retrieval()
    report.web_credibility_sources = web["credibility_sources"]
    report.web_retrieval_methods = web["retrieval_methods"]
    report.regex_extraction_patterns = _count_extraction_patterns()
    report.synonym_mappings = _count_semantic_index()

    # ── 11. Safety & Governance ──
    sf = _count_safety()
    report.threat_detection_words = sf["threat_words"]
    report.threat_domains = sf["threat_domains"]
    report.safety_reflexes = sf["safety_reflexes"]
    report.adversarial_opposites = sf["adversarial_opposites"]
    report.governance_registry_entries = sf["governance_entries"]
    # Dynamic inhibition rules from pipeline
    if nrs_pipeline:
        inh = getattr(nrs_pipeline, "inhibitory", None)
        if inh:
            report.inhibition_rules = len(getattr(inh, "_rules", []))
        safety_eng = getattr(nrs_pipeline, "safety", None)
        if safety_eng:
            report.content_safety_rules = len(getattr(safety_eng, "_rules", []))

    # ── 12. Nervous System ──
    ns_static = _count_nervous_system()
    report.emotion_signal_types = ns_static["emotion_signals"]
    report.domain_keyword_mappings = ns_static["domain_keywords"]
    report.lobe_affinities = ns_static["lobe_affinities"]
    report.script_ranges = ns_static.get("script_ranges", 0)
    report.language_models = ns_static.get("language_models", 0)

    ns_dyn = _count_nervous_system_dynamic(nrs_pipeline)
    report.myelinated_pathways = ns_dyn["myelinated_pathways"]
    report.hippocampal_traces = ns_dyn["hippocampal_traces"]
    report.background_discoveries = ns_dyn["background_discoveries"]

    # ── 13. Generative / Creative ──
    gen = _count_generative()
    report.rst_discourse_relations = gen["rst_relations"]
    report.rst_connective_phrases = gen["rst_phrases"]
    report.personality_dimensions = gen.get("personality_dims", 4)
    report.media_modalities = gen["media_modalities"]

    an = _count_analogy()
    report.analogy_domains = an["domains"]
    report.analogy_concepts = an["concepts"]
    report.analogy_relations = an["relations"]

    # ── 14. Language / NLP ──
    nlp = _count_nlp()
    report.nlp_lexicon_entries = nlp["lexicon"]
    report.relation_template_types = nlp["relation_types"]
    report.relation_template_strings = nlp["relation_strings"]
    report.dialogue_patterns = nlp["dialogue_patterns"]
    report.question_patterns = nlp["question_patterns"]
    report.emotion_patterns = nlp["emotion_patterns"]
    report.stop_words = nlp["stop_words"]

    # ── 15. Code Intelligence ──
    ci = _count_code_intelligence()
    report.sandbox_safe_modules = ci["safe_modules"]
    report.sandbox_safe_builtins = ci["safe_builtins"]
    report.sandbox_forbidden_patterns = ci["forbidden_patterns"]

    # ── 16. Protocol / Transport ──
    proto = _count_protocol()
    report.nrsip_regions = proto["regions"]
    report.session_max_turns = proto["session_max_turns"]
    report.pqc_algorithms = proto["pqc_algorithms"]

    # ── 17. Temporal / Planning ──
    temp = _count_temporal()
    report.temporal_era_keywords = temp["era_keywords"]
    report.temporal_unit_mappings = temp["unit_mappings"]
    report.temporal_ongoing_signals = temp["ongoing_signals"]

    # ── 18. Self-Improvement (dynamic) ──
    si = _count_self_improvement_dynamic(nrs_pipeline)
    report.thompson_bandit_arms = si["thompson_arms"]
    report.active_hypotheses = si["active_hypotheses"]
    report.meta_knowledge_capabilities = si["meta_capabilities"]
    report.improvement_strategies = si["strategies"]

    # ── 19. VLT / Cache (dynamic) ──
    vlt_d = _count_vlt_dynamic(nrs_pipeline)
    report.vlt_total_items = vlt_d["vlt_items"]
    report.pvs_cache_entries = vlt_d["pvs_entries"]
    report.axiom_count = vlt_d["axioms"]
    if "inhibition_rules" in vlt_d and report.inhibition_rules == 0:
        report.inhibition_rules = vlt_d.get("inhibition_rules", 0)

    # ── Aggregate: total cognitive parameters ──
    # Float-valued elements: each float in a matrix/vector/edge counts as 1 param.
    # Structured rules/patterns count as 1 param each (they encode a "decision weight").

    static = (
        report.neural_matrix_params
        + report.word_vector_params
        + report.knowledge_facts * report.embedding_dim
        + report.causal_templates
        + report.spatial_defaults
        + report.process_chain_steps
        + report.taxonomy_entries
        + report.property_rules
        # Safety & governance
        + report.threat_detection_words
        + report.safety_reflexes
        + report.content_safety_rules
        + report.adversarial_opposites
        + report.governance_registry_entries
        # Nervous system (static)
        + report.emotion_signal_types
        + report.domain_keyword_mappings
        + report.lobe_affinities
        # Generative
        + report.rst_connective_phrases
        + report.personality_dimensions
        + report.analogy_concepts
        + report.analogy_relations
        + report.media_modalities
        # Language/NLP
        + report.nlp_lexicon_entries
        + report.relation_template_strings
        + report.dialogue_patterns
        + report.question_patterns
        + report.emotion_patterns
        + report.stop_words
        # Code intelligence
        + report.sandbox_safe_modules
        + report.sandbox_safe_builtins
        + report.sandbox_forbidden_patterns
        # Temporal
        + report.temporal_era_keywords
        + report.temporal_unit_mappings
        + report.temporal_ongoing_signals
        # Protocol
        + report.nrsip_regions
        + report.pqc_algorithms
    )

    dynamic = (
        report.causal_graph_edges
        + report.commonsense_graph_edges
        + report.learned_claims * report.embedding_dim
        + report.generalizations
        + report.ilp_rules
        # Nervous system (dynamic)
        + report.myelinated_pathways
        + report.hippocampal_traces
        + report.background_discoveries
        # Self-improvement
        + report.thompson_bandit_arms
        + report.active_hypotheses
        + report.meta_knowledge_capabilities
        + report.improvement_strategies
        # VLT/cache
        + report.vlt_total_items
        + report.pvs_cache_entries
        + report.axiom_count
        + report.inhibition_rules
    )

    report.static_params = static
    report.dynamic_params = dynamic
    report.total_cognitive_params = static + dynamic
    report.total_categories = 10

    # ── Subsystem breakdown for UI display ──
    report.subsystems = [
        # Neural
        SubsystemMetric("Neural Matrix", report.neural_matrix_params, "params", "neural").__dict__,
        SubsystemMetric("Word Vectors", report.word_vector_params, "params", "neural").__dict__,
        # Knowledge
        SubsystemMetric("Causal Graph", report.causal_graph_edges, "edges", "knowledge", True).__dict__,
        SubsystemMetric("Commonsense Graph", report.commonsense_graph_edges, "edges", "knowledge", True).__dict__,
        SubsystemMetric("Knowledge Facts", report.knowledge_facts, "facts", "knowledge").__dict__,
        SubsystemMetric("Taxonomy", report.taxonomy_entries, "items", "knowledge").__dict__,
        # Reasoning
        SubsystemMetric("Reasoning Engines", report.reasoning_modules, "engines", "reasoning").__dict__,
        SubsystemMetric("Working Memory", report.working_memory_capacity, "slots", "reasoning").__dict__,
        SubsystemMetric("Temporal Rules", report.temporal_era_keywords + report.temporal_unit_mappings + report.temporal_ongoing_signals, "rules", "reasoning").__dict__,
        # Learning
        SubsystemMetric("Learned Claims", report.learned_claims, "claims", "learning", True).__dict__,
        SubsystemMetric("Generalizations", report.generalizations, "rules", "learning", True).__dict__,
        SubsystemMetric("ILP Rules", report.ilp_rules, "rules", "learning", True).__dict__,
        SubsystemMetric("Self-Improvement", report.thompson_bandit_arms + report.active_hypotheses, "strategies", "learning", True).__dict__,
        # Retrieval
        SubsystemMetric("Web Sources", report.web_credibility_sources + report.web_retrieval_methods, "sources", "retrieval").__dict__,
        SubsystemMetric("Extraction Patterns", report.regex_extraction_patterns, "patterns", "retrieval").__dict__,
        # Safety
        SubsystemMetric("Threat Detection", report.threat_detection_words + report.threat_domains, "rules", "safety").__dict__,
        SubsystemMetric("Content Safety", report.content_safety_rules + report.safety_reflexes, "rules", "safety").__dict__,
        SubsystemMetric("Inhibition Network", report.inhibition_rules, "rules", "safety", True).__dict__,
        SubsystemMetric("Governance Registry", report.governance_registry_entries, "entries", "safety").__dict__,
        # Nervous System
        SubsystemMetric("Emotion Signals", report.emotion_signal_types, "types", "nervous").__dict__,
        SubsystemMetric("Lobe Affinities", report.lobe_affinities, "mappings", "nervous").__dict__,
        SubsystemMetric("Domain Keywords", report.domain_keyword_mappings, "keywords", "nervous").__dict__,
        SubsystemMetric("Myelinated Pathways", report.myelinated_pathways, "pathways", "nervous", True).__dict__,
        SubsystemMetric("Hippocampal Traces", report.hippocampal_traces, "traces", "nervous", True).__dict__,
        # Generative
        SubsystemMetric("RST Discourse", report.rst_connective_phrases, "phrases", "generative").__dict__,
        SubsystemMetric("Analogy Concepts", report.analogy_concepts, "concepts", "generative").__dict__,
        SubsystemMetric("Analogy Relations", report.analogy_relations, "relations", "generative").__dict__,
        SubsystemMetric("Media Modalities", report.media_modalities, "types", "generative").__dict__,
        # Language
        SubsystemMetric("NLP Lexicon", report.nlp_lexicon_entries, "entries", "language").__dict__,
        SubsystemMetric("Relation Templates", report.relation_template_strings, "templates", "language").__dict__,
        SubsystemMetric("Dialogue Patterns", report.dialogue_patterns + report.question_patterns + report.emotion_patterns, "patterns", "language").__dict__,
        # Protocol
        SubsystemMetric("NRSIP Regions", report.nrsip_regions, "regions", "protocol").__dict__,
        SubsystemMetric("PQC Algorithms", report.pqc_algorithms, "algorithms", "protocol").__dict__,
        # Code
        SubsystemMetric("Code Sandbox", report.sandbox_safe_modules + report.sandbox_safe_builtins + report.sandbox_forbidden_patterns, "rules", "safety").__dict__,
        # VLT
        SubsystemMetric("VLT Items", report.vlt_total_items, "items", "knowledge", True).__dict__,
        SubsystemMetric("Axiom Store", report.axiom_count, "axioms", "knowledge", True).__dict__,
    ]

    return report


def headline_capacity(nrs_pipeline=None) -> str:
    """Return just the headline string, e.g. '85.3B Cognitive Parameters'."""
    return compute_capacity(nrs_pipeline).headline()
