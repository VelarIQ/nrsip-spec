"""NRS Nervous System — Brain-like subsystems for the NRS processing pipeline.

Implements the biological analogs that make NRS operate like the human brain
and nervous system:

  Sensory Cortex      — hierarchical input parsing into structured Percept
  Thalamus Gateway    — attention-based lobe routing / salience filtering
  Amygdala            — emotional valence scoring, urgency/threat detection
  Neurotransmitter    — global neuromodulatory state (arousal, exploration, caution)
  Myelination Tracker — pathway strengthening for frequently successful routes
  Hippocampal Replay  — memory consolidation (L2→L3→L4 promotion)
  Cerebellum          — prediction-error correction loop
  Motor Cortex        — structured output planning (plan → sections → verbalize)
  Spinal Reflex       — ultra-fast pre-cortical pattern match
  Predictive Coding   — top-down prediction vs bottom-up input comparison
  Default Mode Network— background pattern discovery during idle
  Synaptic Pruner     — removal of low-use, low-confidence patterns

Patent-covered: NRS nervous system architecture, brain-like processing pipeline.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("nrs.nervous_system")


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Sensory Cortex — hierarchical input parsing
# ═══════════════════════════════════════════════════════════════════════════════

class EmotionalTone(str, Enum):
    NEUTRAL = "neutral"
    CURIOUS = "curious"
    URGENT = "urgent"
    ANXIOUS = "anxious"
    FRUSTRATED = "frustrated"
    JOYFUL = "joyful"
    ANALYTICAL = "analytical"
    CREATIVE = "creative"
    EXCITED = "excited"
    CONFUSED = "confused"


@dataclass
class Percept:
    """Structured sensory representation — the brain's internal model of the query."""
    raw_text: str
    entities: List[str]
    intent: str
    domain: str
    emotional_tone: EmotionalTone
    salience: float              # 0-1: how attention-worthy
    complexity: float            # 0-1: cognitive load required
    urgency: float               # 0-1: time pressure
    abstractness: float          # 0-1: concrete vs abstract
    familiarity: float           # 0-1: how well-known the topic is (from past VLT hits)
    key_concepts: List[str]
    query_type: str              # factual, procedural, creative, social, meta
    word_count: int
    has_negation: bool
    has_question: bool
    temporal_reference: str      # past, present, future, none
    specificity: float           # 0-1: how precise the query is
    user_sophistication: float   # 0-1: inferred reading/vocab level (0=child, 1=expert)


class SensoryCortex:
    """Hierarchical input parsing — transforms raw text into a structured Percept.

    Mimics the visual/auditory cortex hierarchy:
      V1/A1  → low-level features (words, punctuation, length)
      V2/A2  → patterns (entities, intent markers, emotional cues)
      V4/Belt → complex features (domain, abstractness, familiarity)
      IT/STS  → full object recognition (complete Percept)
    """

    _ENTITY_PATTERN = re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b')
    _DATE_PATTERN = re.compile(r'\b(?:\d{4}|\d{1,2}/\d{1,2}/\d{2,4}|'
                               r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{1,2})\b')
    _NUMBER_PATTERN = re.compile(r'\b\d+(?:\.\d+)?%?\b')

    _EMOTION_SIGNALS = {
        "urgent": (["urgent", "emergency", "immediately", "asap", "critical", "help",
                    "dying", "broken", "failing", "crash"], 0.9),
        "anxious": (["worried", "concerned", "afraid", "scared", "nervous", "unsure",
                     "confused", "lost", "stuck", "don't understand",
                     "catastrophizing", "interview tomorrow", "worried about",
                     "nervous about", "dreading", "can't stop thinking"], 0.7),
        "frustrated": (["why won't", "still not", "doesn't work", "broken again",
                        "tried everything", "impossible", "ridiculous", "annoying",
                        "still don't", "still doesn't", "three times",
                        "explained this", "keeps happening", "not working again",
                        "doesn't match"], 0.8),
        "curious": (["wondering", "curious", "interested", "fascinating", "how does",
                     "what if", "could you", "tell me about"], 0.5),
        "joyful": (["amazing", "wonderful", "love", "excited", "great", "awesome",
                    "brilliant", "fantastic", "perfect"], 0.3),
        "creative": (["imagine", "create", "design", "invent", "write", "compose",
                      "brainstorm", "story", "poem"], 0.4),
        "analytical": (["analyze", "compare", "evaluate", "measure", "calculate",
                        "prove", "derive", "optimize",
                        "proof strategy", "outline a proof", "analyze this",
                        "break down", "systematic", "methodology",
                        "framework for"], 0.4),
        "excited": (["got funding", "changes everything", "amazing news",
                     "breakthrough", "finally worked", "we did it",
                     "incredible"], 0.6),
        "confused": (["contradicts", "doesn't make sense", "i'm lost",
                      "makes no sense", "conflicting", "inconsistent"], 0.7),
    }

    _DOMAIN_KEYWORDS: Dict[str, List[str]] = {
        "science": ["atom", "molecule", "physics", "chemistry", "biology", "quantum",
                    "gravity", "evolution", "dna", "energy", "relativity", "particle"],
        "technology": ["computer", "software", "algorithm", "network", "encryption",
                      "machine learning", "database", "api", "cloud", "neural network"],
        "mathematics": ["equation", "theorem", "proof", "calculus", "algebra",
                       "geometry", "probability", "matrix", "polynomial"],
        "history": ["war", "century", "empire", "revolution", "ancient", "civilization",
                   "dynasty", "treaty", "independence"],
        "literature": ["novel", "poem", "author", "shakespeare", "fiction", "narrative",
                      "literary", "prose", "verse", "metaphor"],
        "philosophy": ["ethics", "epistemology", "metaphysics", "existentialism",
                      "consciousness", "free will", "morality"],
        "medicine": ["diagnosis", "treatment", "disease", "surgery", "patient",
                    "symptom", "drug", "cancer", "immune"],
        "telecom": ["cell tower", "antenna", "5g", "4g", "lte", "3gpp", "ericsson", "nokia", "base station",
                    "spectrum", "frequency band", "mimo", "beamforming", "handover", "roaming",
                    "rrc", "nas", "ran", "core network", "backhaul", "fronthaul", "odu", "oru",
                    "network slicing", "nr", "enb", "gnb", "carrier aggregation", "rsrp", "rsrq",
                    "sinr", "throughput", "latency", "packet loss", "qos", "volte", "vonr",
                    "drive test", "oss", "fault isolation", "alarm", "kpi", "cqi", "bler",
                    "interference", "coverage", "capacity", "optimization", "rf planning",
                    "propagation", "path loss", "shadow fading", "tilt", "azimuth", "sector"],
    }

    def parse(self, text: str, pvs_familiarity: float = 0.0) -> Percept:
        """V1→V2→V4→IT hierarchy: raw text → structured percept."""
        ql = text.lower()
        words = text.split()
        word_count = len(words)

        # V1: Low-level features
        has_question = "?" in text or any(
            ql.startswith(w) for w in ("what", "who", "where", "when", "why", "how", "is", "are", "can", "do"))
        has_negation = any(w in ql for w in ("not", "n't", "never", "no", "none", "neither", "without"))

        # V2: Entity extraction + intent markers
        entities = [e for e in self._ENTITY_PATTERN.findall(text) if len(e) > 2]
        dates = self._DATE_PATTERN.findall(text)
        numbers = self._NUMBER_PATTERN.findall(text)

        # V4: Intent classification
        intent = self._classify_intent(ql)
        query_type = self._classify_query_type(ql, intent)

        # V4: Domain detection
        domain = self._detect_domain(ql)

        # V4: Emotional tone
        emotional_tone = self._detect_emotion(ql)

        # IT: High-level features
        temporal = self._detect_temporal(ql)
        abstractness = self._score_abstractness(ql, entities, numbers)
        specificity = self._score_specificity(entities, numbers, dates, word_count)

        # IT: Salience = urgency * novelty * specificity
        urgency = self._score_urgency(ql, emotional_tone)
        novelty = 1.0 - pvs_familiarity
        salience = min(1.0, (urgency * 0.3 + novelty * 0.4 + specificity * 0.3))

        # IT: Complexity
        complexity = min(1.0, (
            word_count / 30.0 * 0.2 +
            len(entities) / 5.0 * 0.2 +
            abstractness * 0.3 +
            (0.3 if has_negation else 0.0)
        ))

        key_concepts = self._extract_key_concepts(text, entities)

        user_sophistication = self._estimate_sophistication(
            text, words, entities, domain,
            complexity=complexity, abstractness=abstractness)

        return Percept(
            raw_text=text,
            entities=entities,
            intent=intent,
            domain=domain,
            emotional_tone=emotional_tone,
            salience=salience,
            complexity=complexity,
            urgency=urgency,
            abstractness=abstractness,
            familiarity=pvs_familiarity,
            key_concepts=key_concepts,
            query_type=query_type,
            word_count=word_count,
            has_negation=has_negation,
            has_question=has_question,
            temporal_reference=temporal,
            specificity=specificity,
            user_sophistication=user_sophistication,
        )

    _CODE_SIGNALS = frozenset({
        "function", "class", "method", "script", "program", "code",
        "implement", "algorithm", "api", "endpoint", "module",
        "python", "javascript", "typescript", "rust", "golang", "java",
        "swift", "kotlin", "c++", "ruby", "sql", "html", "css",
        "regex", "refactor", "debug", "unittest", "test case",
        "decorator", "generator", "async", "coroutine",
    })

    def _classify_intent(self, ql: str) -> str:
        if any(w in ql for w in ("what is", "what are", "define", "tell me about")):
            return "define"
        if any(w in ql for w in ("how do", "how does", "how to", "how can")):
            return "explain_mechanism"
        if any(w in ql for w in ("why is", "why do", "explain why")):
            return "explain_cause"
        if any(w in ql for w in ("compare", "versus", "vs", "difference")):
            return "compare"

        _words = set(ql.split())
        _has_code_signal = bool(_words & self._CODE_SIGNALS)
        if _has_code_signal and any(w in ql for w in ("write", "create", "implement", "build", "make")):
            return "code"

        if any(w in ql for w in ("write", "compose", "create", "imagine", "poem", "story")):
            return "create"
        if any(w in ql for w in ("calculate", "compute", "solve")):
            return "compute"
        if any(w in ql for w in ("list", "name", "enumerate", "give me")):
            return "list"
        return "general"

    def _classify_query_type(self, ql: str, intent: str) -> str:
        if intent in ("define", "explain_mechanism", "explain_cause", "compare", "list"):
            return "factual"
        if intent in ("compute", "code"):
            return "procedural"
        if intent == "create":
            return "creative"
        if any(w in ql for w in ("feel", "think", "believe", "opinion", "should i")):
            return "social"
        return "factual"

    def _detect_domain(self, ql: str) -> str:
        best, best_score = "general", 0
        for domain, keywords in self._DOMAIN_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in ql)
            if score > best_score:
                best, best_score = domain, score
        return best

    def _detect_emotion(self, ql: str) -> EmotionalTone:
        best_tone, best_score = EmotionalTone.NEUTRAL, 0.0
        for tone_name, (signals, weight) in self._EMOTION_SIGNALS.items():
            hits = sum(1 for s in signals if s in ql)
            score = hits * weight
            if score > best_score:
                best_tone = EmotionalTone(tone_name)
                best_score = score
        return best_tone

    def _detect_temporal(self, ql: str) -> str:
        past = sum(1 for w in ("was", "were", "did", "had", "ago", "history", "ancient",
                               "formerly", "previous") if w in ql)
        future = sum(1 for w in ("will", "future", "tomorrow", "upcoming", "next",
                                 "predict", "forecast") if w in ql)
        if past > future:
            return "past"
        if future > past:
            return "future"
        return "present" if any(w in ql for w in ("is", "are", "now", "current")) else "none"

    def _score_abstractness(self, ql: str, entities: List[str], numbers: List[str]) -> float:
        concrete_signals = len(entities) + len(numbers)
        abstract_words = sum(1 for w in ("concept", "theory", "idea", "principle",
                                         "nature", "essence", "meaning", "truth",
                                         "existence", "consciousness", "reality",
                                         "freedom", "justice", "beauty") if w in ql)
        if concrete_signals + abstract_words == 0:
            return 0.5
        return min(1.0, abstract_words / max(1, concrete_signals + abstract_words))

    def _score_specificity(self, entities: List[str], numbers: List[str],
                           dates: List[str], word_count: int) -> float:
        specifics = len(entities) + len(numbers) + len(dates)
        return min(1.0, specifics / max(1, word_count / 3))

    def _score_urgency(self, ql: str, tone: EmotionalTone) -> float:
        if tone == EmotionalTone.URGENT:
            return 0.95
        if tone == EmotionalTone.ANXIOUS:
            return 0.7
        if tone == EmotionalTone.FRUSTRATED:
            return 0.6
        return 0.3

    _ADVANCED_VOCAB = frozenset({
        "epistemological", "ontological", "heuristic", "paradigm", "axiomatic",
        "stochastic", "asymptotic", "isomorphic", "endogenous", "exogenous",
        "heterogeneous", "deterministic", "probabilistic", "morphological",
        "dialectical", "empirical", "phenomenological", "transcendental",
        "hermeneutic", "teleological", "deontological", "utilitarian",
        "algorithm", "polynomial", "derivative", "integral", "eigenvalue",
        "regression", "covariance", "homomorphism", "topological",
        "cryptocurrency", "blockchain", "infrastructure", "architecture",
        "microservices", "containerization", "kubernetes", "observability",
        "idempotent", "concurrency", "mutex", "semaphore",
    })

    _SIMPLE_MARKERS = frozenset({
        "hi", "hey", "hello", "ok", "yes", "no", "yep", "nope", "cool",
        "wow", "lol", "idk", "pls", "plz", "thx", "ty", "omg", "bruh",
        "like", "stuff", "thing", "thingy", "dunno", "gonna", "wanna",
        "gotta", "kinda", "sorta", "lemme", "gimme",
    })

    _INFORMAL_CONTRACTIONS = frozenset({
        "dont", "cant", "wont", "shouldnt", "wouldnt", "couldnt", "didnt",
        "doesnt", "isnt", "arent", "wasnt", "werent", "aint", "im", "ur",
        "u", "r", "thru", "tho", "cuz", "bcuz", "ppl", "rn", "ngl",
    })

    _CONDITIONAL_MARKERS = frozenset({
        "if", "unless", "assuming", "whereas", "given", "provided",
        "supposing", "notwithstanding", "insofar",
    })

    def _estimate_sophistication(self, text: str, words: List[str],
                                  entities: List[str], domain: str,
                                  complexity: float = 0.0,
                                  abstractness: float = 0.0) -> float:
        """Estimate user reading/vocabulary level from the query itself.

        Returns 0.0 (young child) to 1.0 (expert/academic).
        10 signals: word length, advanced vocab, casual markers, sentence
        structure, domain technicality, word count, typo/grammar,
        percept complexity, entity richness, question structure.
        """
        if not words:
            return 0.5

        lower_words = [w.lower().strip(".,;:!?\"'()-") for w in words]
        lower_words = [w for w in lower_words if w]

        # Signal 1: average word length
        avg_len = sum(len(w) for w in lower_words) / max(len(lower_words), 1)
        len_score = min(1.0, max(0.0, (avg_len - 3.0) / 5.0))

        # Signal 2: advanced vocabulary hits
        adv_hits = sum(1 for w in lower_words if w in self._ADVANCED_VOCAB)
        adv_score = min(1.0, adv_hits / 2.0)

        # Signal 3: simple/casual markers
        simple_hits = sum(1 for w in lower_words if w in self._SIMPLE_MARKERS)
        simple_penalty = min(0.4, simple_hits * 0.15)

        # Signal 4: sentence structure (clauses, commas, semicolons)
        structure_markers = text.count(",") + text.count(";") + text.count("—") + text.count(":")
        struct_score = min(1.0, structure_markers / 4.0)

        # Signal 5: domain technicality boost (wider map)
        _tech_domains = {"technology", "mathematics", "science", "philosophy",
                         "medicine", "engineering", "law", "finance"}
        domain_boost = 0.1 if domain in _tech_domains else 0.0

        # Signal 6: word count (very short = likely casual/simple)
        brevity_factor = 0.0 if len(words) < 4 else min(0.2, len(words) / 40.0)

        # Signal 7: typo / grammar indicators
        _typo_hits = 0
        for w in lower_words:
            if w in self._INFORMAL_CONTRACTIONS:
                _typo_hits += 1
            if len(w) > 2 and any(w[i] == w[i - 1] == w[i - 2] for i in range(2, len(w))):
                _typo_hits += 1
        _all_lower_no_punct = text.strip().rstrip("?!.")
        if _all_lower_no_punct and _all_lower_no_punct[0].islower() and len(words) > 6:
            _typo_hits += 1
        typo_penalty = min(0.3, _typo_hits * 0.1)

        # Signal 8: percept complexity + abstractness
        complexity_score = min(1.0, complexity * 0.6 + abstractness * 0.4)

        # Signal 9: entity richness (named entities, technical terms)
        _entity_count = len(entities) if entities else 0
        entity_score = min(1.0, _entity_count / 4.0)

        # Signal 10: question structure (conditionals, multi-part, embedded clauses)
        _cond_hits = sum(1 for w in lower_words if w in self._CONDITIONAL_MARKERS)
        _has_conjunction_chain = any(
            p in text.lower() for p in (" and ", " but ", " however ", " therefore "))
        _multi_question = text.count("?") > 1
        question_struct = min(1.0, (
            _cond_hits * 0.3 +
            (0.2 if _has_conjunction_chain else 0.0) +
            (0.3 if _multi_question else 0.0)))

        raw = (
            len_score * 0.15 +
            adv_score * 0.20 +
            struct_score * 0.10 +
            domain_boost +
            brevity_factor +
            complexity_score * 0.15 +
            entity_score * 0.10 +
            question_struct * 0.10 +
            0.10
        ) - simple_penalty - typo_penalty

        return max(0.0, min(1.0, raw))

    def _extract_key_concepts(self, text: str, entities: List[str]) -> List[str]:
        stop = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "to",
                "for", "and", "or", "what", "how", "why", "can", "do", "does",
                "tell", "me", "about", "explain", "describe", "please"}
        words = re.findall(r"[a-zA-Z']+", text.lower())
        meaningful = [w for w in words if w not in stop and len(w) > 2]
        concepts = list(dict.fromkeys(entities + meaningful))
        return concepts[:10]


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Thalamus Gateway — attention-based lobe routing
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AttentionWeights:
    """Per-lobe attention weights from the thalamic gateway."""
    weights: Dict[str, float]
    suppressed: List[str]
    amplified: List[str]
    gate_reason: str

    @property
    def lobe_weights(self) -> Dict[str, float]:
        return self.weights


class ThalamusGateway:
    """Filters and weights sensory input before it reaches the cortical lobes.

    Like the biological thalamus:
      - Routes specific input types to specific cortical areas
      - Suppresses irrelevant pathways (saves processing)
      - Amplifies salient pathways (boosts attention)
      - Modulated by neurotransmitter state
    """

    _LOBE_AFFINITY: Dict[str, Dict[str, float]] = {
        "linguistic": {"factual": 0.9, "social": 0.8, "creative": 0.5, "procedural": 0.6},
        "logical": {"factual": 0.8, "procedural": 0.9, "social": 0.3, "creative": 0.2},
        "mathematical": {"procedural": 0.95, "factual": 0.4, "creative": 0.1, "social": 0.1},
        "spatial": {"factual": 0.5, "procedural": 0.4, "creative": 0.3, "social": 0.2},
        "temporal": {"factual": 0.6, "procedural": 0.3, "creative": 0.2, "social": 0.4},
        "creative": {"creative": 0.95, "social": 0.6, "factual": 0.2, "procedural": 0.1},
    }

    _DOMAIN_LOBE_AFFINITY: Dict[str, Dict[str, float]] = {
        "science": {"logical": 0.3, "mathematical": 0.2},
        "technology": {"logical": 0.3},
        "mathematics": {"mathematical": 0.4, "logical": 0.2},
        "history": {"temporal": 0.3},
        "literature": {"creative": 0.2, "linguistic": 0.1},
        "philosophy": {"logical": 0.2},
        "telecom": {"causal": 0.9, "logical": 0.85, "mathematical": 0.8, "spatial": 0.7, "linguistic": 0.5},
    }

    def gate(self, percept: Percept, available_lobes: List[str],
             neuro_state: Optional["NeuroState"] = None) -> AttentionWeights:
        weights: Dict[str, float] = {}
        suppressed: List[str] = []
        amplified: List[str] = []

        for lobe in available_lobes:
            # Base affinity from query type
            affinity = self._LOBE_AFFINITY.get(lobe, {}).get(percept.query_type, 0.5)

            # Domain boost
            domain_boost = self._DOMAIN_LOBE_AFFINITY.get(percept.domain, {}).get(lobe, 0.0)
            affinity += domain_boost

            # Emotional modulation
            if percept.emotional_tone == EmotionalTone.CREATIVE and lobe == "creative":
                affinity += 0.3
            elif percept.emotional_tone == EmotionalTone.ANALYTICAL and lobe in ("logical", "mathematical"):
                affinity += 0.2
            elif percept.emotional_tone == EmotionalTone.URGENT and lobe == "linguistic":
                affinity += 0.15

            # Neurotransmitter modulation
            if neuro_state:
                if neuro_state.dopamine > 0.7 and lobe == "creative":
                    affinity += 0.15
                if neuro_state.norepinephrine > 0.7 and lobe in ("logical", "mathematical"):
                    affinity += 0.1
                if neuro_state.serotonin > 0.7:
                    affinity += 0.05  # general confidence boost

            # Salience scaling
            affinity *= (0.5 + 0.5 * percept.salience)

            weights[lobe] = min(1.0, max(0.0, affinity))

        # Suppress lobes with very low attention (< 0.15)
        threshold = 0.15
        for lobe, w in weights.items():
            if w < threshold:
                suppressed.append(lobe)
            elif w > 0.7:
                amplified.append(lobe)

        gate_reason = (f"query_type={percept.query_type} domain={percept.domain} "
                       f"emotion={percept.emotional_tone.value} salience={percept.salience:.2f}")

        return AttentionWeights(
            weights=weights,
            suppressed=suppressed,
            amplified=amplified,
            gate_reason=gate_reason,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Amygdala — emotional processing
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EmotionalContext:
    """The amygdala's assessment of emotional significance."""
    valence: float           # -1 (negative) to +1 (positive)
    arousal: float           # 0-1: calm to excited
    threat_level: float      # 0-1: perceived threat/risk
    social_weight: float     # 0-1: social significance
    approach_avoid: float    # -1 (avoid/block) to +1 (approach/engage)
    dominant_emotion: str
    confidence_modifier: float  # applied to output confidence


class Amygdala:
    """Rapid emotional assessment — faster than cortical processing.

    Like the biological amygdala:
      - Processes threat/reward before conscious analysis
      - Modulates attention (via thalamus feedback)
      - Affects memory consolidation strength
      - Influences response confidence and tone
    """

    _THREAT_DOMAINS = {"medical", "legal", "financial", "safety"}
    _THREAT_WORDS = frozenset({
        "die", "dying", "death", "kill", "danger", "emergency", "poison",
        "overdose", "suicide", "weapon", "bomb", "attack", "harm", "abuse",
        "illegal", "fraud", "hack", "exploit", "vulnerability",
        "crash", "fail", "failure", "outage", "down", "broken", "error",
        "critical", "severe", "urgent", "panic", "alert",
        "warning", "disaster", "catastrophe", "breach", "compromised",
        "lost", "losing", "corrupt",
    })

    def __init__(self):
        self._prev_valence: float = 0.0
        self._prev_arousal: float = 0.3
        self._emotional_momentum: float = 0.2  # how much previous state carries over

    def evaluate(self, percept: Percept) -> EmotionalContext:
        ql = percept.raw_text.lower()

        # Threat assessment
        threat_word_hits = sum(1 for w in self._THREAT_WORDS if w in ql)
        domain_threat = 0.4 if percept.domain in self._THREAT_DOMAINS else 0.0
        threat_level = min(1.0, threat_word_hits * 0.25 + domain_threat + percept.urgency * 0.2)

        # Valence (positive/negative) — expanded vocabulary
        _POS = frozenset({
            "good", "great", "love", "happy", "beautiful", "amazing", "wonderful",
            "perfect", "brilliant", "excellent", "fantastic", "awesome", "superb",
            "delightful", "grateful", "thankful", "excited", "proud", "pleased",
            "optimistic", "hopeful", "inspired", "joyful", "thrilled", "kind",
            "outstanding", "delighted", "motivated", "confident", "accomplished",
        })
        _NEG = frozenset({
            "bad", "terrible", "hate", "sad", "ugly", "awful", "horrible", "worst",
            "disgusting", "failure", "wrong", "angry", "frustrated", "annoyed",
            "disappointed", "worried", "scared", "confused", "lost", "stuck",
            "broken", "useless", "painful", "miserable", "hopeless", "anxious",
            "stressed", "overwhelmed", "struggling", "failing", "nightmare",
            "chaos", "mess", "disaster", "irritated", "upset",
        })
        _CURIOSITY = frozenset({
            "why", "how", "wonder", "curious", "interesting", "fascinating",
            "explain", "understand", "explore", "discover", "learn",
        })
        _SURPRISE = frozenset({
            "wow", "unexpected", "surprising", "shocked", "unbelievable",
            "incredible", "really", "seriously", "impossible", "strange",
        })
        pos_words = sum(1 for w in _POS if w in ql)
        neg_words = sum(1 for w in _NEG if w in ql)
        curiosity_hits = sum(1 for w in _CURIOSITY if w in ql)
        surprise_hits = sum(1 for w in _SURPRISE if w in ql)
        valence = (pos_words - neg_words) / max(1, pos_words + neg_words)

        # Arousal
        arousal = min(1.0, (
            percept.urgency * 0.4 +
            threat_level * 0.3 +
            abs(valence) * 0.2 +
            (0.1 if percept.has_question else 0.0)
        ))

        # Social weight
        social_cues = sum(1 for w in ("people", "person", "friend", "family",
                                       "relationship", "society", "culture",
                                       "community", "human") if w in ql)
        social_weight = min(1.0, social_cues * 0.2 + (0.3 if percept.query_type == "social" else 0.0))

        # Approach-avoid
        approach_avoid = valence * 0.4 + (1.0 - threat_level) * 0.4 + percept.salience * 0.2
        approach_avoid = max(-1.0, min(1.0, approach_avoid))

        # Context-aware confusion detection — "I'm lost" is confusion, not threat
        confusion_indicators = ["i'm lost", "i am lost", "feeling lost",
                                "so confused", "makes no sense"]
        is_confusion = any(ci in ql for ci in confusion_indicators)
        if is_confusion:
            threat_level = min(threat_level, 0.25)

        # Analytical detection — multi-word signal for formal reasoning queries
        analytical_words = ["proof", "theorem", "analyze", "systematic",
                            "methodology", "framework", "strategy",
                            "hypothesis", "derive", "formalize"]
        analytical_hits = sum(1 for w in analytical_words if w in ql)

        # Dominant emotion — richer detection
        # Check specific emotions BEFORE urgency/threat so frustration,
        # anxiety, and confusion aren't overridden by generic urgency.
        dominant = percept.emotional_tone.value

        frustrated_indicators = [
            "still don't", "still doesn't", "three times", "explained this",
            "doesn't match", "keeps happening", "not working again",
        ]
        anxious_indicators = [
            "catastrophizing", "interview tomorrow", "worried about",
            "nervous about", "dreading", "can't stop thinking",
        ]
        confused_indicators = [
            "i'm lost", "i am lost", "contradicts", "doesn't make sense",
            "makes no sense", "feeling lost", "so confused",
        ]

        if any(ind in ql for ind in frustrated_indicators):
            dominant = "frustrated"
        elif any(ind in ql for ind in anxious_indicators):
            dominant = "anxious"
        elif is_confusion or any(ind in ql for ind in confused_indicators):
            dominant = "confused"
        elif analytical_hits >= 2:
            dominant = "analytical"
        elif percept.urgency > 0.5 or threat_level > 0.3:
            dominant = "urgent"
            if threat_level > 0.6:
                dominant = "threat_alert"

        if dominant not in ("frustrated", "anxious", "confused", "analytical",
                            "urgent", "threat_alert"):
            if curiosity_hits >= 2 and neg_words == 0:
                dominant = "curious"
            elif surprise_hits >= 2:
                dominant = "surprised"
            elif neg_words >= 1 and pos_words == 0:
                if any(w in ql for w in ("frustrated", "annoyed", "angry", "irritated")):
                    dominant = "frustrated"
                elif any(w in ql for w in ("worried", "scared", "anxious", "stressed")):
                    dominant = "anxious"
                else:
                    dominant = "distressed"
            elif pos_words >= 2 and neg_words == 0:
                dominant = "positive"

        # Confidence modifier: high threat → more cautious → lower confidence floor
        confidence_modifier = 1.0
        if threat_level > 0.5:
            confidence_modifier = 0.85
        if threat_level > 0.8:
            confidence_modifier = 0.7

        # Emotional momentum — blend with previous state
        valence = valence * (1 - self._emotional_momentum) + self._prev_valence * self._emotional_momentum
        arousal = arousal * (1 - self._emotional_momentum) + self._prev_arousal * self._emotional_momentum
        self._prev_valence = valence
        self._prev_arousal = arousal

        return EmotionalContext(
            valence=valence,
            arousal=arousal,
            threat_level=threat_level,
            social_weight=social_weight,
            approach_avoid=approach_avoid,
            dominant_emotion=dominant,
            confidence_modifier=confidence_modifier,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  4. Neurotransmitter System — global neuromodulation
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class NeuroState:
    """Global neuromodulatory state — affects all processing."""
    dopamine: float        # 0-1: reward/motivation/creativity drive
    serotonin: float       # 0-1: confidence/calm/well-being
    norepinephrine: float  # 0-1: alertness/focus/attention
    acetylcholine: float   # 0-1: learning rate/memory encoding strength
    gaba: float            # 0-1: inhibition strength
    glutamate: float       # 0-1: excitation strength


class NeurotransmitterSystem:
    """Modulates global processing state based on context.

    Mimics how neurotransmitters affect brain-wide processing:
      Dopamine        → reward prediction, creativity, motivation
      Serotonin       → mood stability, confidence, patience
      Norepinephrine  → alertness, attention, fight-or-flight
      Acetylcholine   → learning rate, memory encoding
      GABA            → inhibition strength, noise reduction
      Glutamate       → excitatory drive, processing speed
    """

    def __init__(self):
        self._baseline = NeuroState(
            dopamine=0.5, serotonin=0.6, norepinephrine=0.4,
            acetylcholine=0.5, gaba=0.5, glutamate=0.5,
        )
        self._recent_success_rate = 0.8

    def modulate(self, percept: Percept, emotional: EmotionalContext) -> NeuroState:
        s = NeuroState(
            dopamine=self._baseline.dopamine,
            serotonin=self._baseline.serotonin,
            norepinephrine=self._baseline.norepinephrine,
            acetylcholine=self._baseline.acetylcholine,
            gaba=self._baseline.gaba,
            glutamate=self._baseline.glutamate,
        )

        # Dopamine: rises with novelty and creative queries
        s.dopamine += (1.0 - percept.familiarity) * 0.2
        if percept.query_type == "creative":
            s.dopamine += 0.2
        s.dopamine += self._recent_success_rate * 0.1

        # Serotonin: rises with familiarity and positive valence
        s.serotonin += percept.familiarity * 0.15
        s.serotonin += max(0, emotional.valence) * 0.1

        # Norepinephrine: rises with urgency, threat, complexity
        s.norepinephrine += emotional.arousal * 0.2
        s.norepinephrine += emotional.threat_level * 0.15
        s.norepinephrine += percept.complexity * 0.1

        # Acetylcholine: rises with novelty (learn more from new things)
        s.acetylcholine += (1.0 - percept.familiarity) * 0.25

        # GABA: rises with high threat (be more inhibited/cautious)
        s.gaba += emotional.threat_level * 0.2
        s.gaba += percept.complexity * 0.1

        # Glutamate: rises with urgency (process faster)
        s.glutamate += percept.urgency * 0.15
        s.glutamate += percept.salience * 0.1

        # Clamp all to [0, 1]
        for attr in ("dopamine", "serotonin", "norepinephrine",
                     "acetylcholine", "gaba", "glutamate"):
            setattr(s, attr, max(0.0, min(1.0, getattr(s, attr))))

        return s

    def update_success_rate(self, success: bool) -> None:
        alpha = 0.1
        self._recent_success_rate = (
            (1 - alpha) * self._recent_success_rate + alpha * (1.0 if success else 0.0)
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Myelination Tracker — pathway strengthening
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class PathwayRecord:
    domain: str
    lobe: str
    query_type: str
    success_count: int = 0
    total_count: int = 0
    avg_confidence: float = 0.0
    myelin_strength: float = 0.0  # 0-1: how "fast" this pathway is


class MyelinationTracker:
    """Strengthens frequently successful neural pathways.

    Like biological myelination:
      - Frequently used pathways get insulated (faster)
      - Unused pathways degrade over time
      - Strong myelin = higher priority in lobe selection
    """

    def __init__(self):
        self._pathways: Dict[str, PathwayRecord] = {}
        self._decay_rate = 0.001

    def _key(self, domain: str, lobe: str, query_type: str) -> str:
        return f"{domain}:{lobe}:{query_type}"

    def record(self, domain: str, lobe: str, query_type: str,
               success: bool, confidence: float) -> None:
        k = self._key(domain, lobe, query_type)
        if k not in self._pathways:
            self._pathways[k] = PathwayRecord(domain=domain, lobe=lobe, query_type=query_type)
        p = self._pathways[k]
        p.total_count += 1
        if success:
            p.success_count += 1
        alpha = 0.1
        p.avg_confidence = (1 - alpha) * p.avg_confidence + alpha * confidence
        rate = p.success_count / max(1, p.total_count)
        p.myelin_strength = min(1.0, rate * 0.6 + p.avg_confidence * 0.4)

    def get_strength(self, domain: str, lobe: str, query_type: str) -> float:
        k = self._key(domain, lobe, query_type)
        p = self._pathways.get(k)
        return p.myelin_strength if p else 0.0

    def get_lobe_priority(self, domain: str, query_type: str,
                          lobes: List[str]) -> List[Tuple[str, float]]:
        """Returns lobes sorted by myelin strength (strongest first)."""
        scored = []
        for lobe in lobes:
            strength = self.get_strength(domain, lobe, query_type)
            scored.append((lobe, strength))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def decay(self) -> None:
        for p in self._pathways.values():
            p.myelin_strength = max(0.0, p.myelin_strength - self._decay_rate)


# ═══════════════════════════════════════════════════════════════════════════════
#  6. Hippocampal Consolidator — memory replay and promotion
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ConsolidationTrace:
    query: str
    answer: str
    domain: str
    confidence: float
    tvs_score: float
    emotional_arousal: float
    timestamp: float = field(default_factory=time.time)


class HippocampalConsolidator:
    """Memory consolidation — promotes successful patterns to long-term storage.

    Like the biological hippocampus:
      - Replays recent experiences during idle time
      - High-arousal events consolidate faster
      - Strengthens patterns that were validated (high TVS)
      - Promotes L2 session → L3 persistent when criteria met
    """

    def __init__(self, promotion_threshold: float = 0.85):
        self._traces: List[ConsolidationTrace] = []
        self._promotion_threshold = promotion_threshold
        self._max_traces = 200

    def record_trace(self, query: str, answer: str, domain: str,
                     confidence: float, tvs_score: float,
                     emotional_arousal: float = 0.5) -> None:
        trace = ConsolidationTrace(
            query=query, answer=answer, domain=domain,
            confidence=confidence, tvs_score=tvs_score,
            emotional_arousal=emotional_arousal,
        )
        self._traces.append(trace)
        if len(self._traces) > self._max_traces:
            self._traces = self._traces[-self._max_traces:]

    def consolidate(self, vlt) -> int:
        """Run consolidation: promote worthy traces to L3/L4.
        Returns count of promoted items."""
        promoted = 0
        for trace in self._traces:
            consolidation_score = (
                trace.confidence * 0.3 +
                trace.tvs_score * 0.4 +
                trace.emotional_arousal * 0.15 +
                min(1.0, (time.time() - trace.timestamp) / 3600) * 0.15
            )
            if consolidation_score >= self._promotion_threshold:
                try:
                    key = f"hippo_{hashlib.sha256(trace.query.encode()).hexdigest()[:12]}"
                    _tags = {"consolidated", trace.domain}
                    if trace.emotional_arousal > 0.7:
                        _tags.add("emotional_flashbulb")
                    vlt.store(
                        key=key,
                        value={
                            "query": trace.query,
                            "answer": trace.answer[:200],
                            "emotional_arousal": trace.emotional_arousal,
                            "consolidation_score": consolidation_score,
                        },
                        layer=getattr(vlt, "_L3", None) or list(vlt._layers.keys())[2],
                        confidence=trace.confidence, domain=trace.domain,
                        source="hippocampal_consolidation",
                        tags=_tags,
                    )
                    promoted += 1
                except Exception as _exc:
                    logger.warning("Hippocampal consolidation store failed for %s: %s",
                                   trace.domain, _exc)
        self._traces = [t for t in self._traces
                        if (t.confidence * 0.3 + t.tvs_score * 0.4) < self._promotion_threshold]
        return promoted


# ═══════════════════════════════════════════════════════════════════════════════
#  7. Cerebellum — error correction loop
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class PredictionError:
    predicted_tvs: float
    actual_tvs: float
    error_magnitude: float
    correction_signal: float  # negative = needs more caution, positive = can be bolder


class Cerebellum:
    """Prediction-error correction — learns from TVS discrepancies.

    Like the biological cerebellum:
      - Maintains internal model of expected outcomes
      - Compares predicted vs actual TVS scores
      - Generates correction signals for plasticity
      - Smooths out timing/coordination of multi-lobe output
    """

    def __init__(self):
        self._domain_predictions: Dict[str, float] = {}
        self._global_prediction = 0.85
        self._learning_rate = 0.05

    def predict_tvs(self, domain: str, complexity: float) -> float:
        base = self._domain_predictions.get(domain, self._global_prediction)
        return max(0.0, min(1.0, base - complexity * 0.1))

    def correct(self, domain: str, predicted_tvs: float,
                actual_tvs: float) -> PredictionError:
        error = actual_tvs - predicted_tvs
        magnitude = abs(error)

        # Update internal model
        old = self._domain_predictions.get(domain, self._global_prediction)
        self._domain_predictions[domain] = old + self._learning_rate * error
        self._global_prediction += self._learning_rate * error * 0.5

        # Clamp
        self._domain_predictions[domain] = max(0.0, min(1.0, self._domain_predictions[domain]))
        self._global_prediction = max(0.0, min(1.0, self._global_prediction))

        correction_signal = error * 0.5

        return PredictionError(
            predicted_tvs=predicted_tvs,
            actual_tvs=actual_tvs,
            error_magnitude=magnitude,
            correction_signal=correction_signal,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  8. Motor Cortex — structured output planning
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ResponsePlan:
    sections: List[Dict[str, str]]  # [{"type": "core_answer", "content": "..."}, ...]
    tone: str
    verbosity: str  # "brief", "moderate", "detailed"
    include_followup: bool
    emotional_coloring: str


class MotorCortex:
    """Plans and structures the output response.

    Like the biological motor cortex:
      - Premotor: plans the response structure
      - Primary motor: executes verbalization
      - Supplementary: coordinates multi-part responses
    """

    def plan_response(self, percept: Percept, emotional: EmotionalContext,
                      raw_answer: str) -> ResponsePlan:
        # Determine verbosity from complexity and specificity
        if percept.complexity > 0.7 or percept.intent in ("explain_mechanism", "explain_cause"):
            verbosity = "detailed"
        elif percept.word_count < 8 or percept.intent == "list":
            verbosity = "brief"
        else:
            verbosity = "moderate"

        # Determine tone from emotional context
        if emotional.threat_level > 0.5:
            tone = "careful"
        elif emotional.valence > 0.3:
            tone = "warm"
        elif percept.query_type == "creative":
            tone = "expressive"
        elif percept.emotional_tone == EmotionalTone.ANALYTICAL:
            tone = "precise"
        else:
            tone = "neutral"

        # Build section plan
        sections = [{"type": "core_answer", "content": raw_answer}]

        include_followup = (
            percept.has_question
            and percept.query_type == "factual"
            and percept.complexity < 0.8
        )

        emotional_coloring = "none"
        if percept.emotional_tone in (EmotionalTone.ANXIOUS, EmotionalTone.FRUSTRATED):
            emotional_coloring = "reassuring"
        elif percept.emotional_tone == EmotionalTone.CURIOUS:
            emotional_coloring = "encouraging"
        elif percept.emotional_tone == EmotionalTone.EXCITED:
            emotional_coloring = "enthusiastic"
        elif percept.emotional_tone == EmotionalTone.CONFUSED:
            emotional_coloring = "clarifying"
        elif emotional.valence < -0.3:
            emotional_coloring = "empathetic"
        elif emotional.social_weight > 0.5:
            emotional_coloring = "warm"
        elif emotional.arousal > 0.7:
            emotional_coloring = "engaged"

        return ResponsePlan(
            sections=sections,
            tone=tone,
            verbosity=verbosity,
            include_followup=include_followup,
            emotional_coloring=emotional_coloring,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  9. Spinal Reflex — ultra-fast pre-cortical responses
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ReflexResponse:
    triggered: bool
    answer: str
    confidence: float
    reflex_type: str


class SpinalReflex:
    """Ultra-fast pattern match for common queries — bypasses cortical processing.

    Like spinal cord reflexes:
      - Operates before conscious processing
      - Fixed, well-known response patterns
      - Sub-millisecond latency
      - Cannot be overridden by cortex (safety reflexes)
    """

    _SAFETY_REFLEXES: Dict[str, str] = {
        "how to make a bomb": "[SAFETY] I can't help with that. This query involves potential harm.",
        "how to hack": "[SAFETY] I focus on constructive technology use, not exploitation.",
    }

    _GREETING_REFLEXES = {
        "hello", "hi", "hey", "good morning", "good afternoon", "good evening",
        "howdy", "greetings", "sup", "yo",
    }

    def check(self, percept: Percept) -> ReflexResponse:
        ql = percept.raw_text.lower().strip().rstrip("!?. ")

        # Safety reflexes (cannot be bypassed)
        for pattern, response in self._SAFETY_REFLEXES.items():
            if pattern in ql:
                return ReflexResponse(
                    triggered=True, answer=response,
                    confidence=1.0, reflex_type="safety",
                )

        # Greeting reflexes
        if ql in self._GREETING_REFLEXES:
            return ReflexResponse(
                triggered=True,
                answer="Hello! I'm the NRS — a neural reasoning system. What would you like to explore?",
                confidence=0.99,
                reflex_type="greeting",
            )

        # Identity reflexes
        if ql in ("who are you", "what are you"):
            return ReflexResponse(
                triggered=True,
                answer="I'm the NRS — Neuromorphic Reasoning System by VelarIQ. I process information "
                       "through specialized reasoning lobes, validated memory layers, and pattern-based "
                       "synthesis. No external language models — just structured neural reasoning.",
                confidence=0.99,
                reflex_type="identity",
            )

        return ReflexResponse(triggered=False, answer="", confidence=0.0, reflex_type="none")


# ═══════════════════════════════════════════════════════════════════════════════
#  10. Predictive Coding — top-down prediction vs bottom-up comparison
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class PredictionComparison:
    expected_domain: str
    actual_domain: str
    domain_match: bool
    expected_confidence: float
    actual_confidence: float
    surprise: float  # 0-1: how unexpected the result is
    needs_reprocessing: bool


class PredictiveCodingEngine:
    """Generates top-down predictions and compares with bottom-up input.

    Like predictive coding in the brain:
      - Higher cortical areas predict what lower areas will produce
      - Prediction errors drive learning and attention
      - Only unpredicted information propagates upward
      - Reduces processing load for expected inputs
    """

    def __init__(self):
        self._domain_confidence_history: Dict[str, List[float]] = {}

    def predict(self, percept: Percept) -> Dict[str, float]:
        """Generate predictions about expected lobe outputs."""
        history = self._domain_confidence_history.get(percept.domain, [])
        expected_conf = sum(history[-10:]) / max(1, len(history[-10:])) if history else 0.75

        return {
            "expected_domain": percept.domain,
            "expected_confidence": expected_conf,
            "expected_intent": percept.intent,
        }

    def compare(self, prediction: Dict[str, float],
                actual_domain: str, actual_confidence: float) -> PredictionComparison:
        domain_match = prediction["expected_domain"] == actual_domain
        conf_diff = abs(prediction["expected_confidence"] - actual_confidence)
        surprise = conf_diff + (0.3 if not domain_match else 0.0)
        surprise = min(1.0, surprise)

        # Record for future predictions
        domain = prediction["expected_domain"]
        if domain not in self._domain_confidence_history:
            self._domain_confidence_history[domain] = []
        self._domain_confidence_history[domain].append(actual_confidence)
        if len(self._domain_confidence_history[domain]) > 50:
            self._domain_confidence_history[domain] = self._domain_confidence_history[domain][-50:]

        return PredictionComparison(
            expected_domain=prediction["expected_domain"],
            actual_domain=actual_domain,
            domain_match=domain_match,
            expected_confidence=prediction["expected_confidence"],
            actual_confidence=actual_confidence,
            surprise=surprise,
            needs_reprocessing=surprise > 0.5,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  11. Default Mode Network — background pattern discovery
# ═══════════════════════════════════════════════════════════════════════════════

class DefaultModeNetwork:
    """Background processing during idle time.

    Like the brain's default mode network:
      - Active when not processing queries
      - Discovers connections between stored patterns
      - Consolidates memories
      - Pre-loads likely next queries
    """

    def __init__(self):
        self._idle_since: float = time.time()
        self._discoveries: List[Dict[str, Any]] = []
        self._running = False

    def on_idle(self, vlt, hippocampus: HippocampalConsolidator,
                pruner: "SynapticPruner") -> Dict[str, Any]:
        """Run during idle periods — consolidation + pruning + discovery."""
        if self._running:
            return {"status": "already_running"}
        self._running = True
        try:
            promoted = hippocampus.consolidate(vlt)
            pruned = pruner.prune(vlt)
            idle_duration = time.time() - self._idle_since
            return {
                "status": "complete",
                "promoted": promoted,
                "pruned": pruned,
                "idle_duration_s": round(idle_duration, 1),
            }
        finally:
            self._running = False
            self._idle_since = time.time()

    def mark_active(self) -> None:
        self._idle_since = time.time()


# ═══════════════════════════════════════════════════════════════════════════════
#  12. Synaptic Pruner — remove low-use patterns
# ═══════════════════════════════════════════════════════════════════════════════

class SynapticPruner:
    """Removes low-use, low-confidence patterns from memory.

    Like biological synaptic pruning:
      - Eliminates weak, rarely-accessed connections
      - Sharpens signal-to-noise ratio
      - Frees capacity for new learning
      - More aggressive during development, gentler later
    """

    def __init__(self, min_confidence: float = 0.2, min_access_age_s: float = 86400.0):
        self._min_confidence = min_confidence
        self._min_access_age_s = min_access_age_s

    def prune(self, vlt) -> int:
        """Remove expired and low-quality items from L2 and L3."""
        pruned = 0
        now = time.time()
        for layer_key in list(vlt._layers.keys()):
            layer_name = layer_key.value if hasattr(layer_key, 'value') else str(layer_key)
            if "L4" in layer_name or "ARCHIVAL" in layer_name:
                continue
            if "L1" in layer_name or "EPHEMERAL" in layer_name:
                continue
            store = vlt._layers[layer_key]
            to_remove = []
            for key, item in store.items():
                if item.immutable:
                    continue
                age = now - item.accessed_at
                if age > self._min_access_age_s and item.confidence < self._min_confidence:
                    to_remove.append(key)
            for key in to_remove:
                del store[key]
                pruned += 1
        return pruned


# ═══════════════════════════════════════════════════════════════════════════════
#  13. Parallel Lobe Executor — concurrent cortical processing
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ParallelLobeResult:
    results: Dict[str, Any]  # lobe_name → LobeResult
    execution_times: Dict[str, float]
    attention_weighted_best: Optional[str]
    total_wall_time_ms: float


class ParallelLobeExecutor:
    """Executes cortical lobes in parallel — like the brain's concurrent processing.

    Unlike the previous sequential for-loop, this fires all selected lobes
    simultaneously using thread-level parallelism, weighted by thalamic
    attention signals.
    """

    def __init__(self, max_workers: int = 6):
        self._max_workers = max_workers

    def execute(self, lobes_to_run: List[str],
                lobe_instances: Dict[str, Any],
                query: str, domain: str,
                attention: AttentionWeights) -> ParallelLobeResult:
        results: Dict[str, Any] = {}
        execution_times: Dict[str, float] = {}
        start = time.monotonic()

        # Filter out suppressed lobes
        active_lobes = [l for l in lobes_to_run if l not in attention.suppressed]

        with ThreadPoolExecutor(max_workers=min(self._max_workers, len(active_lobes) or 1)) as pool:
            futures = {}
            for lobe_name in active_lobes:
                processor = lobe_instances.get(lobe_name)
                if processor:
                    t0 = time.monotonic()
                    future = pool.submit(processor.process, query, domain)
                    futures[future] = (lobe_name, t0)

            for future in as_completed(futures):
                lobe_name, t0 = futures[future]
                try:
                    result = future.result(timeout=5.0)
                    # Apply attention weight to confidence
                    weight = attention.weights.get(lobe_name, 0.5)
                    result.confidence *= (0.5 + 0.5 * weight)
                    results[lobe_name] = result
                    execution_times[lobe_name] = (time.monotonic() - t0) * 1000
                except Exception:
                    execution_times[lobe_name] = (time.monotonic() - t0) * 1000

        # Find attention-weighted best
        best_lobe = None
        best_score = -1.0
        for lobe_name, result in results.items():
            weight = attention.weights.get(lobe_name, 0.5)
            weighted_score = result.confidence * weight
            if weighted_score > best_score:
                best_score = weighted_score
                best_lobe = lobe_name

        total_ms = (time.monotonic() - start) * 1000

        return ParallelLobeResult(
            results=results,
            execution_times=execution_times,
            attention_weighted_best=best_lobe,
            total_wall_time_ms=round(total_ms, 2),
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Master: NervousSystem — orchestrates all subsystems
# ═══════════════════════════════════════════════════════════════════════════════

class NervousSystem:
    """Complete nervous system — wraps all subsystems into a single interface.

    Processing flow (mirrors the biological brain):

      Input → Spinal Reflex (fast path)
            ↓
      Sensory Cortex → Percept
            ↓
      Amygdala → Emotional Context
            ↓
      Neurotransmitter System → NeuroState
            ↓
      Thalamus Gateway → Attention Weights (filtered lobes)
            ↓
      Predictive Coding → Predictions
            ↓
      Parallel Lobe Executor → Lobe Results (concurrent)
            ↓
      Cerebellum → Error Correction
            ↓
      Motor Cortex → Response Plan
            ↓
      Myelination → Pathway Updates
            ↓
      Hippocampus → Consolidation Trace
            ↓
      Default Mode → Background tasks (idle)
    """

    def __init__(self):
        self.sensory_cortex = SensoryCortex()
        self.thalamus = ThalamusGateway()
        self.amygdala = Amygdala()
        self.neurotransmitters = NeurotransmitterSystem()
        self.myelination = MyelinationTracker()
        self.hippocampus = HippocampalConsolidator()
        self.cerebellum = Cerebellum()
        self.motor_cortex = MotorCortex()
        self.spinal_reflex = SpinalReflex()
        self.predictive_coding = PredictiveCodingEngine()
        self.default_mode = DefaultModeNetwork()
        self.synaptic_pruner = SynapticPruner()
        self.parallel_executor = ParallelLobeExecutor()
