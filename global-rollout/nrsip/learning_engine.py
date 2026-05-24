"""NRS Continuous Learning Engine — Knowledge Acquisition Through Interaction.

Unlike static knowledge packs, this engine:
1. Extracts factual claims from every conversation turn
2. Validates new claims against existing knowledge
3. Promotes high-confidence claims to persistent memory
4. Tracks what queries the system failed on and what it learned
5. Builds an ever-growing understanding of the world

This is what separates a retrieval system from an intelligent one:
the ability to learn from experience.

All stdlib — no external dependencies.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from nrsi.lang.cognitive_primitives import LearnableStore
except ImportError:
    LearnableStore = None

logger = logging.getLogger("nrs.learning-engine")

__all__ = [
    "ExtractedClaim",
    "LearningEvent",
    "ClaimExtractor",
    "KnowledgeValidator",
    "LearningEngine",
]


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class ExtractedClaim:
    """A single factual claim extracted from text."""

    subject: str
    relation: str
    object: str
    original_text: str
    confidence: float
    source: str  # "user", "web", "inference", "conversation"
    extracted_at: float = field(default_factory=time.time)
    claim_hash: str = ""

    def __post_init__(self) -> None:
        if not self.claim_hash:
            self.claim_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """Deduplicate claims by normalized (subject, relation, object)."""
        normalized = (
            f"{self.subject.lower().strip()}|"
            f"{self.relation.lower().strip()}|"
            f"{self.object.lower().strip()}"
        )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "original_text": self.original_text,
            "confidence": self.confidence,
            "source": self.source,
            "extracted_at": self.extracted_at,
            "claim_hash": self.claim_hash,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ExtractedClaim:
        return cls(
            subject=d["subject"],
            relation=d["relation"],
            object=d["object"],
            original_text=d.get("original_text", ""),
            confidence=float(d.get("confidence", 0.5)),
            source=d.get("source", "unknown"),
            extracted_at=float(d.get("extracted_at", 0)),
            claim_hash=d.get("claim_hash", ""),
        )


@dataclass
class LearningEvent:
    """Record of a single learning decision."""

    event_type: str  # "new_fact", "contradiction", "correction", "generalization"
    claim: ExtractedClaim
    result: str  # "accepted", "rejected", "pending_validation"
    reason: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_type": self.event_type,
            "claim": self.claim.to_dict(),
            "result": self.result,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


# ── Claim Extraction ─────────────────────────────────────────────────────────

_SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z])"
    r"|(?<=[.!?])$"
)

_CLAIM_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(
        r"(?:the\s+)?(\w[\w\s]{2,30}?)\s+(?:is|are)\s+(?:a|an|the)?\s*(\w[\w\s]{2,50})",
        re.IGNORECASE,
    ), "is_a"),
    (re.compile(
        r"(?:the\s+)?(\w[\w\s]{2,30}?)\s+(?:has|have|contains?)\s+(?:a|an|the)?\s*(\w[\w\s]{2,50})",
        re.IGNORECASE,
    ), "has"),
    (re.compile(
        r"(?:the\s+)?(\w[\w\s]{2,30}?)\s+(?:causes?|leads?\s+to|results?\s+in)\s+(?:a|an|the)?\s*(\w[\w\s]{2,50})",
        re.IGNORECASE,
    ), "causes"),
    (re.compile(
        r"(?:the\s+)?(\w[\w\s]{2,40}?)\s+(?:happened|occurred|took\s+place|started|began|ended)"
        r"\s+(?:in|on|at|during)\s+(\d[\w\s,]{1,30})",
        re.IGNORECASE,
    ), "temporal"),
    (re.compile(
        r"(?:the\s+)?(\w[\w\s]{2,30}?)\s+(?:is|are|equals?|=)\s+(\d[\d.,]+\s*\w*)",
        re.IGNORECASE,
    ), "quantitative"),
    (re.compile(
        r"(?:the\s+)?(\w[\w\s]{2,30}?)\s+(?:is\s+(?:in|located\s+in|found\s+in|part\s+of))"
        r"\s+(?:the\s+)?(\w[\w\s]{2,40})",
        re.IGNORECASE,
    ), "located_in"),
    (re.compile(
        r"(?:the\s+)?(\w[\w\s]{2,30}?)\s+(?:is\s+made\s+(?:of|from)|consists?\s+of)"
        r"\s+(?:the\s+)?(\w[\w\s]{2,40})",
        re.IGNORECASE,
    ), "made_of"),
    (re.compile(
        r"(?:the\s+)?(\w[\w\s]{2,30}?)\s+(?:was\s+(?:created|invented|discovered|founded|built)"
        r"\s+by)\s+(\w[\w\s]{2,40})",
        re.IGNORECASE,
    ), "created_by"),
]

_NON_FACTUAL = [
    re.compile(
        r"^\s*(?:what|who|where|when|why|how|is|are|can|do|does|did|will|would|could|should)"
        r"\b.*\?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:I think|I believe|maybe|perhaps|probably|might be|could be|in my opinion)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:hi|hello|hey|thanks|thank you|ok|okay|sure|yes|no|bye)\s*$",
        re.IGNORECASE,
    ),
]

_ABBREVIATIONS = (
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.",
    "vs.", "etc.", "e.g.", "i.e.", "U.S.", "U.K.",
)

_PRONOUN_SUBJECTS = frozenset({
    "it", "this", "that", "they", "he", "she", "we", "i", "you",
})


class ClaimExtractor:
    """Extract factual claims from natural language text.

    Splits input into sentences first, then applies regex patterns per
    sentence to avoid cross-sentence false positives.

    Patterns covered:
    - Subject-verb-object: "The Earth orbits the Sun"
    - Definitional: "A neuron is a nerve cell"
    - Causal: "Smoking causes cancer"
    - Comparative: "Python is faster than Ruby"
    - Temporal: "WW2 ended in 1945"
    - Quantitative: "Water boils at 100°C"
    """

    def __init__(self) -> None:
        self._patterns = _CLAIM_PATTERNS
        self._total_extracted = 0

    def extract(self, text: str, source: str = "unknown") -> List[ExtractedClaim]:
        """Extract claims from a single text block."""
        if not text or len(text.strip()) < 10:
            return []

        sentences = self._split_sentences(text)
        claims: List[ExtractedClaim] = []
        seen_hashes: Set[str] = set()

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 8:
                continue
            if self._is_non_factual(sentence):
                continue

            for pattern, relation in self._patterns:
                for match in pattern.finditer(sentence):
                    subj = match.group(1).strip()
                    obj = match.group(2).strip()

                    if len(subj) < 2 or len(obj) < 2:
                        continue
                    if subj.lower() in _PRONOUN_SUBJECTS:
                        continue

                    confidence = self._estimate_confidence(
                        sentence, relation, source,
                    )
                    claim = ExtractedClaim(
                        subject=subj,
                        relation=relation,
                        object=obj,
                        original_text=sentence[:200],
                        confidence=confidence,
                        source=source,
                    )
                    if claim.claim_hash not in seen_hashes:
                        seen_hashes.add(claim.claim_hash)
                        claims.append(claim)

        self._total_extracted += len(claims)
        return claims

    def extract_from_conversation(
        self,
        history: List[Dict[str, Any]],
        source: str = "conversation",
    ) -> List[ExtractedClaim]:
        """Extract claims from a full conversation history.

        Expects history entries with ``role`` and ``content`` keys.
        """
        all_claims: List[ExtractedClaim] = []
        seen_hashes: Set[str] = set()

        for turn in history:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if not content:
                continue

            effective_source = f"{source}:{role}"
            claims = self.extract(content, source=effective_source)

            for claim in claims:
                if role in ("assistant", "system"):
                    claim.confidence = min(1.0, claim.confidence * 1.15)
                if claim.claim_hash not in seen_hashes:
                    seen_hashes.add(claim.claim_hash)
                    all_claims.append(claim)

        return all_claims

    # ── Internals ────────────────────────────────────────────────────────

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Split text into sentences, protecting common abbreviations."""
        protected = text
        for abbr in _ABBREVIATIONS:
            protected = protected.replace(abbr, abbr.replace(".", "\x00"))

        parts = _SENTENCE_BOUNDARY.split(protected)
        return [s.replace("\x00", ".").strip() for s in parts if s.strip()]

    @staticmethod
    def _is_non_factual(text: str) -> bool:
        return any(p.search(text) for p in _NON_FACTUAL)

    @staticmethod
    def _estimate_confidence(
        sentence: str, relation: str, source: str,
    ) -> float:
        """Heuristic confidence based on sentence structure and source."""
        base = 0.50
        lower = sentence.lower()

        if any(w in lower for w in ("always", "never", "every", "all")):
            base += 0.05
        if any(w in lower for w in ("usually", "often", "sometimes", "generally")):
            base -= 0.10

        if relation in ("quantitative", "temporal"):
            base += 0.10

        src = source.lower()
        if "web" in src:
            base += 0.05
        elif "user" in src:
            base -= 0.05
        elif "inference" in src:
            base -= 0.10

        return max(0.10, min(0.95, base))

    @property
    def total_extracted(self) -> int:
        return self._total_extracted


# ── Knowledge Validation ─────────────────────────────────────────────────────

class KnowledgeValidator:
    """Validate new claims against existing knowledge.

    Four-layer validation:
    1. Consistency — does this contradict known facts?
    2. Plausibility — is this claim within reasonable bounds?
    3. Corroboration — do multiple sources agree?
    4. Source credibility — how trustworthy is the source?
    """

    SOURCE_CREDIBILITY: Dict[str, float] = {
        "web": 0.60,
        "user": 0.40,
        "inference": 0.30,
        "conversation": 0.45,
        "conversation:assistant": 0.65,
        "conversation:system": 0.70,
        "conversation:user": 0.40,
    }

    # Relations that naturally accept multiple values for the same subject.
    _MULTI_VALUED_RELATIONS = frozenset({
        "has", "located_in", "made_of", "causes", "created_by",
    })

    def validate(
        self,
        claim: ExtractedClaim,
        existing_claims: List[ExtractedClaim],
    ) -> Tuple[str, float, str]:
        """Validate a new claim.

        Returns:
            (verdict, confidence_adjustment, reason)
            verdict: ``"accept"`` | ``"reject"`` | ``"pending"``
        """
        # 1. Consistency — direct contradiction
        contradiction = self._check_contradiction(claim, existing_claims)
        if contradiction:
            if contradiction.confidence > claim.confidence + 0.15:
                return (
                    "reject", 0.0,
                    f"Contradicts existing claim '{contradiction.subject} "
                    f"{contradiction.relation} {contradiction.object}' "
                    f"(conf={contradiction.confidence:.2f})",
                )
            return (
                "pending", 0.5,
                f"Potential contradiction with '{contradiction.subject} "
                f"{contradiction.relation} {contradiction.object}' — "
                f"needs resolution",
            )

        # 2. Plausibility
        plausible, plaus_reason = self._check_plausibility(claim)
        if not plausible:
            return ("reject", 0.0, plaus_reason)

        # 3. Corroboration
        corroboration_count = self._count_corroboration(claim, existing_claims)
        corr_boost = min(0.3, corroboration_count * 0.1)

        # 4. Source credibility
        source_cred = self._source_credibility(claim.source)

        adjustment = source_cred + corr_boost
        final_conf = claim.confidence * (0.4 + 0.6 * adjustment)

        if final_conf >= 0.30:
            return (
                "accept", adjustment,
                f"Accepted: source_cred={source_cred:.2f}, "
                f"corroboration={corroboration_count}, adj={adjustment:.2f}",
            )
        if final_conf >= 0.20:
            return (
                "pending", adjustment,
                f"Low confidence ({final_conf:.2f}) — pending further corroboration",
            )
        return (
            "reject", adjustment,
            f"Below acceptance threshold ({final_conf:.2f})",
        )

    def _check_contradiction(
        self,
        claim: ExtractedClaim,
        existing: List[ExtractedClaim],
    ) -> Optional[ExtractedClaim]:
        claim_subj = claim.subject.lower().strip()
        claim_rel = claim.relation.lower().strip()

        for ex in existing:
            if (
                ex.subject.lower().strip() == claim_subj
                and ex.relation.lower().strip() == claim_rel
                and ex.object.lower().strip() != claim.object.lower().strip()
                and claim_rel not in self._MULTI_VALUED_RELATIONS
            ):
                return ex
        return None

    @staticmethod
    def _check_plausibility(claim: ExtractedClaim) -> Tuple[bool, str]:
        if claim.relation == "quantitative":
            m = re.search(r"[\d.,]+", claim.object)
            if m:
                try:
                    num = float(m.group().replace(",", ""))
                    if abs(num) > 1e15:
                        return False, f"Implausible quantity: {num}"
                except ValueError:
                    pass

        if len(claim.subject) > 100 or len(claim.object) > 100:
            return False, "Claim components suspiciously long"

        if claim.subject.lower() == claim.object.lower():
            return False, "Tautological claim (subject == object)"

        return True, ""

    @staticmethod
    def _count_corroboration(
        claim: ExtractedClaim,
        existing: List[ExtractedClaim],
    ) -> int:
        cs, cr, co = (
            claim.subject.lower().strip(),
            claim.relation.lower().strip(),
            claim.object.lower().strip(),
        )
        return sum(
            1 for ex in existing
            if (
                ex.subject.lower().strip() == cs
                and ex.relation.lower().strip() == cr
                and ex.object.lower().strip() == co
                and ex.source != claim.source
            )
        )

    def _source_credibility(self, source: str) -> float:
        src = source.lower()
        if src in self.SOURCE_CREDIBILITY:
            return self.SOURCE_CREDIBILITY[src]
        for key, val in self.SOURCE_CREDIBILITY.items():
            if key in src:
                return val
        return 0.50


# ── Learning Engine ──────────────────────────────────────────────────────────

_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "can", "shall",
    "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "and", "but", "or", "not", "no", "nor",
    "so", "yet", "both", "either", "neither", "each", "every",
    "all", "any", "few", "more", "most", "some", "such", "than",
    "too", "very", "just", "about", "up", "out", "if", "then",
    "that", "this", "these", "those", "it", "its", "what", "which",
    "who", "whom", "how", "when", "where", "why",
})


def _extract_keywords(text: str) -> List[str]:
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [w for w in words if w not in _STOP_WORDS]


class LearningEngine:
    """Continuous learning through knowledge acquisition and validation.

    The learning loop:
    1. Every interaction → extract claims
    2. Validate claims against existing knowledge
    3. Accepted claims → persistent store
    4. Track failures → identify knowledge gaps
    5. Periodically generalize → form abstract rules
    """

    def __init__(self, auto_bootstrap: bool = True) -> None:
        self._extractor = ClaimExtractor()
        self._validator = KnowledgeValidator()
        self._claims: Dict[str, ExtractedClaim] = {}
        self._learning_log: List[LearningEvent] = []
        self._failure_log: List[Dict[str, Any]] = []
        self._generalizations: List[Dict[str, Any]] = []
        self._total_claims_extracted = 0
        self._total_claims_accepted = 0
        self._total_interactions = 0
        self._semantic = None

        self._persistent_store: Optional[Any] = None
        if LearnableStore is not None:
            _data_dir = os.environ.get("NRS_DATA_DIR", "")
            if not _data_dir:
                _data_dir = os.path.join(os.path.expanduser("~"), ".nrs")
            os.makedirs(_data_dir, exist_ok=True)
            store_path = os.path.join(_data_dir, "learnable_store.json")
            self._persistent_store = LearnableStore(
                decay=0.005, reinforcement=0.1,
                conflict_resolution="revision",
                backing="disk", backing_path=store_path,
            )
            logger.info("LearnableStore path: %s", store_path)

        if auto_bootstrap:
            try:
                self.bootstrap_from_commonsense()
            except Exception:
                logger.debug("Commonsense bootstrap skipped", exc_info=True)
            try:
                self.bootstrap_from_knowledge_packs()
            except Exception:
                logger.debug("Knowledge pack bootstrap skipped", exc_info=True)

    def set_semantic_engine(self, engine):
        """Inject semantic engine for improved claim relevance."""
        self._semantic = engine

    # ── Knowledge Bootstrapping ──────────────────────────────────────────

    _RELATION_ALIASES: Dict[str, str] = {
        "is_a": "is_a", "is a": "is_a", "isa": "is_a", "is": "is_a",
        "are": "is_a", "was": "is_a", "were": "is_a",
        "causes": "causes", "cause": "causes", "leads to": "causes",
        "results in": "causes", "triggers": "causes",
        "produces": "produces", "produce": "produces",
        "enables": "enables", "enable": "enables", "allows": "enables",
        "inhibits": "inhibits", "prevents": "inhibits",
        "blocks": "inhibits", "reduces": "inhibits",
        "part_of": "part_of", "part of": "part_of",
        "contains": "contains", "includes": "contains",
        "located_in": "located_in", "located in": "located_in",
        "used_for": "used_for", "used for": "used_for",
        "correlates": "correlates", "correlates_with": "correlates",
        "contradicts": "contradicts",
    }

    def _normalize_relation(self, rel: str) -> str:
        low = rel.lower().strip().replace("_", " ")
        return self._RELATION_ALIASES.get(low, self._RELATION_ALIASES.get(rel.lower().strip(), rel.lower().strip()))

    def bootstrap_from_commonsense(self) -> Dict[str, int]:
        """Seed the learning engine from the commonsense knowledge graph.

        Converts graph edges into ExtractedClaims so generalization and ILP
        can work immediately, before any user interactions.
        """
        try:
            from .reasoning_graph import CausalGraph, RelationType
            from .reasoning_commonsense import CommonSenseBootstrapper
        except ImportError:
            return {"status": "import_failed", "claims": 0}

        graph = CausalGraph()
        boot = CommonSenseBootstrapper(graph)
        boot.bootstrap_all()

        added = 0
        for edge in graph.all_edges():
            rel = self._normalize_relation(edge.relation.value if hasattr(edge.relation, 'value') else str(edge.relation))
            claim = ExtractedClaim(
                subject=edge.source,
                relation=rel,
                object=edge.target,
                original_text=f"{edge.source} {rel} {edge.target}",
                confidence=edge.confidence,
                source="commonsense_bootstrap",
            )
            if claim.claim_hash not in self._claims:
                self._claims[claim.claim_hash] = claim
                added += 1
        self._total_claims_extracted += added
        self._total_claims_accepted += added
        return {"claims_added": added, "total_claims": len(self._claims)}

    def bootstrap_from_knowledge_packs(self, knowledge_dir: Optional[str] = None) -> Dict[str, int]:
        """Ingest structured facts from knowledge JSON packs into the claim store.

        Each JSON file contains { "domain": "...", "facts": [{"text": "...", "confidence": ...}] }.
        Facts are converted to claims using the knowledge extractor (spaCy) when
        available, falling back to the claim extractor for regex triples.
        """
        import json as _json
        if knowledge_dir is None:
            knowledge_dir = os.path.join(os.path.dirname(__file__), "knowledge")
        if not os.path.isdir(knowledge_dir):
            return {"status": "dir_not_found", "claims": 0}

        added = 0
        files_processed = 0
        for fname in sorted(os.listdir(knowledge_dir)):
            if not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(knowledge_dir, fname), "r") as fh:
                    data = _json.load(fh)
            except Exception:
                continue
            domain = data.get("domain", fname.replace(".json", ""))
            for fact in data.get("facts", []):
                text = fact.get("text", "")
                conf = fact.get("confidence", 0.7)
                if not text or len(text) < 10:
                    continue
                claims = self._extractor.extract(text, source=f"knowledge:{domain}")
                for claim in claims:
                    claim.confidence = max(claim.confidence, conf * 0.8)
                    if claim.claim_hash not in self._claims:
                        self._claims[claim.claim_hash] = claim
                        added += 1
            files_processed += 1

        self._total_claims_extracted += added
        self._total_claims_accepted += added
        return {"files": files_processed, "claims_added": added, "total_claims": len(self._claims)}

    def bootstrap_from_spacy_extraction(self, texts: List[str]) -> Dict[str, int]:
        """Extract claims from texts using the spaCy-backed KnowledgeExtractor."""
        try:
            from .knowledge_extraction import KnowledgeExtractor
            ke = KnowledgeExtractor()
            if not ke.spacy_available:
                return {"status": "spacy_unavailable", "claims": 0}
        except ImportError:
            return {"status": "import_failed", "claims": 0}

        added = 0
        for text in texts:
            result = ke.full_extraction(text, source="bootstrap")
            for triple in result.get("triples", []):
                subj = triple.subject if hasattr(triple, "subject") else triple.get("subject", "")
                rel = triple.relation if hasattr(triple, "relation") else triple.get("relation", "")
                obj = triple.object if hasattr(triple, "object") else triple.get("object", "")
                conf = triple.confidence if hasattr(triple, "confidence") else triple.get("confidence", 0.5)
                rel = self._normalize_relation(rel)
                claim = ExtractedClaim(
                    subject=subj.strip(), relation=rel,
                    object=obj.strip(),
                    original_text=f"{subj} {rel} {obj}",
                    confidence=conf,
                    source="spacy_extraction",
                )
                if claim.claim_hash not in self._claims:
                    self._claims[claim.claim_hash] = claim
                    added += 1
        self._total_claims_extracted += added
        self._total_claims_accepted += added
        return {"claims_added": added, "total_claims": len(self._claims)}

    # ── Core Learning Loop ───────────────────────────────────────────────

    def learn_from_interaction(
        self,
        query: str,
        response: str,
        conversation_history: List[Dict[str, Any]],
        response_confidence: float,
        web_facts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Process a complete interaction and extract knowledge.

        Extracts claims from the conversation history, the query-response
        pair, and any web facts retrieved during the interaction.
        """
        self._total_interactions += 1
        result: Dict[str, Any] = {
            "interaction": self._total_interactions,
            "claims_extracted": 0,
            "claims_accepted": 0,
            "claims_rejected": 0,
            "claims_pending": 0,
            "contradictions": 0,
            "events": [],
        }

        conv_claims = self._extractor.extract_from_conversation(
            conversation_history, source="conversation",
        )
        qr_claims = self._extractor.extract(
            f"{query}. {response}", source="conversation:assistant",
        )
        web_claims: List[ExtractedClaim] = []
        if web_facts:
            for fact_text in web_facts:
                web_claims.extend(self._extractor.extract(fact_text, source="web"))

        all_new = conv_claims + qr_claims + web_claims
        seen: Set[str] = set()
        deduplicated: List[ExtractedClaim] = []
        for c in all_new:
            if c.claim_hash not in seen and c.claim_hash not in self._claims:
                seen.add(c.claim_hash)
                deduplicated.append(c)

        result["claims_extracted"] = len(deduplicated)
        self._total_claims_extracted += len(deduplicated)

        existing_list = list(self._claims.values())

        for claim in deduplicated:
            verdict, adj, reason = self._validator.validate(claim, existing_list)

            if verdict == "accept":
                claim.confidence = min(0.95, claim.confidence * adj)
                self._claims[claim.claim_hash] = claim
                existing_list.append(claim)
                self._total_claims_accepted += 1
                result["claims_accepted"] += 1
                event = LearningEvent("new_fact", claim, "accepted", reason)

                if self._persistent_store is not None:
                    self._persistent_store.store(
                        text=claim.original_text,
                        confidence=claim.confidence,
                        domain=getattr(claim, "domain", "general"),
                        source=getattr(claim, "source", ""),
                    )

            elif verdict == "reject":
                result["claims_rejected"] += 1
                event_type = (
                    "contradiction"
                    if "contradict" in reason.lower()
                    else "new_fact"
                )
                if event_type == "contradiction":
                    result["contradictions"] += 1
                event = LearningEvent(event_type, claim, "rejected", reason)

            else:
                result["claims_pending"] += 1
                event = LearningEvent("new_fact", claim, "pending_validation", reason)

            self._learning_log.append(event)
            result["events"].append(event.to_dict())

        if response_confidence < 0.5:
            self.record_failure(
                query,
                f"Low confidence response ({response_confidence:.2f})",
            )

        return result

    # ── Failure Tracking ─────────────────────────────────────────────────

    def record_failure(self, query: str, reason: str) -> None:
        """Record a query the system couldn't answer well."""
        self._failure_log.append({
            "query": query[:500],
            "reason": reason,
            "timestamp": time.time(),
            "keywords": _extract_keywords(query),
        })
        logger.debug("Recorded failure: %s — %s", query[:80], reason)

    def get_knowledge_gaps(self, top_k: int = 20) -> List[Dict[str, Any]]:
        """Return most common failure patterns — where do we need to learn?

        Groups failures by keyword overlap and returns the most frequent
        gap areas.
        """
        if not self._failure_log:
            return []

        keyword_counter: Counter = Counter()
        keyword_examples: Dict[str, List[str]] = defaultdict(list)

        for entry in self._failure_log:
            for kw in entry.get("keywords", []):
                keyword_counter[kw] += 1
                if len(keyword_examples[kw]) < 3:
                    keyword_examples[kw].append(entry["query"][:100])

        return [
            {
                "topic": kw,
                "failure_count": count,
                "example_queries": keyword_examples[kw],
            }
            for kw, count in keyword_counter.most_common(top_k)
        ]

    # ── Generalization ───────────────────────────────────────────────────

    def generalize(self, min_group: int = 2) -> List[Dict[str, Any]]:
        """Look for patterns across claims and form abstract rules.

        Groups claims by relation type, then looks for shared objects to
        form generalizations.

        Example — if we have:
          - "smoking causes cancer"
          - "radiation causes cancer"
        We generalize: "multiple agents (2) causes cancer"
        """
        new_generalizations: List[Dict[str, Any]] = []

        obj_groups: Dict[str, Dict[str, List[str]]] = defaultdict(
            lambda: defaultdict(list),
        )
        for claim in self._claims.values():
            rel = self._normalize_relation(claim.relation)
            obj_groups[rel][claim.object.lower().strip()].append(
                claim.subject,
            )

        for relation, by_obj in obj_groups.items():
            for obj, subjects in by_obj.items():
                if len(subjects) < min_group:
                    continue
                if any(
                    g["relation"] == relation
                    and g.get("shared_object") == obj
                    for g in self._generalizations
                ):
                    continue
                gen = {
                    "relation": relation,
                    "shared_object": obj,
                    "subjects": subjects,
                    "count": len(subjects),
                    "rule": f"Multiple agents ({len(subjects)}) {relation} {obj}",
                    "formed_at": time.time(),
                }
                self._generalizations.append(gen)
                new_generalizations.append(gen)

        subj_groups: Dict[str, Dict[str, List[str]]] = defaultdict(
            lambda: defaultdict(list),
        )
        for claim in self._claims.values():
            rel = self._normalize_relation(claim.relation)
            subj_groups[rel][claim.subject.lower().strip()].append(
                claim.object,
            )

        for relation, by_subj in subj_groups.items():
            for subj, objects in by_subj.items():
                if len(objects) < min_group:
                    continue
                if any(
                    g["relation"] == relation
                    and g.get("shared_subject") == subj
                    for g in self._generalizations
                ):
                    continue
                gen = {
                    "relation": relation,
                    "shared_subject": subj,
                    "objects": objects,
                    "count": len(objects),
                    "rule": f"{subj} {relation} multiple targets ({len(objects)})",
                    "formed_at": time.time(),
                }
                self._generalizations.append(gen)
                new_generalizations.append(gen)

        return new_generalizations

    # ── Inductive Logic Programming ──────────────────────────────────────

    def generalize_ilp(self, min_coverage: int = 2,
                         max_clause_len: int = 3) -> List[Dict[str, Any]]:
        """Learn first-order Horn clauses from extracted claims.

        Implements a top-down FOIL-style search:
          1. Build a relation index from claims
          2. For each relation, find variable bindings that cover >=min_coverage examples
          3. Extend clauses by adding body literals that improve precision
          4. Score by coverage * precision, prune by minimum description length

        Returns new rules as dicts with 'head', 'body', 'coverage', 'precision',
        'confidence', 'examples'.
        """
        rel_index: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        entity_rels: Dict[str, Set[str]] = defaultdict(set)

        for claim in self._claims.values():
            s = claim.subject.lower().strip()
            o = claim.object.lower().strip()
            r = claim.relation.lower().strip()
            rel_index[r].append((s, o))
            entity_rels[s].add(r)
            entity_rels[o].add(r)

        learned_rules: List[Dict[str, Any]] = []
        seen_signatures: Set[str] = set()

        for target_rel, pairs in rel_index.items():
            if len(pairs) < min_coverage:
                continue

            subjects = [p[0] for p in pairs]
            objects = [p[1] for p in pairs]

            for body_rel, body_pairs in rel_index.items():
                if body_rel == target_rel:
                    continue

                chain_via_obj = []
                for s, o in pairs:
                    for bs, bo in body_pairs:
                        if o == bs:
                            chain_via_obj.append((s, o, bo))

                if len(chain_via_obj) >= min_coverage:
                    sig = f"{target_rel}(X,Y) :- {body_rel}(Y,Z)"
                    if sig not in seen_signatures:
                        seen_signatures.add(sig)
                        coverage = len(chain_via_obj)
                        total_possible = len(pairs)
                        precision = coverage / max(total_possible, 1)
                        confidence = min(0.95, 0.5 + precision * 0.4
                                         + min(coverage / 10, 0.3))
                        learned_rules.append({
                            "head": f"{target_rel}(X, Y)",
                            "body": [f"{body_rel}(Y, Z)"],
                            "rule_text": (f"If X {target_rel} Y and "
                                          f"Y {body_rel} Z, then X "
                                          f"indirectly relates to Z via "
                                          f"{target_rel}+{body_rel}"),
                            "coverage": coverage,
                            "precision": round(precision, 3),
                            "confidence": round(confidence, 3),
                            "examples": chain_via_obj[:5],
                            "formed_at": time.time(),
                        })

                chain_via_subj = []
                for s, o in pairs:
                    for bs, bo in body_pairs:
                        if s == bs:
                            chain_via_subj.append((s, o, bo))

                if len(chain_via_subj) >= min_coverage:
                    sig = f"{target_rel}(X,Y) :- {body_rel}(X,Z)"
                    if sig not in seen_signatures:
                        seen_signatures.add(sig)
                        coverage = len(chain_via_subj)
                        total_possible = len(pairs)
                        precision = coverage / max(total_possible, 1)
                        confidence = min(0.95, 0.5 + precision * 0.4
                                         + min(coverage / 10, 0.3))
                        learned_rules.append({
                            "head": f"{target_rel}(X, Y)",
                            "body": [f"{body_rel}(X, Z)"],
                            "rule_text": (f"Entities that {target_rel} "
                                          f"something also tend to "
                                          f"{body_rel} something"),
                            "coverage": coverage,
                            "precision": round(precision, 3),
                            "confidence": round(confidence, 3),
                            "examples": chain_via_subj[:5],
                            "formed_at": time.time(),
                        })

            subj_counter: Counter = Counter(subjects)
            frequent_subjs = [s for s, c in subj_counter.items()
                              if c >= min_coverage]
            for fs in frequent_subjs:
                objs_for_subj = [o for s, o in pairs if s == fs]
                common_rels: Set[str] = set()
                for o in objs_for_subj:
                    common_rels.update(entity_rels.get(o, set()))
                common_rels.discard(target_rel)

                for cr in common_rels:
                    cr_objs = {o for s, o in rel_index.get(cr, [])
                               if s in set(objs_for_subj)}
                    if len(cr_objs) >= min_coverage:
                        sig = f"{target_rel}({fs},Y) => {cr}(Y,?)"
                        if sig not in seen_signatures:
                            seen_signatures.add(sig)
                            learned_rules.append({
                                "head": f"{cr}(Y, ?)",
                                "body": [f"{target_rel}({fs}, Y)"],
                                "rule_text": (f"Things that {fs} {target_rel} "
                                              f"tend to {cr} something"),
                                "coverage": len(cr_objs),
                                "precision": round(len(cr_objs) / len(objs_for_subj), 3),
                                "confidence": round(min(0.9, 0.4 + len(cr_objs) * 0.1), 3),
                                "examples": list(cr_objs)[:5],
                                "formed_at": time.time(),
                            })

        learned_rules.sort(key=lambda r: r["coverage"] * r["confidence"],
                           reverse=True)

        for rule in learned_rules:
            if not any(g.get("head") == rule["head"]
                       and g.get("body") == rule["body"]
                       for g in self._generalizations):
                self._generalizations.append(rule)

        return learned_rules

    # ── Query-Time Retrieval ─────────────────────────────────────────────

    def get_claims_for_query(
        self, query: str, top_k: int = 10,
    ) -> List[ExtractedClaim]:
        """Find claims relevant to a query using keyword overlap scoring."""
        if self._semantic is not None:
            try:
                scored = []
                for claim_hash, claim in self._claims.items():
                    claim_text = f"{claim.subject} {claim.relation} {claim.object}"
                    sim = self._semantic.similarity(query, claim_text)
                    if sim > 0.05:
                        scored.append((claim, sim))
                scored.sort(key=lambda x: x[1], reverse=True)
                if scored:
                    return [c for c, s in scored[:top_k]]
            except Exception as exc:
                logger.debug("Semantic claim search failed: %s", exc)

        query_keywords = set(_extract_keywords(query))
        if not query_keywords:
            return []

        scored: List[Tuple[float, ExtractedClaim]] = []
        for claim in self._claims.values():
            claim_kws: Set[str] = set()
            claim_kws.update(
                w.lower() for w in claim.subject.split() if len(w) > 2
            )
            claim_kws.update(
                w.lower() for w in claim.object.split() if len(w) > 2
            )
            overlap = query_keywords & claim_kws
            if overlap:
                score = (
                    len(overlap) / max(len(query_keywords), 1)
                ) * claim.confidence
                scored.append((score, claim))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [claim for _, claim in scored[:top_k]]

    # ── Persistence (Redis) ──────────────────────────────────────────────

    def save_to_redis(self, redis_client: Any = None) -> int:
        """Persist all claims, generalizations, and failure log to Redis."""
        rc = redis_client or _get_redis()
        if rc is None:
            logger.warning("No Redis client available — skipping save")
            return 0

        count = 0
        pipe = rc.pipeline()
        for claim_hash, claim in self._claims.items():
            key = f"nrs:learning:claim:{claim_hash}"
            pipe.hset(key, mapping={
                "subject": claim.subject,
                "relation": claim.relation,
                "object": claim.object,
                "original_text": claim.original_text[:500],
                "confidence": str(claim.confidence),
                "source": claim.source,
                "extracted_at": str(claim.extracted_at),
                "claim_hash": claim.claim_hash,
            })
            count += 1
            if count % 500 == 0:
                pipe.execute()
                pipe = rc.pipeline()
        pipe.execute()

        if self._generalizations:
            rc.set(
                "nrs:learning:generalizations",
                json.dumps(self._generalizations),
            )
        if self._failure_log:
            rc.set(
                "nrs:learning:failures",
                json.dumps(self._failure_log[-1000:]),
            )

        logger.info("Saved %d claims to Redis", count)
        return count

    def load_from_redis(self, redis_client: Any = None) -> int:
        """Load claims, generalizations, and failure log from Redis."""
        rc = redis_client or _get_redis()
        if rc is None:
            logger.warning("No Redis client available — skipping load")
            return 0

        count = 0
        cursor = 0
        while True:
            cursor, keys = rc.scan(
                cursor, match="nrs:learning:claim:*", count=500,
            )
            for key in keys:
                data = rc.hgetall(key)
                if not data:
                    continue
                data = {
                    (k.decode() if isinstance(k, bytes) else k):
                    (v.decode() if isinstance(v, bytes) else v)
                    for k, v in data.items()
                }
                claim = ExtractedClaim.from_dict(data)
                if claim.claim_hash not in self._claims:
                    self._claims[claim.claim_hash] = claim
                    count += 1
            if cursor == 0:
                break

        raw = rc.get("nrs:learning:generalizations")
        if raw:
            self._generalizations = json.loads(
                raw.decode() if isinstance(raw, bytes) else raw,
            )

        raw = rc.get("nrs:learning:failures")
        if raw:
            self._failure_log = json.loads(
                raw.decode() if isinstance(raw, bytes) else raw,
            )

        logger.info("Loaded %d claims from Redis", count)
        return count

    # ── Persistence ────────────────────────────────────────────────────

    def _claims_path(self) -> str:
        data_dir = os.environ.get("NRS_DATA_DIR", "")
        if not data_dir:
            data_dir = os.path.join(os.path.expanduser("~"), ".nrs")
        os.makedirs(data_dir, exist_ok=True)
        return os.path.join(data_dir, "learned_claims.json")

    def save_learned_knowledge(self) -> Dict[str, Any]:
        """Persist user-learned claims (non-bootstrap) to JSON for restart survival."""
        import json as _json
        user_claims = [
            {"subject": c.subject, "relation": c.relation, "object": c.object,
             "confidence": c.confidence, "source": c.source,
             "original_text": c.original_text, "extracted_at": c.extracted_at}
            for c in self._claims.values()
            if c.source not in ("commonsense_bootstrap", "knowledge:*")
            and not c.source.startswith("knowledge:")
        ]
        path = self._claims_path()
        with open(path, "w") as fh:
            _json.dump({"claims": user_claims, "generalizations": self._generalizations}, fh)
        return {"path": path, "claims_saved": len(user_claims)}

    def load_learned_knowledge(self) -> Dict[str, Any]:
        """Restore user-learned claims from JSON on startup."""
        import json as _json
        path = self._claims_path()
        if not os.path.exists(path):
            return {"status": "no_file", "claims": 0}
        try:
            with open(path, "r") as fh:
                data = _json.load(fh)
        except Exception:
            return {"status": "parse_error", "claims": 0}
        added = 0
        for item in data.get("claims", []):
            claim = ExtractedClaim(
                subject=item["subject"], relation=item["relation"],
                object=item["object"], confidence=item.get("confidence", 0.7),
                source=item.get("source", "restored"),
                original_text=item.get("original_text", ""),
                extracted_at=item.get("extracted_at", time.time()),
            )
            if claim.claim_hash not in self._claims:
                self._claims[claim.claim_hash] = claim
                added += 1
        for gen in data.get("generalizations", []):
            if not any(g.get("rule") == gen.get("rule") for g in self._generalizations):
                self._generalizations.append(gen)
        return {"claims_restored": added, "total_claims": len(self._claims)}

    # ── Stats ────────────────────────────────────────────────────────────

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_claims": len(self._claims),
            "total_extracted": self._total_claims_extracted,
            "total_accepted": self._total_claims_accepted,
            "acceptance_rate": (
                self._total_claims_accepted
                / max(self._total_claims_extracted, 1)
            ),
            "total_interactions": self._total_interactions,
            "failure_count": len(self._failure_log),
            "generalizations": len(self._generalizations),
            "learning_events": len(self._learning_log),
            "claims_by_relation": dict(Counter(
                c.relation for c in self._claims.values()
            )),
            "claims_by_source": dict(Counter(
                c.source.split(":")[0] for c in self._claims.values()
            )),
        }


# ── Redis Helper ─────────────────────────────────────────────────────────────

def _get_redis() -> Any:
    """Attempt to get a Redis client from environment config."""
    try:
        import redis  # type: ignore[import-untyped]
        host = os.environ.get("REDIS_HOST", "localhost")
        port = int(os.environ.get("REDIS_PORT", "6379"))
        pw = os.environ.get("REDIS_PASSWORD", "") or None
        db = int(os.environ.get("NRS_KNOWLEDGE_REDIS_DB", "2"))
        rc = redis.Redis(
            host=host, port=port, password=pw, db=db,
            decode_responses=True, socket_connect_timeout=3,
        )
        rc.ping()
        return rc
    except Exception as exc:
        logger.warning("Redis connection failed for learning engine: %s", exc)
        return None
