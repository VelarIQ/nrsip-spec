"""NRS Working Memory — Active Cognitive Workspace.

Models the brain's working memory:
1. Limited capacity active buffer (like human ~7±2 items)
2. Attention focus (what are we thinking about right now?)
3. Open question tracking (what haven't we resolved?)
4. Context maintenance (what's the conversation about?)
5. Salience scoring (what's important right now?)
6. Decay (old items fade unless refreshed)

This is what makes multi-turn conversations coherent:
the system maintains an active model of what's being discussed,
what's been established, what's still open, and what matters.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
import uuid
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("nrs.working_memory")


# ── Identifiers ──────────────────────────────────────────────────────────────

def _uid(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def _now() -> float:
    return time.time()


# ── Enums ────────────────────────────────────────────────────────────────────

class ItemType(str, Enum):
    FACT = "fact"
    QUESTION = "question"
    CLAIM = "claim"
    ENTITY = "entity"
    GOAL = "goal"
    EMOTION = "emotion"
    TOPIC = "topic"
    REFERENCE = "reference"


class ConversationPhase(str, Enum):
    OPENING = "opening"
    EXPLORING = "exploring"
    DEEPENING = "deepening"
    CONCLUDING = "concluding"
    FOLLOWING_UP = "following_up"


# ── Data Objects ─────────────────────────────────────────────────────────────

@dataclass
class MemoryItem:
    content: Any
    item_type: ItemType
    item_id: str = field(default_factory=lambda: _uid("mi-"))
    salience: float = 0.5
    created_at: float = field(default_factory=_now)
    last_accessed: float = field(default_factory=_now)
    access_count: int = 0
    source: str = ""
    associations: Set[str] = field(default_factory=set)
    decay_rate: float = 0.05

    @property
    def age_seconds(self) -> float:
        return _now() - self.created_at

    def refresh(self, salience_boost: float = 0.15) -> None:
        """Touch this item — bump salience and access bookkeeping."""
        self.last_accessed = _now()
        self.access_count += 1
        self.salience = min(self.salience + salience_boost, 1.0)

    def apply_decay(self, turns_elapsed: int = 1) -> None:
        """Exponential decay: salience *= (1 - rate)^turns."""
        self.salience *= (1.0 - self.decay_rate) ** turns_elapsed
        self.salience = max(self.salience, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "content": self.content,
            "item_type": self.item_type.value,
            "salience": round(self.salience, 4),
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "source": self.source,
            "associations": sorted(self.associations),
            "decay_rate": self.decay_rate,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> MemoryItem:
        return cls(
            item_id=d.get("item_id", _uid("mi-")),
            content=d["content"],
            item_type=ItemType(d["item_type"]),
            salience=d.get("salience", 0.5),
            created_at=d.get("created_at", _now()),
            last_accessed=d.get("last_accessed", _now()),
            access_count=d.get("access_count", 0),
            source=d.get("source", ""),
            associations=set(d.get("associations", [])),
            decay_rate=d.get("decay_rate", 0.05),
        )


@dataclass
class AttentionFocus:
    primary_topic: str = ""
    secondary_topics: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)
    established_facts: List[str] = field(default_factory=list)
    emotional_state: str = "neutral"
    conversation_phase: ConversationPhase = ConversationPhase.OPENING
    turn_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_topic": self.primary_topic,
            "secondary_topics": self.secondary_topics,
            "open_questions": self.open_questions,
            "established_facts": self.established_facts,
            "emotional_state": self.emotional_state,
            "conversation_phase": self.conversation_phase.value,
            "turn_count": self.turn_count,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> AttentionFocus:
        return cls(
            primary_topic=d.get("primary_topic", ""),
            secondary_topics=d.get("secondary_topics", []),
            open_questions=d.get("open_questions", []),
            established_facts=d.get("established_facts", []),
            emotional_state=d.get("emotional_state", "neutral"),
            conversation_phase=ConversationPhase(d.get("conversation_phase", "opening")),
            turn_count=d.get("turn_count", 0),
        )


# ── Question Detection ───────────────────────────────────────────────────────

_IMPLICIT_QUESTION_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bi(?:'m| am) (?:wondering|curious|unsure|not sure)\b",
        r"\bi wonder\b",
        r"\bcan you (?:tell|explain|clarify|help)\b",
        r"\bwhat about\b",
        r"\bhow come\b",
        r"\bi(?:'d| would) (?:like|love|want) to (?:know|understand)\b",
        r"\bcould you\b",
        r"\bis it (?:possible|true|correct)\b",
        r"\bdo you (?:know|think)\b",
        r"\bany idea\b",
        r"\bnot clear (?:to me|whether|if)\b",
    ]
]

_EMOTION_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(frustrated|angry|annoyed|irritated)\b", "frustrated"),
    (r"\b(confused|lost|don't understand|unclear)\b", "confused"),
    (r"\b(thanks|thank you|grateful|appreciate)\b", "grateful"),
    (r"\b(excited|amazing|awesome|great)\b", "excited"),
    (r"\b(worried|concerned|anxious|nervous)\b", "worried"),
    (r"\b(sorry|apologize|my mistake)\b", "apologetic"),
    (r"\b(urgent|asap|immediately|critical)\b", "urgent"),
]


_MAX_EXTRACTED_QUESTIONS = 30

# Implicit questions: sentence starts with these words (case-insensitive).
_IMPLICIT_QUESTION_START_RE = re.compile(
    r"(?is)^\s*("
    r"how|what|why|when|where|who|which|"
    r"can|could|would|should|"
    r"is|are|do|does|did"
    r")\b",
)


def _extract_questions(text: str) -> List[str]:
    """Extract explicit (?), implicit (wh-words / modals / auxiliaries), and pattern-based questions."""
    questions: List[str] = []
    seen: Set[str] = set()

    def _add(q: str) -> None:
        q = " ".join(q.split())
        if len(q) < 4 or q in seen:
            return
        seen.add(q)
        questions.append(q)

    # 1) Explicit: spans ending with ?
    for match in re.finditer(r"([^.!?\n]*\?)", text):
        q = match.group(1).strip()
        if len(q) > 5:
            _add(q)
        if len(questions) >= _MAX_EXTRACTED_QUESTIONS:
            return questions[:_MAX_EXTRACTED_QUESTIONS]

    # 2) Implicit: sentences that start with question words / auxiliaries (not already ?-terminated above)
    for raw in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = raw.strip()
        if not s or len(s) < 6:
            continue
        if s.endswith("?"):
            continue
        if _IMPLICIT_QUESTION_START_RE.match(s):
            _add(s)
        if len(questions) >= _MAX_EXTRACTED_QUESTIONS:
            return questions[:_MAX_EXTRACTED_QUESTIONS]

    # 3) Phrase patterns (wondering, could you, etc.)
    for pattern in _IMPLICIT_QUESTION_PATTERNS:
        for match in pattern.finditer(text):
            start = max(0, match.start() - 40)
            end = min(len(text), match.end() + 60)
            context = text[start:end].strip()
            sentence_end = context.find(".")
            if sentence_end > 0:
                context = context[:sentence_end]
            if context:
                _add(context)
            if len(questions) >= _MAX_EXTRACTED_QUESTIONS:
                return questions[:_MAX_EXTRACTED_QUESTIONS]

    return questions[:_MAX_EXTRACTED_QUESTIONS]


def _extract_entities(text: str) -> List[str]:
    """Named-entity extraction via capitalisation, patterns, and heuristics."""
    entities: Set[str] = set()

    for match in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text):
        candidate = match.group(1)
        if len(candidate) > 2 and candidate.lower() not in _STOP_WORDS:
            entities.add(candidate)

    for match in re.finditer(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})*\b", text):
        candidate = match.group(0)
        if len(candidate) > 1 and candidate not in ("I", "A"):
            entities.add(candidate)

    for match in re.finditer(r'"([^"]{2,})"', text):
        entities.add(match.group(1).strip())
    for match in re.finditer(r"'([^']{2,})'", text):
        entities.add(match.group(1).strip())

    words = re.findall(r"\b[a-zA-Z]{6,}\b", text)
    for w in words:
        if w.lower() not in _STOP_WORDS:
            entities.add(w.lower())

    for match in re.finditer(r"\b\d+(?:\.\d+)?(?:\s*(?:percent|%|million|billion|thousand|kg|mb|gb))?\b", text, re.IGNORECASE):
        entities.add(match.group(0).strip())

    _DETERMINERS = re.compile(r"\b(?:the|a|an|this|that)\s+([a-zA-Z]{3,})\b", re.IGNORECASE)
    for match in _DETERMINERS.finditer(text):
        noun = match.group(1).lower()
        if noun not in _STOP_WORDS:
            entities.add(noun)

    return sorted(entities)


_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "this", "that", "these",
    "those", "it", "its", "but", "and", "or", "nor", "not", "so", "yet",
    "for", "with", "about", "into", "through", "during", "before", "after",
    "above", "below", "from", "then", "than", "too", "very", "just",
    "because", "also", "here", "there", "when", "where", "why", "how",
    "all", "each", "every", "both", "few", "more", "most", "other",
    "some", "such", "only", "same", "what", "which", "who", "whom",
    "however", "therefore", "yes", "no", "okay", "well", "now",
})


def _detect_emotion(text: str) -> str:
    for pattern, emotion in _EMOTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return emotion
    return "neutral"


_NOUN_VERB_AMBIGUOUS = frozenset({
    "duck", "record", "bank", "light", "bat", "spring", "bark", "crane",
    "match", "ring", "seal", "fly", "date", "lead", "bow", "tear", "wind",
    "close", "live", "read", "minute", "object", "present", "produce",
    "project", "refuse", "subject", "suspect", "wound",
})

_PP_ATTACHMENT_RE = re.compile(
    r"\b(with|by|from|in|on|at|for|through|about|over)\s+\w+",
    re.IGNORECASE,
)


def _detect_ambiguity(text: str) -> List[str]:
    """Detect lexical and structural ambiguity in a sentence."""
    flags: List[str] = []
    words = set(re.findall(r"\b[a-z]+\b", text.lower()))

    ambig_words = words & _NOUN_VERB_AMBIGUOUS
    if ambig_words:
        for w in sorted(ambig_words):
            flags.append(
                f"Ambiguity: '{w}' can be noun or verb — which meaning is intended?"
            )

    pp_matches = list(_PP_ATTACHMENT_RE.finditer(text))
    word_list = text.split()
    if pp_matches and len(word_list) > 4:
        for m in pp_matches:
            prep = m.group(1).lower()
            pos = m.start()
            before = text[:pos].strip().split()
            if len(before) >= 2:
                flags.append(
                    f"Structural ambiguity: '{prep} ...' could modify "
                    f"different heads in the sentence"
                )
                break

    return flags


def _extract_topics(text: str) -> List[str]:
    """Extract salient noun-phrases as topic candidates."""
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    freq: Dict[str, int] = defaultdict(int)
    for w in words:
        if w not in _STOP_WORDS:
            freq[w] += 1
    ranked = sorted(freq, key=freq.get, reverse=True)  # type: ignore[arg-type]
    return ranked[:30]


# ── Working Memory ───────────────────────────────────────────────────────────

class WorkingMemory:
    """Active cognitive workspace with limited capacity.

    Maintains the 'mental model' of the current conversation:
    - Up to CAPACITY items in the active buffer
    - Salience-based eviction when full
    - Exponential decay per turn
    - Evicted items kept in history for potential recall
    """

    CAPACITY = 200

    def __init__(self, capacity: int | None = None) -> None:
        if capacity is not None:
            self.CAPACITY = capacity
        self._buffer: OrderedDict[str, MemoryItem] = OrderedDict()
        self._attention = AttentionFocus()
        self._history: List[MemoryItem] = []
        self._turn_count: int = 0
        self._max_history = 500

    # ── Core operations ──────────────────────────────────────────────────

    def attend(self, item: MemoryItem) -> None:
        """Add or refresh an item in working memory.

        If the item already exists, refresh it.  If at capacity, evict the
        lowest-salience item first.
        """
        if item.item_id in self._buffer:
            self._buffer[item.item_id].refresh()
            self._buffer.move_to_end(item.item_id)
            return

        while len(self._buffer) >= self.CAPACITY:
            self._evict_lowest()

        item.last_accessed = _now()
        self._buffer[item.item_id] = item

    def recall(self, query: str, top_k: int = 5) -> List[MemoryItem]:
        """Find items in working memory (and recent history) relevant to a query."""
        query_tokens = set(query.lower().split())
        scored: List[Tuple[float, MemoryItem]] = []

        for item in list(self._buffer.values()) + self._history[-50:]:
            score = self._relevance_score(item, query_tokens)
            if score > 0.01:
                scored.append((score, item))

        scored.sort(key=lambda t: t[0], reverse=True)
        results = [item for _, item in scored[:top_k]]

        for item in results:
            if item.item_id in self._buffer:
                item.refresh(salience_boost=0.05)

        return results

    def update_attention(self, query: str, response: str) -> None:
        """Update attention focus based on the latest interaction."""
        topics = _extract_topics(query + " " + response)
        questions = _extract_questions(query)
        entities = _extract_entities(query + " " + response)
        emotion = _detect_emotion(query)

        if topics:
            self._attention.primary_topic = topics[0]
            self._attention.secondary_topics = topics[1:5]

        for q in questions:
            if q not in self._attention.open_questions:
                self._attention.open_questions.append(q)

        answered = []
        for oq in self._attention.open_questions:
            oq_tokens = set(oq.lower().split())
            resp_tokens = set(response.lower().split())
            overlap = len(oq_tokens & resp_tokens) / max(len(oq_tokens), 1)
            if overlap > 0.4 and len(response) > 30:
                answered.append(oq)

        for a in answered:
            self._attention.open_questions.remove(a)
            if a not in self._attention.established_facts:
                self._attention.established_facts.append(f"Answered: {a[:80]}")

        if len(self._attention.established_facts) > 30:
            self._attention.established_facts = self._attention.established_facts[-30:]

        if emotion != "neutral":
            self._attention.emotional_state = emotion

        self._attention.conversation_phase = self._detect_phase()
        self._attention.turn_count = self._turn_count

        for entity in entities:
            self.attend(MemoryItem(
                content=entity,
                item_type=ItemType.ENTITY,
                salience=0.6,
                source="extraction",
                decay_rate=0.08,
            ))

    def get_context_for_response(self) -> Dict[str, Any]:
        """Package working memory state for response generation."""
        active_items = sorted(
            self._buffer.values(),
            key=lambda m: m.salience,
            reverse=True,
        )

        facts = [
            m.content for m in active_items
            if m.item_type == ItemType.FACT and m.salience > 0.2
        ]
        questions = [
            m.content for m in active_items
            if m.item_type == ItemType.QUESTION and m.salience > 0.15
        ]
        entities = [
            m.content for m in active_items
            if m.item_type == ItemType.ENTITY and m.salience > 0.15
        ]
        needs_attention = [
            m.content for m in active_items
            if m.item_type == ItemType.QUESTION and m.salience > 0.5
        ]

        return {
            "primary_topic": self._attention.primary_topic,
            "secondary_topics": self._attention.secondary_topics,
            "active_facts": facts,
            "active_questions": questions,
            "active_entities": entities,
            "open_questions": list(self._attention.open_questions),
            "established_facts": list(self._attention.established_facts[-10:]),
            "emotional_state": self._attention.emotional_state,
            "conversation_phase": self._attention.conversation_phase.value,
            "needs_attention": needs_attention,
            "buffer_usage": f"{len(self._buffer)}/{self.CAPACITY}",
            "turn_count": self._turn_count,
        }

    def decay_tick(self) -> None:
        """Apply exponential decay to all items.  Called each turn."""
        to_evict: List[str] = []
        for item_id, item in self._buffer.items():
            item.apply_decay(turns_elapsed=1)
            if item.salience < 0.01:
                to_evict.append(item_id)

        for item_id in to_evict:
            evicted = self._buffer.pop(item_id)
            self._history.append(evicted)

        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

    def _evict_lowest(self) -> None:
        """Remove lowest-salience item when at capacity."""
        if not self._buffer:
            return
        lowest_id = min(self._buffer, key=lambda k: self._buffer[k].salience)
        evicted = self._buffer.pop(lowest_id)
        self._history.append(evicted)
        logger.debug("Evicted item %s (salience %.4f)", lowest_id, evicted.salience)

    # ── Full-turn processing ─────────────────────────────────────────────

    def process_turn(
        self,
        query: str,
        response: str,
        extracted_claims: Optional[List[str]] = None,
        detected_entities: Optional[List[str]] = None,
    ) -> None:
        """Full working memory update for a conversation turn.

        1. Extract entities, questions, claims from query
        2. Update attention focus
        3. Refresh relevant items
        4. Apply decay
        5. Track open questions
        6. Update conversation phase
        """
        self._turn_count += 1

        questions = _extract_questions(query)
        for q in questions:
            self.attend(MemoryItem(
                content=q,
                item_type=ItemType.QUESTION,
                salience=0.8,
                source="user_query",
                decay_rate=0.03,
            ))

        entities = _extract_entities(query)
        if detected_entities:
            entities = list(set(entities) | set(detected_entities))
        for ent in entities:
            self.attend(MemoryItem(
                content=ent,
                item_type=ItemType.ENTITY,
                salience=0.6,
                source="extraction",
                decay_rate=0.08,
            ))

        if extracted_claims:
            for claim in extracted_claims:
                self.attend(MemoryItem(
                    content=claim,
                    item_type=ItemType.CLAIM,
                    salience=0.7,
                    source="response",
                    decay_rate=0.04,
                ))

        ambiguity_flags = _detect_ambiguity(query)
        for flag in ambiguity_flags:
            self.attend(MemoryItem(
                content=flag,
                item_type=ItemType.QUESTION,
                salience=0.85,
                source="ambiguity_detection",
                decay_rate=0.02,
            ))

        topics = _extract_topics(query)
        for t in topics[:3]:
            self.attend(MemoryItem(
                content=t,
                item_type=ItemType.TOPIC,
                salience=0.5,
                source="topic_extraction",
                decay_rate=0.10,
            ))

        relevant = self.recall(query, top_k=5)
        for item in relevant:
            if item.item_id in self._buffer:
                item.refresh(salience_boost=0.1)

        any_attended = bool(questions or entities or (extracted_claims) or topics)
        if not any_attended:
            self.attend(MemoryItem(
                content=query[:200],
                item_type=ItemType.TOPIC,
                salience=0.6,
                source="raw_query_fallback",
            ))

        self.update_attention(query, response)
        self.decay_tick()

    # ── Query helpers ────────────────────────────────────────────────────

    def get_open_questions(self) -> List[str]:
        """Return questions that were asked but not fully answered."""
        buffer_questions = [
            str(m.content) for m in self._buffer.values()
            if m.item_type == ItemType.QUESTION and m.salience > 0.1
        ]
        attention_questions = list(self._attention.open_questions)
        seen: Set[str] = set()
        merged: List[str] = []
        for q in buffer_questions + attention_questions:
            if q not in seen:
                seen.add(q)
                merged.append(q)
        return merged

    def get_conversation_summary(self) -> str:
        """Generate a natural language summary of working memory state."""
        ctx = self.get_context_for_response()
        lines: List[str] = []

        lines.append(f"Turn {self._turn_count}, phase: {ctx['conversation_phase']}")

        if ctx["primary_topic"]:
            lines.append(f"Discussing: {ctx['primary_topic']}")
            if ctx["secondary_topics"]:
                lines.append(f"  Also touching on: {', '.join(ctx['secondary_topics'][:3])}")

        if ctx["active_entities"]:
            lines.append(f"Key entities: {', '.join(str(e) for e in ctx['active_entities'][:5])}")

        if ctx["open_questions"]:
            lines.append(f"Open questions ({len(ctx['open_questions'])}):")
            for q in ctx["open_questions"][:3]:
                lines.append(f"  - {q}")

        if ctx["established_facts"]:
            lines.append(f"Established ({len(ctx['established_facts'])}):")
            for f in ctx["established_facts"][-3:]:
                lines.append(f"  - {f}")

        if ctx["emotional_state"] != "neutral":
            lines.append(f"Emotional tone: {ctx['emotional_state']}")

        lines.append(f"Buffer: {ctx['buffer_usage']}")
        return "\n".join(lines)

    # ── Persistence ──────────────────────────────────────────────────────

    def save_state(self) -> Dict[str, Any]:
        """Serialize for persistence."""
        return {
            "buffer": [item.to_dict() for item in self._buffer.values()],
            "attention": self._attention.to_dict(),
            "history": [item.to_dict() for item in self._history[-100:]],
            "turn_count": self._turn_count,
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        """Restore from persistence."""
        self._buffer.clear()
        for d in state.get("buffer", []):
            item = MemoryItem.from_dict(d)
            self._buffer[item.item_id] = item

        att = state.get("attention")
        if att:
            self._attention = AttentionFocus.from_dict(att)

        self._history = [MemoryItem.from_dict(d) for d in state.get("history", [])]
        self._turn_count = state.get("turn_count", 0)

    # ── Internals ────────────────────────────────────────────────────────

    def _relevance_score(self, item: MemoryItem, query_tokens: Set[str]) -> float:
        content_str = str(item.content).lower()
        content_tokens = set(content_str.split())

        if not query_tokens or not content_tokens:
            return item.salience * 0.1

        overlap = len(query_tokens & content_tokens)
        jaccard = overlap / max(len(query_tokens | content_tokens), 1)

        score = (jaccard * 0.5) + (item.salience * 0.3) + (min(item.access_count, 10) / 10 * 0.2)
        return score

    def _detect_phase(self) -> ConversationPhase:
        if self._turn_count <= 1:
            return ConversationPhase.OPENING

        n_questions = len(self._attention.open_questions)
        n_facts = len(self._attention.established_facts)

        if n_facts > 5 and n_questions <= 1:
            return ConversationPhase.CONCLUDING

        if n_facts > 3:
            return ConversationPhase.DEEPENING

        if self._turn_count > 8 and n_questions > 2:
            return ConversationPhase.FOLLOWING_UP

        return ConversationPhase.EXPLORING

    @property
    def stats(self) -> Dict[str, Any]:
        saliences = [m.salience for m in self._buffer.values()]
        type_counts: Dict[str, int] = defaultdict(int)
        for m in self._buffer.values():
            type_counts[m.item_type.value] += 1

        return {
            "buffer_size": len(self._buffer),
            "capacity": self.CAPACITY,
            "utilization": len(self._buffer) / max(self.CAPACITY, 1),
            "history_size": len(self._history),
            "turn_count": self._turn_count,
            "mean_salience": sum(saliences) / max(len(saliences), 1),
            "max_salience": max(saliences, default=0.0),
            "min_salience": min(saliences, default=0.0),
            "type_distribution": dict(type_counts),
            "open_questions": len(self._attention.open_questions),
            "established_facts": len(self._attention.established_facts),
            "conversation_phase": self._attention.conversation_phase.value,
            "emotional_state": self._attention.emotional_state,
        }


# ── Self Monitor ─────────────────────────────────────────────────────────────

class SelfMonitor:
    """Metacognitive self-monitoring — tracks system performance and
    identifies improvement opportunities.

    This is the beginning of genuine self-awareness:
    - Track what types of queries succeed vs fail
    - Identify systematic weaknesses
    - Hypothesize improvements
    - Measure whether changes help
    """

    def __init__(self, max_log: int = 2000) -> None:
        self._query_log: List[Dict[str, Any]] = []
        self._max_log = max_log
        self._failure_patterns: Dict[str, int] = defaultdict(int)
        self._success_patterns: Dict[str, int] = defaultdict(int)
        self._hypotheses: List[Dict[str, Any]] = []
        self._domain_stats: Dict[str, _DomainAccumulator] = defaultdict(_DomainAccumulator)
        self._mode_stats: Dict[str, _DomainAccumulator] = defaultdict(_DomainAccumulator)
        self._latency_buckets: Dict[str, List[float]] = defaultdict(list)
        self._confidence_thresholds = {"low": 0.3, "mid": 0.6, "high": 0.85}

    def log_interaction(
        self,
        query: str,
        response: str,
        confidence: float,
        domain: str,
        mode: str,
        had_facts: bool,
        latency_ms: float,
    ) -> None:
        """Log an interaction for self-monitoring."""
        entry: Dict[str, Any] = {
            "timestamp": _now(),
            "query_length": len(query),
            "response_length": len(response),
            "confidence": confidence,
            "domain": domain,
            "mode": mode,
            "had_facts": had_facts,
            "latency_ms": latency_ms,
            "quality_bucket": self._bucket_confidence(confidence),
        }
        self._query_log.append(entry)
        if len(self._query_log) > self._max_log:
            self._query_log = self._query_log[-self._max_log:]

        key = f"{domain}:{mode}"
        if confidence < self._confidence_thresholds["low"]:
            self._failure_patterns[key] += 1
        elif confidence >= self._confidence_thresholds["high"]:
            self._success_patterns[key] += 1

        self._domain_stats[domain].record(confidence, latency_ms, had_facts)
        self._mode_stats[mode].record(confidence, latency_ms, had_facts)

        bucket = "fast" if latency_ms < 200 else ("normal" if latency_ms < 1000 else "slow")
        self._latency_buckets[bucket].append(latency_ms)

    def identify_weaknesses(self) -> List[Dict[str, Any]]:
        """Analyze logs to find systematic failure patterns."""
        weaknesses: List[Dict[str, Any]] = []

        for key, count in sorted(self._failure_patterns.items(), key=lambda t: t[1], reverse=True):
            success = self._success_patterns.get(key, 0)
            total = count + success
            if total < 3:
                continue
            fail_rate = count / total
            if fail_rate > 0.3:
                domain, mode = key.split(":", 1) if ":" in key else (key, "unknown")
                weaknesses.append({
                    "domain": domain,
                    "mode": mode,
                    "failure_rate": round(fail_rate, 3),
                    "total_interactions": total,
                    "failures": count,
                    "severity": "high" if fail_rate > 0.6 else "medium",
                })

        for domain, acc in self._domain_stats.items():
            if acc.count < 5:
                continue
            no_fact_rate = acc.no_fact_count / acc.count
            if no_fact_rate > 0.5:
                weaknesses.append({
                    "domain": domain,
                    "mode": "any",
                    "issue": "knowledge_gap",
                    "no_fact_rate": round(no_fact_rate, 3),
                    "mean_confidence": round(acc.mean_confidence, 3),
                    "severity": "high" if no_fact_rate > 0.7 else "medium",
                })

        slow = self._latency_buckets.get("slow", [])
        if len(slow) > 5:
            weaknesses.append({
                "domain": "system",
                "issue": "latency",
                "slow_count": len(slow),
                "mean_slow_ms": round(sum(slow) / len(slow), 1),
                "p95_ms": round(sorted(slow)[int(len(slow) * 0.95)], 1),
                "severity": "medium",
            })

        return weaknesses

    def hypothesize_improvement(self, weakness: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Generate a hypothesis about how to fix a weakness."""
        issue = weakness.get("issue", "failure_rate")
        domain = weakness.get("domain", "unknown")
        severity = weakness.get("severity", "medium")

        hypothesis: Optional[Dict[str, Any]] = None

        if issue == "knowledge_gap":
            hypothesis = {
                "id": _uid("hyp-"),
                "weakness": weakness,
                "hypothesis": f"Add curated knowledge sources for domain '{domain}'",
                "action": "expand_knowledge",
                "expected_improvement": "no_fact_rate decreases by >20%",
                "metric": "no_fact_rate",
                "baseline": weakness.get("no_fact_rate", 0),
                "target": max(weakness.get("no_fact_rate", 0.5) - 0.2, 0.1),
                "created_at": _now(),
                "status": "proposed",
            }
        elif issue == "latency":
            hypothesis = {
                "id": _uid("hyp-"),
                "weakness": weakness,
                "hypothesis": "Enable caching for frequent query patterns",
                "action": "add_caching",
                "expected_improvement": "p95 latency drops by >30%",
                "metric": "p95_ms",
                "baseline": weakness.get("p95_ms", 0),
                "target": weakness.get("p95_ms", 1000) * 0.7,
                "created_at": _now(),
                "status": "proposed",
            }
        elif weakness.get("failure_rate", 0) > 0.3:
            hypothesis = {
                "id": _uid("hyp-"),
                "weakness": weakness,
                "hypothesis": (
                    f"Switch to {_alternative_mode(weakness.get('mode', ''))} mode "
                    f"for domain '{domain}' to reduce failure rate"
                ),
                "action": "mode_switch",
                "expected_improvement": "failure_rate decreases by >15%",
                "metric": "failure_rate",
                "baseline": weakness.get("failure_rate", 0),
                "target": max(weakness.get("failure_rate", 0.5) - 0.15, 0.05),
                "created_at": _now(),
                "status": "proposed",
            }

        if hypothesis:
            self._hypotheses.append(hypothesis)

        return hypothesis

    def evaluate_hypothesis(
        self,
        hypothesis: Dict[str, Any],
        recent_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Check if a hypothesized improvement is working."""
        metric = hypothesis.get("metric", "failure_rate")
        baseline = hypothesis.get("baseline", 0)
        target = hypothesis.get("target", 0)

        if not recent_results:
            return {
                "hypothesis_id": hypothesis.get("id", ""),
                "verdict": "insufficient_data",
                "samples": 0,
            }

        if metric == "failure_rate":
            domain = hypothesis.get("weakness", {}).get("domain", "")
            mode = hypothesis.get("weakness", {}).get("mode", "")
            matching = [
                r for r in recent_results
                if r.get("domain") == domain
                and (not mode or mode == "any" or r.get("mode") == mode)
            ]
            if len(matching) < 3:
                return {
                    "hypothesis_id": hypothesis.get("id", ""),
                    "verdict": "insufficient_data",
                    "samples": len(matching),
                }
            low_conf = sum(
                1 for r in matching
                if r.get("confidence", 0) < self._confidence_thresholds["low"]
            )
            current_rate = low_conf / len(matching)
            improved = current_rate < baseline * 0.85

        elif metric == "no_fact_rate":
            domain = hypothesis.get("weakness", {}).get("domain", "")
            matching = [r for r in recent_results if r.get("domain") == domain]
            if len(matching) < 3:
                return {
                    "hypothesis_id": hypothesis.get("id", ""),
                    "verdict": "insufficient_data",
                    "samples": len(matching),
                }
            no_facts = sum(1 for r in matching if not r.get("had_facts", True))
            current_rate = no_facts / len(matching)
            improved = current_rate <= target

        elif metric == "p95_ms":
            latencies = [r.get("latency_ms", 0) for r in recent_results if r.get("latency_ms")]
            if len(latencies) < 5:
                return {
                    "hypothesis_id": hypothesis.get("id", ""),
                    "verdict": "insufficient_data",
                    "samples": len(latencies),
                }
            current_rate = sorted(latencies)[int(len(latencies) * 0.95)]
            improved = current_rate <= target

        else:
            return {
                "hypothesis_id": hypothesis.get("id", ""),
                "verdict": "unknown_metric",
                "metric": metric,
            }

        verdict = "confirmed" if improved else "not_confirmed"
        result = {
            "hypothesis_id": hypothesis.get("id", ""),
            "verdict": verdict,
            "metric": metric,
            "baseline": baseline,
            "target": target,
            "current": round(current_rate, 4),
            "samples": len(recent_results),
            "improved": improved,
        }

        for h in self._hypotheses:
            if h.get("id") == hypothesis.get("id"):
                h["status"] = verdict
                h["evaluation"] = result
                break

        return result

    @property
    def performance_report(self) -> Dict[str, Any]:
        """Overall system performance metrics."""
        if not self._query_log:
            return {
                "total_interactions": 0,
                "status": "no data",
            }

        confs = [e["confidence"] for e in self._query_log]
        latencies = [e["latency_ms"] for e in self._query_log]
        n = len(self._query_log)

        low = sum(1 for c in confs if c < self._confidence_thresholds["low"])
        high = sum(1 for c in confs if c >= self._confidence_thresholds["high"])

        domain_summary: Dict[str, Dict[str, Any]] = {}
        for domain, acc in self._domain_stats.items():
            domain_summary[domain] = {
                "count": acc.count,
                "mean_confidence": round(acc.mean_confidence, 3),
                "mean_latency_ms": round(acc.mean_latency, 1),
                "knowledge_coverage": round(1.0 - acc.no_fact_count / max(acc.count, 1), 3),
            }

        sorted_latencies = sorted(latencies)
        p50 = sorted_latencies[n // 2] if n else 0
        p95 = sorted_latencies[int(n * 0.95)] if n else 0
        p99 = sorted_latencies[int(n * 0.99)] if n else 0

        return {
            "total_interactions": n,
            "mean_confidence": round(sum(confs) / n, 4),
            "median_confidence": round(sorted(confs)[n // 2], 4),
            "low_confidence_rate": round(low / n, 4),
            "high_confidence_rate": round(high / n, 4),
            "latency_p50_ms": round(p50, 1),
            "latency_p95_ms": round(p95, 1),
            "latency_p99_ms": round(p99, 1),
            "domains": domain_summary,
            "active_hypotheses": sum(1 for h in self._hypotheses if h.get("status") == "proposed"),
            "confirmed_hypotheses": sum(1 for h in self._hypotheses if h.get("status") == "confirmed"),
            "weaknesses": len(self.identify_weaknesses()),
        }

    def _bucket_confidence(self, confidence: float) -> str:
        if confidence >= self._confidence_thresholds["high"]:
            return "high"
        if confidence >= self._confidence_thresholds["mid"]:
            return "mid"
        if confidence >= self._confidence_thresholds["low"]:
            return "low"
        return "very_low"


# ── Internal accumulator ─────────────────────────────────────────────────────

class _DomainAccumulator:
    """Running statistics accumulator (Welford's algorithm for variance)."""

    __slots__ = ("count", "_conf_sum", "_conf_sq_sum", "_lat_sum", "_lat_sq_sum", "no_fact_count")

    def __init__(self) -> None:
        self.count = 0
        self._conf_sum = 0.0
        self._conf_sq_sum = 0.0
        self._lat_sum = 0.0
        self._lat_sq_sum = 0.0
        self.no_fact_count = 0

    def record(self, confidence: float, latency_ms: float, had_facts: bool) -> None:
        self.count += 1
        self._conf_sum += confidence
        self._conf_sq_sum += confidence * confidence
        self._lat_sum += latency_ms
        self._lat_sq_sum += latency_ms * latency_ms
        if not had_facts:
            self.no_fact_count += 1

    @property
    def mean_confidence(self) -> float:
        return self._conf_sum / max(self.count, 1)

    @property
    def mean_latency(self) -> float:
        return self._lat_sum / max(self.count, 1)

    @property
    def confidence_stddev(self) -> float:
        if self.count < 2:
            return 0.0
        variance = (self._conf_sq_sum / self.count) - (self.mean_confidence ** 2)
        return math.sqrt(max(variance, 0.0))


# ── Helpers ──────────────────────────────────────────────────────────────────

def _alternative_mode(current: str) -> str:
    alternatives = {
        "deterministic": "probabilistic",
        "probabilistic": "deterministic",
        "hybrid": "deterministic",
    }
    return alternatives.get(current, "hybrid")
