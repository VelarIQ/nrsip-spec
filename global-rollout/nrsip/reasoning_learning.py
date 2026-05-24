"""NRS Reasoning — Real-Time Conversational Learning.

Extract knowledge from dialogue turns, gate it through the ingestion
pipeline, update the graph in-place, and track what was learned per
session.  The system gets smarter as you talk to it.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType
from .reasoning_governance import KnowledgeIngestionGate, GateDecision, GateVerdict
from .reasoning_nlp import EnhancedFactExtractor, ExtractedTriple


# ── Session Knowledge Tracker ────────────────────────────────────────────────

@dataclass
class LearnedFact:
    source_text: str
    subject: str
    relation: RelationType
    obj: str
    confidence: float
    turn_number: int
    accepted: bool
    rejection_reason: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class SessionKnowledge:
    """Everything the system has learned from one conversation session."""
    session_id: str
    facts_learned: List[LearnedFact] = field(default_factory=list)
    facts_rejected: List[LearnedFact] = field(default_factory=list)
    corrections_applied: List[Dict[str, Any]] = field(default_factory=list)
    topics_discussed: Set[str] = field(default_factory=set)
    turn_count: int = 0

    @property
    def learn_rate(self) -> float:
        total = len(self.facts_learned) + len(self.facts_rejected)
        if total == 0:
            return 0.0
        return len(self.facts_learned) / total

    def summary(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turns": self.turn_count,
            "facts_learned": len(self.facts_learned),
            "facts_rejected": len(self.facts_rejected),
            "learn_rate": f"{self.learn_rate:.0%}",
            "topics": list(self.topics_discussed)[:10],
        }


# ── Dialogue Knowledge Extractor ─────────────────────────────────────────────

_ASSERTION_PATTERNS = [
    re.compile(r"^(?:actually|in fact|FYI|did you know|it turns out)\b", re.I),
    re.compile(r"\b(?:because|since|due to|as a result)\b", re.I),
    re.compile(r"\b(?:is|are|was|were|has been|have been)\s+(?:a|an|the)?\s*\w+", re.I),
]

_CORRECTION_PATTERNS = [
    re.compile(r"^(?:no|wrong|incorrect|that'?s not|actually)\b", re.I),
    re.compile(r"\b(?:should be|is actually|is really|instead of)\b", re.I),
]

_QUESTION_PATTERNS = [
    re.compile(r"\?$"),
    re.compile(r"^(?:what|who|where|when|why|how|is|are|can|do|does)\b", re.I),
]


def _is_assertion(text: str) -> bool:
    if any(p.search(text) for p in _QUESTION_PATTERNS):
        return False
    return any(p.search(text) for p in _ASSERTION_PATTERNS)


def _is_correction(text: str) -> bool:
    return any(p.search(text) for p in _CORRECTION_PATTERNS)


class DialogueKnowledgeExtractor:
    """Extract factual knowledge from conversational turns.

    Distinguishes between questions (no knowledge), assertions
    (potential new knowledge), and corrections (update existing).
    """

    def __init__(self) -> None:
        self._nlp = EnhancedFactExtractor()

    def extract_from_turn(self, text: str, speaker: str = "user",
                          turn_number: int = 0) -> List[ExtractedTriple]:
        if any(p.search(text) for p in _QUESTION_PATTERNS) and not _is_assertion(text):
            return []

        confidence = 0.5
        if speaker == "system":
            confidence = 0.7
        if _is_assertion(text):
            confidence = 0.6

        triples = self._nlp.extract_from_text(
            text, confidence=confidence,
            fact_id=f"conv-{turn_number}-{hashlib.sha256(text.encode()).hexdigest()[:8]}",
            domain="conversation",
        )

        return triples

    def detect_correction(self, text: str) -> Optional[Dict[str, str]]:
        if not _is_correction(text):
            return None

        m = re.search(
            r"(?:should be|is actually|is really)\s+(.+?)(?:\.|,|$)", text, re.I
        )
        correction_value = m.group(1).strip() if m else None

        m2 = re.search(
            r"(?:no|wrong|incorrect),?\s+(.+?)(?:should|is actually)", text, re.I
        )
        target = m2.group(1).strip() if m2 else None

        if correction_value or target:
            return {
                "target": target or "",
                "correction": correction_value or "",
                "original_text": text,
            }
        return None


# ── Conversational Learner ───────────────────────────────────────────────────

class ConversationalLearner:
    """Real-time learning from conversation.

    Each turn is:
    1. Parsed for factual content
    2. Checked for corrections to existing knowledge
    3. Run through the ingestion gate
    4. Added to the graph if accepted
    5. Tracked in session knowledge
    """

    def __init__(self, graph: CausalGraph,
                 gate: Optional[KnowledgeIngestionGate] = None) -> None:
        self._graph = graph
        self._gate = gate or KnowledgeIngestionGate(graph)
        self._extractor = DialogueKnowledgeExtractor()
        self._sessions: Dict[str, SessionKnowledge] = {}
        self._current_session: Optional[str] = None

    def start_session(self, session_id: str) -> SessionKnowledge:
        sk = SessionKnowledge(session_id=session_id)
        self._sessions[session_id] = sk
        self._current_session = session_id
        return sk

    def get_session(self, session_id: Optional[str] = None) -> Optional[SessionKnowledge]:
        sid = session_id or self._current_session
        return self._sessions.get(sid) if sid else None

    def process_turn(self, text: str, speaker: str = "user",
                     session_id: Optional[str] = None) -> Dict[str, Any]:
        sid = session_id or self._current_session
        if not sid:
            sid = f"auto-{int(time.time())}"
            self.start_session(sid)

        session = self._sessions[sid]
        session.turn_count += 1
        turn_num = session.turn_count

        result: Dict[str, Any] = {
            "turn": turn_num,
            "speaker": speaker,
            "learned": [],
            "rejected": [],
            "corrections": [],
            "topics": [],
        }

        correction = self._extractor.detect_correction(text)
        if correction:
            self._apply_correction(correction, session)
            result["corrections"].append(correction)

        triples = self._extractor.extract_from_turn(text, speaker, turn_num)

        for triple in triples:
            session.topics_discussed.add(triple.subject)
            session.topics_discussed.add(triple.obj)
            result["topics"].extend([triple.subject, triple.obj])

            decision = self._gate.evaluate(
                source=triple.subject,
                target=triple.obj,
                relation=triple.relation,
                confidence=triple.confidence,
                source_type="conversation",
                domain="conversation",
                evidence=text[:200],
            )

            is_accepted = decision.verdict == GateVerdict.ACCEPT

            learned_fact = LearnedFact(
                source_text=text[:200],
                subject=triple.subject,
                relation=triple.relation,
                obj=triple.obj,
                confidence=triple.confidence,
                turn_number=turn_num,
                accepted=is_accepted,
                rejection_reason=decision.details if not is_accepted else "",
            )

            if is_accepted:
                self._graph.add_edge(
                    triple.subject, triple.obj, triple.relation,
                    triple.confidence * 0.8,
                    domain="conversation",
                    evidence=text[:200],
                    fact_id=triple.fact_id,
                )
                session.facts_learned.append(learned_fact)
                result["learned"].append({
                    "subject": triple.subject,
                    "relation": triple.relation.value,
                    "object": triple.obj,
                })
            else:
                session.facts_rejected.append(learned_fact)
                result["rejected"].append({
                    "subject": triple.subject,
                    "reason": decision.reason,
                })

        return result

    def _apply_correction(self, correction: Dict[str, str],
                          session: SessionKnowledge) -> None:
        target = correction.get("target", "").lower().strip()
        if not target:
            return

        for edge in list(self._graph.outgoing(target)):
            old_conf = edge.confidence
            edge.confidence *= 0.5
            session.corrections_applied.append({
                "target": target,
                "edge": edge.edge_id,
                "old_confidence": old_conf,
                "new_confidence": edge.confidence,
                "correction_text": correction.get("correction", ""),
            })

    def session_summary(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        session = self.get_session(session_id)
        if not session:
            return {"error": "No session found"}
        return session.summary()
