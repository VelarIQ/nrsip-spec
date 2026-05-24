"""NRS Reasoning — Theory of Mind & Social Cognition.

Belief-state tracking, perspective-taking, intent inference,
nested mental state reasoning ("Alice thinks Bob knows X"),
and emotional state modeling.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


# ── Mental State Types ───────────────────────────────────────────────────────

class BeliefState(str, Enum):
    BELIEVES_TRUE = "believes_true"
    BELIEVES_FALSE = "believes_false"
    UNCERTAIN = "uncertain"
    UNAWARE = "unaware"


class IntentType(str, Enum):
    INFORM = "inform"
    REQUEST = "request"
    CHALLENGE = "challenge"
    CLARIFY = "clarify"
    EXPLORE = "explore"
    PERSUADE = "persuade"
    CONFIRM = "confirm"
    UNKNOWN = "unknown"


class EmotionalValence(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


@dataclass
class MentalState:
    """A snapshot of an agent's mental state about a proposition."""
    agent: str
    proposition: str
    belief: BeliefState
    confidence: float = 0.5
    source: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentModel:
    """Model of another agent's beliefs, intents, and emotional state."""
    agent_id: str
    beliefs: Dict[str, MentalState] = field(default_factory=dict)
    goals: List[str] = field(default_factory=list)
    emotional_state: EmotionalValence = EmotionalValence.NEUTRAL
    knowledge_level: str = "unknown"
    interaction_count: int = 0
    trust_score: float = 0.5


# ── Belief Tracker ───────────────────────────────────────────────────────────

class BeliefTracker:
    """Track what each agent believes about various propositions.

    Supports nested beliefs: "Alice believes Bob thinks X is true"
    by modeling each agent's beliefs about other agents' beliefs.
    """

    def __init__(self) -> None:
        self._agents: Dict[str, AgentModel] = {}

    def get_or_create_agent(self, agent_id: str) -> AgentModel:
        if agent_id not in self._agents:
            self._agents[agent_id] = AgentModel(agent_id=agent_id)
        return self._agents[agent_id]

    def set_belief(self, agent: str, proposition: str,
                   belief: BeliefState, confidence: float = 0.7,
                   source: str = "") -> None:
        model = self.get_or_create_agent(agent)
        model.beliefs[proposition] = MentalState(
            agent=agent, proposition=proposition,
            belief=belief, confidence=confidence, source=source,
        )

    def get_belief(self, agent: str, proposition: str) -> Optional[MentalState]:
        model = self._agents.get(agent)
        if not model:
            return None
        return model.beliefs.get(proposition)

    def set_nested_belief(self, agent_a: str, agent_b: str,
                          proposition: str, belief: BeliefState,
                          confidence: float = 0.5) -> None:
        nested_prop = f"{agent_b}.believes.{proposition}"
        self.set_belief(agent_a, nested_prop, belief, confidence,
                        source=f"inference about {agent_b}")

    def get_nested_belief(self, agent_a: str, agent_b: str,
                          proposition: str) -> Optional[MentalState]:
        nested_prop = f"{agent_b}.believes.{proposition}"
        return self.get_belief(agent_a, nested_prop)

    def common_ground(self, agent_a: str, agent_b: str) -> List[str]:
        """Propositions both agents believe to be true."""
        model_a = self._agents.get(agent_a)
        model_b = self._agents.get(agent_b)
        if not model_a or not model_b:
            return []

        shared: List[str] = []
        for prop, state_a in model_a.beliefs.items():
            state_b = model_b.beliefs.get(prop)
            if (state_b and state_a.belief == BeliefState.BELIEVES_TRUE
                    and state_b.belief == BeliefState.BELIEVES_TRUE):
                shared.append(prop)
        return shared

    def disagreements(self, agent_a: str, agent_b: str) -> List[Tuple[str, BeliefState, BeliefState]]:
        """Propositions where agents disagree."""
        model_a = self._agents.get(agent_a)
        model_b = self._agents.get(agent_b)
        if not model_a or not model_b:
            return []

        conflicts: List[Tuple[str, BeliefState, BeliefState]] = []
        for prop, state_a in model_a.beliefs.items():
            state_b = model_b.beliefs.get(prop)
            if state_b and state_a.belief != state_b.belief:
                if (state_a.belief in (BeliefState.BELIEVES_TRUE, BeliefState.BELIEVES_FALSE)
                        and state_b.belief in (BeliefState.BELIEVES_TRUE, BeliefState.BELIEVES_FALSE)):
                    conflicts.append((prop, state_a.belief, state_b.belief))
        return conflicts


# ── Intent Inference ─────────────────────────────────────────────────────────

_INTENT_PATTERNS: List[Tuple[str, IntentType]] = [
    (r"^(?:can you|could you|please|would you|I need|I want)\b", IntentType.REQUEST),
    (r"\?$", IntentType.REQUEST),
    (r"^(?:why|how come|but what about)\b", IntentType.CHALLENGE),
    (r"^(?:what do you mean|I don't understand|clarify)\b", IntentType.CLARIFY),
    (r"^(?:what if|suppose|imagine|consider)\b", IntentType.EXPLORE),
    (r"^(?:actually|in fact|did you know|FYI)\b", IntentType.INFORM),
    (r"^(?:don't you think|surely|isn't it true)\b", IntentType.PERSUADE),
    (r"^(?:right|correct|exactly|yes|so basically)\b", IntentType.CONFIRM),
]


class IntentInferrer:
    """Infer the communicative intent behind a user's message."""

    def infer(self, text: str) -> Tuple[IntentType, float]:
        text_stripped = text.strip()
        for pattern, intent in _INTENT_PATTERNS:
            if re.search(pattern, text_stripped, re.IGNORECASE):
                return intent, 0.7

        if "?" in text:
            return IntentType.REQUEST, 0.6

        word_count = len(text.split())
        if word_count > 20:
            return IntentType.INFORM, 0.5
        if word_count < 5:
            return IntentType.CONFIRM, 0.4

        return IntentType.UNKNOWN, 0.3


# ── Emotional State Detector ─────────────────────────────────────────────────

_POSITIVE_SIGNALS = frozenset({
    "thanks", "great", "awesome", "perfect", "excellent", "love",
    "helpful", "amazing", "wonderful", "good", "nice", "cool",
    "fantastic", "brilliant", "yes", "exactly", "right",
})

_NEGATIVE_SIGNALS = frozenset({
    "wrong", "bad", "terrible", "awful", "hate", "stupid",
    "useless", "frustrated", "annoying", "confused", "disappointing",
    "no", "incorrect", "mistake", "fail", "broken",
})

_URGENCY_SIGNALS = frozenset({
    "urgent", "asap", "immediately", "critical", "emergency",
    "hurry", "deadline", "now", "quickly",
})


class EmotionalDetector:
    """Detect emotional valence and urgency from text."""

    def detect(self, text: str) -> Tuple[EmotionalValence, float, bool]:
        tokens = set(text.lower().split())
        pos = len(tokens & _POSITIVE_SIGNALS)
        neg = len(tokens & _NEGATIVE_SIGNALS)
        urgent = bool(tokens & _URGENCY_SIGNALS)

        if pos > neg:
            return EmotionalValence.POSITIVE, min(pos / 3.0, 1.0), urgent
        elif neg > pos:
            return EmotionalValence.NEGATIVE, min(neg / 3.0, 1.0), urgent
        elif pos > 0 and neg > 0:
            return EmotionalValence.MIXED, 0.5, urgent
        return EmotionalValence.NEUTRAL, 0.3, urgent


# ── Perspective-Taking Engine ────────────────────────────────────────────────

class PerspectiveEngine:
    """Reason about situations from different agents' perspectives.

    Given a situation and two agents with different knowledge/beliefs,
    determine what each agent would conclude.
    """

    def __init__(self, tracker: BeliefTracker) -> None:
        self._tracker = tracker

    def what_would_they_think(self, agent: str,
                               proposition: str) -> Dict[str, Any]:
        model = self._tracker._agents.get(agent)
        if not model:
            return {
                "agent": agent,
                "proposition": proposition,
                "assessment": "unknown",
                "reason": "No model for this agent",
            }

        belief = model.beliefs.get(proposition)
        if belief:
            return {
                "agent": agent,
                "proposition": proposition,
                "assessment": belief.belief.value,
                "confidence": belief.confidence,
                "reason": f"Explicit belief recorded (source: {belief.source})",
            }

        related = []
        prop_words = set(proposition.lower().split())
        for p, state in model.beliefs.items():
            p_words = set(p.lower().split())
            if prop_words & p_words:
                related.append((p, state))

        if related:
            return {
                "agent": agent,
                "proposition": proposition,
                "assessment": "inferred_uncertain",
                "confidence": 0.3,
                "reason": f"No direct belief, but related beliefs: "
                          f"{[r[0] for r in related[:3]]}",
                "related_beliefs": [
                    {"prop": p, "belief": s.belief.value}
                    for p, s in related[:3]
                ],
            }

        return {
            "agent": agent,
            "proposition": proposition,
            "assessment": "unaware",
            "reason": f"{agent} has no knowledge related to this proposition",
        }

    def false_belief_check(self, agent: str, proposition: str,
                            ground_truth: BeliefState) -> Dict[str, Any]:
        """Check if an agent has a false belief (believes something
        that contradicts ground truth)."""
        belief = self._tracker.get_belief(agent, proposition)
        if not belief:
            return {"has_false_belief": False, "reason": "No belief recorded"}

        if belief.belief != ground_truth:
            return {
                "has_false_belief": True,
                "agent": agent,
                "proposition": proposition,
                "agent_believes": belief.belief.value,
                "ground_truth": ground_truth.value,
                "reason": f"{agent} believes {proposition} is "
                          f"{belief.belief.value} but it is actually "
                          f"{ground_truth.value}",
            }
        return {"has_false_belief": False, "reason": "Belief matches ground truth"}


# ── Unified Social Cognition ─────────────────────────────────────────────────

class SocialCognition:
    """Unified facade for all social reasoning capabilities."""

    def __init__(self) -> None:
        self.beliefs = BeliefTracker()
        self.intents = IntentInferrer()
        self.emotions = EmotionalDetector()
        self.perspectives = PerspectiveEngine(self.beliefs)

    def process_utterance(self, agent: str, text: str) -> Dict[str, Any]:
        intent, intent_conf = self.intents.infer(text)
        emotion, emotion_strength, urgent = self.emotions.detect(text)

        model = self.beliefs.get_or_create_agent(agent)
        model.interaction_count += 1
        model.emotional_state = emotion

        return {
            "agent": agent,
            "intent": intent.value,
            "intent_confidence": intent_conf,
            "emotion": emotion.value,
            "emotion_strength": emotion_strength,
            "urgent": urgent,
            "interaction_count": model.interaction_count,
        }
