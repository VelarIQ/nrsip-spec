"""NRS Reasoning — Adversarial Self-Testing.

The system challenges its own conclusions before presenting them:
  - Generate counterarguments to its own claims
  - Test logical consistency of reasoning chains
  - Rate answer quality with explicit criteria
  - Steel-man opposing views
  - Identify weakest links in its argument

LLMs cannot do this because they generate text forward-only.
This system has full introspective access to its reasoning structure.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType
from .reasoning_inference import InferenceEngine, InferenceResult


# ── Self-Critique Result ─────────────────────────────────────────────────────

@dataclass
class Counterargument:
    """A challenge to a claim the system is making."""
    target_claim: str
    challenge: str
    challenge_type: str
    strength: float
    evidence: List[str] = field(default_factory=list)


@dataclass
class LogicalConsistencyCheck:
    """Result of checking a reasoning chain for logical validity."""
    chain: List[str]
    is_valid: bool
    issues: List[str] = field(default_factory=list)
    weakest_link: str = ""
    weakest_confidence: float = 0.0


@dataclass
class AnswerQualityRating:
    """Explicit quality rating with criteria."""
    grounding_score: float
    completeness_score: float
    consistency_score: float
    confidence_calibration: float
    overall_score: float
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    improvement_suggestions: List[str] = field(default_factory=list)

    @property
    def grade(self) -> str:
        if self.overall_score >= 0.8:
            return "A"
        if self.overall_score >= 0.6:
            return "B"
        if self.overall_score >= 0.4:
            return "C"
        if self.overall_score >= 0.2:
            return "D"
        return "F"


@dataclass
class SelfTestResult:
    """Full adversarial self-test of an answer."""
    counterarguments: List[Counterargument] = field(default_factory=list)
    consistency_checks: List[LogicalConsistencyCheck] = field(default_factory=list)
    quality_rating: Optional[AnswerQualityRating] = None
    steel_man: str = ""
    should_present: bool = True
    confidence_after_challenge: float = 0.0
    reasoning_trace: List[str] = field(default_factory=list)


# ── Counterargument Generator ────────────────────────────────────────────────

class CounterargumentGenerator:
    """Generate challenges to the system's own claims.

    Strategies:
    1. Find contradicting edges in the graph
    2. Check for alternative explanations
    3. Identify missing evidence
    4. Test edge cases and exceptions
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def challenge(self, subject: str, relation: str,
                  obj: str) -> List[Counterargument]:
        subject = subject.lower().strip()
        obj = obj.lower().strip()
        counters: List[Counterargument] = []

        try:
            rel = RelationType(relation)
        except ValueError:
            return counters

        counters.extend(self._find_contradicting_edges(subject, rel, obj))
        counters.extend(self._find_alternative_explanations(subject, rel, obj))
        counters.extend(self._check_missing_evidence(subject, rel, obj))
        counters.extend(self._find_exceptions(subject, rel, obj))

        counters.sort(key=lambda c: c.strength, reverse=True)
        return counters

    def _find_contradicting_edges(self, subject: str, relation: RelationType,
                                   obj: str) -> List[Counterargument]:
        counters: List[Counterargument] = []

        opposite_map = {
            RelationType.CAUSES: RelationType.PREVENTS,
            RelationType.PREVENTS: RelationType.CAUSES,
            RelationType.ENABLES: RelationType.INHIBITS,
            RelationType.INHIBITS: RelationType.ENABLES,
        }

        opposite = opposite_map.get(relation)
        if opposite:
            edge = self._graph.get_edge(subject, opposite, obj)
            if edge:
                counters.append(Counterargument(
                    target_claim=f"{subject} {relation.value} {obj}",
                    challenge=f"But the graph also shows {subject} {opposite.value} {obj} "
                              f"with confidence {edge.confidence:.2f}",
                    challenge_type="direct_contradiction",
                    strength=edge.confidence,
                    evidence=[edge.edge_id],
                ))

        for e in self._graph.outgoing(subject):
            if e.target == obj and e.relation != relation:
                if (e.relation, relation) in (
                    (RelationType.PREVENTS, RelationType.CAUSES),
                    (RelationType.CAUSES, RelationType.PREVENTS),
                ):
                    counters.append(Counterargument(
                        target_claim=f"{subject} {relation.value} {obj}",
                        challenge=f"Alternative relation: {subject} {e.relation.value} {obj}",
                        challenge_type="alternative_relation",
                        strength=e.confidence * 0.7,
                    ))

        return counters

    def _find_alternative_explanations(self, subject: str,
                                        relation: RelationType,
                                        obj: str) -> List[Counterargument]:
        counters: List[Counterargument] = []

        if relation in (RelationType.CAUSES, RelationType.PRODUCES):
            other_causes = [
                e for e in self._graph.incoming(obj, relation)
                if e.source != subject
            ]
            if other_causes:
                alts = [e.source for e in other_causes[:3]]
                counters.append(Counterargument(
                    target_claim=f"{subject} {relation.value} {obj}",
                    challenge=f"Alternative causes of {obj}: {', '.join(alts)}. "
                              f"The claim may overstate {subject}'s role.",
                    challenge_type="alternative_explanation",
                    strength=max(e.confidence for e in other_causes) * 0.6,
                    evidence=[e.edge_id for e in other_causes[:3]],
                ))

        return counters

    def _check_missing_evidence(self, subject: str, relation: RelationType,
                                 obj: str) -> List[Counterargument]:
        counters: List[Counterargument] = []
        edge = self._graph.get_edge(subject, relation, obj)

        if edge:
            if edge.confidence < 0.5:
                counters.append(Counterargument(
                    target_claim=f"{subject} {relation.value} {obj}",
                    challenge=f"Confidence is only {edge.confidence:.2f}. "
                              f"This claim needs stronger evidence.",
                    challenge_type="weak_evidence",
                    strength=1.0 - edge.confidence,
                ))

            if not edge.evidence or edge.evidence == "":
                counters.append(Counterargument(
                    target_claim=f"{subject} {relation.value} {obj}",
                    challenge="No supporting evidence is recorded for this claim.",
                    challenge_type="no_evidence",
                    strength=0.5,
                ))

        return counters

    def _find_exceptions(self, subject: str, relation: RelationType,
                          obj: str) -> List[Counterargument]:
        counters: List[Counterargument] = []

        inhibitors = self._graph.incoming(obj, RelationType.PREVENTS)
        for e in inhibitors:
            if e.source != subject:
                counters.append(Counterargument(
                    target_claim=f"{subject} {relation.value} {obj}",
                    challenge=f"Note: {e.source} can prevent {obj}, "
                              f"which may limit this effect.",
                    challenge_type="exception",
                    strength=e.confidence * 0.4,
                ))

        return counters


# ── Logical Consistency Checker ──────────────────────────────────────────────

class LogicalConsistencyChecker:
    """Verify that reasoning chains are logically sound."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def check_chain(self, chain: List[str]) -> LogicalConsistencyCheck:
        if len(chain) < 2:
            return LogicalConsistencyCheck(chain=chain, is_valid=True)

        issues: List[str] = []
        weakest_conf = 1.0
        weakest_link = ""

        for i in range(len(chain) - 1):
            src, tgt = chain[i].lower().strip(), chain[i + 1].lower().strip()

            edges = [e for e in self._graph.outgoing(src) if e.target == tgt]
            if not edges:
                issues.append(f"No direct relation from '{src}' to '{tgt}'")
                continue

            best = max(edges, key=lambda e: e.confidence)
            if best.confidence < weakest_conf:
                weakest_conf = best.confidence
                weakest_link = f"{src} → {tgt} ({best.confidence:.2f})"

            if best.confidence < 0.2:
                issues.append(
                    f"Very weak link: {src} → {tgt} (conf {best.confidence:.2f})")

        for i in range(len(chain)):
            for j in range(i + 1, len(chain)):
                a, b = chain[i].lower().strip(), chain[j].lower().strip()
                contradicting = self._graph.get_edge(a, RelationType.CONTRADICTS, b)
                if contradicting:
                    issues.append(f"Contradiction: '{a}' contradicts '{b}'")

        return LogicalConsistencyCheck(
            chain=chain,
            is_valid=len(issues) == 0,
            issues=issues,
            weakest_link=weakest_link,
            weakest_confidence=weakest_conf,
        )


# ── Answer Quality Rater ─────────────────────────────────────────────────────

class AnswerQualityRater:
    """Rate the quality of an answer before presenting it."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def rate(self, claims: List[Tuple[str, str, str]],
             inferences: Optional[List[InferenceResult]] = None,
             knowledge_gaps: Optional[List[str]] = None) -> AnswerQualityRating:

        grounding = self._rate_grounding(claims)
        completeness = self._rate_completeness(claims, knowledge_gaps or [])
        consistency = self._rate_consistency(claims)
        calibration = self._rate_calibration(claims, inferences or [])

        overall = (grounding * 0.35 + completeness * 0.25 +
                   consistency * 0.25 + calibration * 0.15)

        strengths: List[str] = []
        weaknesses: List[str] = []
        suggestions: List[str] = []

        if grounding >= 0.7:
            strengths.append("Claims are well-grounded in the knowledge graph")
        else:
            weaknesses.append("Some claims lack strong graph support")
            suggestions.append("Seek additional evidence for unsupported claims")

        if completeness >= 0.7:
            strengths.append("Good coverage of the topic")
        else:
            weaknesses.append(f"Knowledge gaps: {', '.join(knowledge_gaps[:3]) if knowledge_gaps else 'unknown'}")
            suggestions.append("Acknowledge areas of incomplete knowledge")

        if consistency >= 0.9:
            strengths.append("Logically consistent")
        elif consistency < 0.5:
            weaknesses.append("Potential logical inconsistencies detected")
            suggestions.append("Review reasoning chain for contradictions")

        if calibration >= 0.6:
            strengths.append("Confidence levels are well-calibrated")
        else:
            weaknesses.append("Confidence may be over/under-stated")

        return AnswerQualityRating(
            grounding_score=grounding,
            completeness_score=completeness,
            consistency_score=consistency,
            confidence_calibration=calibration,
            overall_score=overall,
            strengths=strengths,
            weaknesses=weaknesses,
            improvement_suggestions=suggestions,
        )

    def _rate_grounding(self, claims: List[Tuple[str, str, str]]) -> float:
        if not claims:
            return 0.0
        grounded = 0
        for subj, rel, obj in claims:
            try:
                r = RelationType(rel)
                if self._graph.get_edge(subj, r, obj):
                    grounded += 1
            except ValueError:
                if self._graph.has_edge(subj, obj):
                    grounded += 1
        return grounded / len(claims)

    def _rate_completeness(self, claims: List[Tuple[str, str, str]],
                           gaps: List[str]) -> float:
        if not claims:
            return 0.0
        gap_penalty = len(gaps) * 0.15
        return max(0.0, 1.0 - gap_penalty)

    def _rate_consistency(self, claims: List[Tuple[str, str, str]]) -> float:
        subjects = set()
        for subj, rel, obj in claims:
            subjects.add(subj)
            subjects.add(obj)

        contradictions = 0
        subject_list = list(subjects)
        for i in range(len(subject_list)):
            for j in range(i + 1, len(subject_list)):
                if self._graph.get_edge(subject_list[i], RelationType.CONTRADICTS,
                                         subject_list[j]):
                    contradictions += 1

        if contradictions == 0:
            return 1.0
        return max(0.0, 1.0 - contradictions * 0.3)

    def _rate_calibration(self, claims: List[Tuple[str, str, str]],
                          inferences: List[InferenceResult]) -> float:
        if not inferences:
            return 0.5

        confs = [inf.confidence for inf in inferences]
        avg = sum(confs) / len(confs)
        spread = max(confs) - min(confs) if len(confs) > 1 else 0.0

        if avg > 0.3 and spread < 0.5:
            return 0.8
        if avg > 0.2:
            return 0.6
        return 0.4


# ── Steel-Man Generator ─────────────────────────────────────────────────────

class SteelManGenerator:
    """Generate the strongest version of the opposing view."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def steel_man(self, subject: str, relation: str,
                  obj: str) -> str:
        subject = subject.lower().strip()
        obj = obj.lower().strip()

        try:
            rel = RelationType(relation)
        except ValueError:
            return ""

        opposite_map = {
            RelationType.CAUSES: "does not cause",
            RelationType.PREVENTS: "does not prevent",
            RelationType.ENABLES: "does not enable",
            RelationType.INHIBITS: "does not inhibit",
        }

        neg = opposite_map.get(rel, f"does not {relation}")

        parts = [f"The strongest case that {subject} {neg} {obj}:"]

        alt_causes = [
            e for e in self._graph.incoming(obj)
            if e.source != subject and e.confidence >= 0.5
        ]
        if alt_causes:
            alt_causes.sort(key=lambda e: e.confidence, reverse=True)
            best_alt = alt_causes[0]
            parts.append(
                f"  - {best_alt.source} is a stronger {best_alt.relation.value} "
                f"of {obj} (confidence {best_alt.confidence:.2f})")

        preventers = self._graph.incoming(obj, RelationType.PREVENTS)
        for p in preventers[:2]:
            if p.source != subject:
                parts.append(f"  - {p.source} can prevent {obj}")

        edge = self._graph.get_edge(subject, rel, obj)
        if edge and edge.confidence < 0.7:
            parts.append(
                f"  - The evidence is only {edge.confidence:.0%} confident, "
                f"leaving room for doubt")

        if len(parts) == 1:
            return f"No strong opposing case could be constructed for '{subject} {neg} {obj}'."

        return "\n".join(parts)


# ── Adversarial Self-Tester (Unified) ────────────────────────────────────────

class AdversarialSelfTester:
    """Run the full adversarial battery on an answer before presenting it.

    This is what makes NRS structurally superior: it tries to defeat
    its own answer, and only presents it if it survives.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._counter = CounterargumentGenerator(graph)
        self._consistency = LogicalConsistencyChecker(graph)
        self._rater = AnswerQualityRater(graph)
        self._steel = SteelManGenerator(graph)

    def test(self, claims: List[Tuple[str, str, str]],
             chains: Optional[List[List[str]]] = None,
             inferences: Optional[List[InferenceResult]] = None,
             knowledge_gaps: Optional[List[str]] = None) -> SelfTestResult:

        result = SelfTestResult()

        for subj, rel, obj in claims:
            counters = self._counter.challenge(subj, rel, obj)
            result.counterarguments.extend(counters)

        for chain in (chains or []):
            check = self._consistency.check_chain(chain)
            result.consistency_checks.append(check)

        result.quality_rating = self._rater.rate(claims, inferences, knowledge_gaps)

        if claims:
            subj, rel, obj = claims[0]
            result.steel_man = self._steel.steel_man(subj, rel, obj)

        strong_counters = [c for c in result.counterarguments if c.strength >= 0.6]
        consistency_ok = all(c.is_valid for c in result.consistency_checks)
        quality_ok = result.quality_rating.overall_score >= 0.3

        result.should_present = consistency_ok and quality_ok

        if result.quality_rating:
            base_conf = result.quality_rating.grounding_score
            counter_penalty = sum(c.strength for c in strong_counters) * 0.1
            result.confidence_after_challenge = max(0.0, base_conf - counter_penalty)

        result.reasoning_trace = [
            f"Counterarguments found: {len(result.counterarguments)} "
            f"({len(strong_counters)} strong)",
            f"Consistency checks: {len(result.consistency_checks)} "
            f"({sum(1 for c in result.consistency_checks if c.is_valid)} valid)",
            f"Quality grade: {result.quality_rating.grade}",
            f"Should present: {result.should_present}",
            f"Post-challenge confidence: {result.confidence_after_challenge:.2f}",
        ]

        return result
