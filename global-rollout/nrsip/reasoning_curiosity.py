"""NRS Reasoning — Autonomous Curiosity Loop.

The system identifies its own knowledge gaps and generates learning goals,
then actively seeks to fill them via web retrieval and fact extraction.

Integrates with:
- CausalGraph for gap analysis (isolated nodes, weak edges, sparse domains)
- DeepSelfModel for domain weakness data
- WebRetrievalEngine for self-directed fact acquisition
- FactExtractor to parse retrieved text into graph triples

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, FactExtractor, GraphNode, RelationType

logger = logging.getLogger("nrs.reasoning-curiosity")


# ── Data types ───────────────────────────────────────────────────────────────

class GapType(str, Enum):
    ISOLATED_NODE = "isolated_node"
    WEAK_EDGE = "weak_edge"
    SPARSE_DOMAIN = "sparse_domain"
    MISSING_RELATION = "missing_relation"
    LOW_CONFIDENCE_CHAIN = "low_confidence_chain"
    SELF_MODEL_WEAKNESS = "self_model_weakness"


class GoalPriority(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class KnowledgeGap:
    gap_type: GapType
    description: str
    domain: str = ""
    concepts: List[str] = field(default_factory=list)
    severity: float = 0.5
    created_at: float = field(default_factory=time.time)

    @property
    def gap_id(self) -> str:
        return f"{self.gap_type.value}:{':'.join(sorted(self.concepts[:3]))}"


@dataclass
class LearningGoal:
    question: str
    target_concepts: List[str]
    domain: str
    priority: GoalPriority
    source_gap: KnowledgeGap
    confidence_target: float = 0.7
    attempts: int = 0
    resolved: bool = False
    created_at: float = field(default_factory=time.time)

    @property
    def goal_id(self) -> str:
        return f"goal:{self.domain}:{self.question[:40]}"


@dataclass
class CuriosityReport:
    gaps_found: int
    goals_generated: int
    goals_resolved: int
    facts_acquired: int
    triples_added: int
    domains_scanned: List[str]
    top_gaps: List[KnowledgeGap]
    top_goals: List[LearningGoal]
    duration_ms: int = 0


# ── Gap Analyzer ─────────────────────────────────────────────────────────────

class GapAnalyzer:
    """Scan the knowledge graph for structural weaknesses.

    Detects:
    1. Isolated nodes (concepts with no relations)
    2. Weak edges (low-confidence connections)
    3. Sparse domains (domains with few edges per node)
    4. Missing expected relations (A causes B, B causes C, but no A->C path)
    5. Low-confidence chains (multi-hop paths with degraded confidence)
    """

    def __init__(self, graph: CausalGraph,
                 weak_edge_threshold: float = 0.3,
                 sparse_ratio_threshold: float = 0.5) -> None:
        self._graph = graph
        self._weak_threshold = weak_edge_threshold
        self._sparse_ratio = sparse_ratio_threshold

    def analyze(self, domain_filter: Optional[str] = None) -> List[KnowledgeGap]:
        gaps: List[KnowledgeGap] = []
        gaps.extend(self._find_isolated_nodes(domain_filter))
        gaps.extend(self._find_weak_edges(domain_filter))
        gaps.extend(self._find_sparse_domains(domain_filter))
        gaps.extend(self._find_missing_relations(domain_filter))
        gaps.sort(key=lambda g: g.severity, reverse=True)
        return gaps

    def _find_isolated_nodes(self, domain: Optional[str]) -> List[KnowledgeGap]:
        gaps: List[KnowledgeGap] = []
        for node in self._graph.isolated_nodes():
            if domain and node.domain != domain:
                continue
            gaps.append(KnowledgeGap(
                gap_type=GapType.ISOLATED_NODE,
                description=(
                    f"'{node.concept}' has no relations to other concepts. "
                    f"What causes it? What does it affect?"
                ),
                domain=node.domain,
                concepts=[node.concept],
                severity=0.7,
            ))
        return gaps

    def _find_weak_edges(self, domain: Optional[str]) -> List[KnowledgeGap]:
        gaps: List[KnowledgeGap] = []
        for edge in self._graph.all_edges():
            if domain and edge.domain != domain:
                continue
            if edge.confidence < self._weak_threshold:
                gaps.append(KnowledgeGap(
                    gap_type=GapType.WEAK_EDGE,
                    description=(
                        f"Low-confidence link: '{edge.source}' "
                        f"{edge.relation.value} '{edge.target}' "
                        f"(confidence={edge.confidence:.2f}). "
                        f"Needs stronger evidence."
                    ),
                    domain=edge.domain,
                    concepts=[edge.source, edge.target],
                    severity=0.5 + (self._weak_threshold - edge.confidence),
                ))
        return gaps

    def _find_sparse_domains(self, domain: Optional[str]) -> List[KnowledgeGap]:
        domain_stats: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"nodes": 0, "edges": 0}
        )
        for node in self._graph.all_nodes():
            if node.domain:
                domain_stats[node.domain]["nodes"] += 1
        for edge in self._graph.all_edges():
            if edge.domain:
                domain_stats[edge.domain]["edges"] += 1

        gaps: List[KnowledgeGap] = []
        for d, stats in domain_stats.items():
            if domain and d != domain:
                continue
            if stats["nodes"] == 0:
                continue
            ratio = stats["edges"] / stats["nodes"]
            if ratio < self._sparse_ratio:
                gaps.append(KnowledgeGap(
                    gap_type=GapType.SPARSE_DOMAIN,
                    description=(
                        f"Domain '{d}' has {stats['nodes']} concepts "
                        f"but only {stats['edges']} relations "
                        f"(ratio={ratio:.1f}). "
                        f"Needs more causal connections."
                    ),
                    domain=d,
                    concepts=[],
                    severity=0.6 + max(0.0, self._sparse_ratio - ratio) * 0.5,
                ))
        return gaps

    def _find_missing_relations(self, domain: Optional[str]) -> List[KnowledgeGap]:
        """Find A→B, B→C chains where a direct A→C edge could be derived but
        has no evidence yet (and hasn't been derived)."""
        gaps: List[KnowledgeGap] = []
        checked: Set[str] = set()

        for edge_ab in self._graph.all_edges():
            if domain and edge_ab.domain != domain:
                continue
            if edge_ab.relation not in (RelationType.CAUSES, RelationType.ENABLES):
                continue

            for edge_bc in self._graph.outgoing(edge_ab.target, edge_ab.relation):
                key = f"{edge_ab.source}→{edge_bc.target}"
                if key in checked:
                    continue
                checked.add(key)

                direct = self._graph.get_edge(
                    edge_ab.source, edge_ab.relation, edge_bc.target,
                )
                if direct is None:
                    gaps.append(KnowledgeGap(
                        gap_type=GapType.MISSING_RELATION,
                        description=(
                            f"'{edge_ab.source}' {edge_ab.relation.value} "
                            f"'{edge_ab.target}', and '{edge_ab.target}' "
                            f"{edge_bc.relation.value} '{edge_bc.target}'. "
                            f"Does '{edge_ab.source}' directly "
                            f"{edge_ab.relation.value} '{edge_bc.target}'?"
                        ),
                        domain=edge_ab.domain,
                        concepts=[edge_ab.source, edge_ab.target, edge_bc.target],
                        severity=0.4,
                    ))

        return gaps


# ── Learning Goal Generator ──────────────────────────────────────────────────

class LearningGoalGenerator:
    """Convert knowledge gaps into prioritized questions the system should
    be able to answer but currently cannot."""

    _QUESTION_TEMPLATES: Dict[GapType, List[str]] = {
        GapType.ISOLATED_NODE: [
            "What causes {concept}?",
            "What does {concept} lead to?",
            "What are the effects of {concept}?",
        ],
        GapType.WEAK_EDGE: [
            "Is it true that {concept_a} {relation} {concept_b}?",
            "What evidence supports that {concept_a} {relation} {concept_b}?",
        ],
        GapType.SPARSE_DOMAIN: [
            "What are the key causal relationships in {domain}?",
            "What causes what in {domain}?",
        ],
        GapType.MISSING_RELATION: [
            "Does {concept_a} directly {relation} {concept_c}?",
            "What is the relationship between {concept_a} and {concept_c}?",
        ],
        GapType.SELF_MODEL_WEAKNESS: [
            "What are the fundamental principles of {domain}?",
            "What are common misconceptions about {domain}?",
        ],
    }

    def generate(self, gaps: List[KnowledgeGap],
                 max_goals: int = 20) -> List[LearningGoal]:
        goals: List[LearningGoal] = []
        seen_questions: Set[str] = set()

        for gap in gaps:
            templates = self._QUESTION_TEMPLATES.get(gap.gap_type, [])
            if not templates:
                continue

            template = templates[0]
            question = self._fill_template(template, gap)
            if question in seen_questions:
                continue
            seen_questions.add(question)

            priority = self._severity_to_priority(gap.severity)
            goals.append(LearningGoal(
                question=question,
                target_concepts=gap.concepts,
                domain=gap.domain,
                priority=priority,
                source_gap=gap,
            ))

            if len(goals) >= max_goals:
                break

        goals.sort(key=lambda g: (
            {"critical": 0, "high": 1, "medium": 2, "low": 3}[g.priority.value],
            -g.source_gap.severity,
        ))
        return goals

    def _fill_template(self, template: str, gap: KnowledgeGap) -> str:
        concepts = gap.concepts or ["unknown"]
        return template.format(
            concept=concepts[0] if concepts else "?",
            concept_a=concepts[0] if len(concepts) > 0 else "?",
            concept_b=concepts[1] if len(concepts) > 1 else "?",
            concept_c=concepts[2] if len(concepts) > 2 else "?",
            domain=gap.domain or "this area",
            relation="relates to",
        )

    def _severity_to_priority(self, severity: float) -> GoalPriority:
        if severity >= 0.8:
            return GoalPriority.CRITICAL
        elif severity >= 0.6:
            return GoalPriority.HIGH
        elif severity >= 0.4:
            return GoalPriority.MEDIUM
        return GoalPriority.LOW


# ── Curiosity Scheduler ─────────────────────────────────────────────────────

RetrievalFn = Callable[[str], List[Dict[str, Any]]]


class CuriosityScheduler:
    """Periodically runs gap analysis, generates learning goals, and
    optionally uses web retrieval to fill knowledge gaps.

    The retrieval_fn callback should accept a search query string and return
    a list of dicts with at minimum {"text": str, "confidence": float}.
    """

    def __init__(self, graph: CausalGraph,
                 retrieval_fn: Optional[RetrievalFn] = None,
                 max_goals_per_cycle: int = 10,
                 max_attempts_per_goal: int = 3) -> None:
        self._graph = graph
        self._retrieval_fn = retrieval_fn
        self._max_goals = max_goals_per_cycle
        self._max_attempts = max_attempts_per_goal
        self._analyzer = GapAnalyzer(graph)
        self._generator = LearningGoalGenerator()
        self._extractor = FactExtractor()
        self._goal_queue: List[LearningGoal] = []
        self._resolved_goals: List[LearningGoal] = []
        self._cycle_count = 0

    @property
    def pending_goals(self) -> List[LearningGoal]:
        return [g for g in self._goal_queue if not g.resolved]

    @property
    def resolved_count(self) -> int:
        return len(self._resolved_goals)

    def run_cycle(self, domain_filter: Optional[str] = None,
                  deep_self_model_weaknesses: Optional[List[Dict[str, Any]]] = None,
                  ) -> CuriosityReport:
        start = time.time()
        self._cycle_count += 1

        gaps = self._analyzer.analyze(domain_filter)

        if deep_self_model_weaknesses:
            for w in deep_self_model_weaknesses:
                gaps.append(KnowledgeGap(
                    gap_type=GapType.SELF_MODEL_WEAKNESS,
                    description=w.get("description", "Weak domain"),
                    domain=w.get("domain", ""),
                    concepts=w.get("concepts", []),
                    severity=w.get("severity", 0.6),
                ))

        goals = self._generator.generate(gaps, self._max_goals)

        existing_ids = {g.goal_id for g in self._goal_queue}
        for goal in goals:
            if goal.goal_id not in existing_ids:
                self._goal_queue.append(goal)
                existing_ids.add(goal.goal_id)

        facts_acquired = 0
        triples_added = 0

        if self._retrieval_fn:
            for goal in self.pending_goals[:self._max_goals]:
                if goal.attempts >= self._max_attempts:
                    continue
                goal.attempts += 1

                try:
                    results = self._retrieval_fn(goal.question)
                except Exception as exc:
                    logger.warning("Retrieval failed for %s: %s", goal.question, exc)
                    continue

                for result in results:
                    text = result.get("text", "")
                    conf = result.get("confidence", 0.5)
                    if not text:
                        continue
                    facts_acquired += 1

                    triples = self._extractor.extract_from_text(
                        text, conf, fact_id=f"curiosity-{self._cycle_count}",
                        domain=goal.domain,
                    )
                    for t in triples:
                        self._graph.add_edge(
                            source=t.subject, target=t.obj,
                            relation=t.relation, confidence=t.confidence,
                            domain=t.domain, evidence=t.evidence,
                            fact_id=t.fact_id,
                        )
                        triples_added += 1

                if triples_added > 0:
                    goal.resolved = True
                    self._resolved_goals.append(goal)

        duration_ms = int((time.time() - start) * 1000)
        domains = list({g.domain for g in gaps if g.domain})

        return CuriosityReport(
            gaps_found=len(gaps),
            goals_generated=len(goals),
            goals_resolved=sum(1 for g in goals if g.resolved),
            facts_acquired=facts_acquired,
            triples_added=triples_added,
            domains_scanned=domains,
            top_gaps=gaps[:5],
            top_goals=goals[:5],
            duration_ms=duration_ms,
        )

    def get_top_questions(self, n: int = 5) -> List[str]:
        return [g.question for g in self.pending_goals[:n]]
