"""NRS Reasoning — Advanced Inference.

Abductive reasoning (inference to best explanation), counterfactual
reasoning (what if X didn't exist?), constraint propagation, and
working memory for multi-step deduction chains.

These capabilities move beyond basic forward/backward chaining into
the kind of reasoning that requires holding multiple hypotheses
simultaneously and evaluating them against evidence.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, GraphNode, RelationType
from .reasoning_inference import (
    InferenceEngine, InferenceResult, BackwardChainer, ForwardChainer,
)

logger = logging.getLogger("nrs.reasoning-advanced")


# ── Working Memory ───────────────────────────────────────────────────────────

@dataclass
class WorkingMemoryItem:
    """A proposition held in working memory during multi-step reasoning."""
    proposition: str
    confidence: float
    source: str
    step: int
    depends_on: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class WorkingMemory:
    """Finite-capacity working memory for tracking active propositions
    during a reasoning chain.

    Models the cognitive constraint that humans can hold ~7±2 items
    in working memory.  When capacity is exceeded, the lowest-confidence
    items are evicted.
    """

    def __init__(self, capacity: int = 9) -> None:
        self._items: Dict[str, WorkingMemoryItem] = {}
        self._capacity = capacity
        self._step = 0

    @property
    def size(self) -> int:
        return len(self._items)

    @property
    def current_step(self) -> int:
        return self._step

    def push(self, proposition: str, confidence: float,
             source: str = "", depends_on: Optional[List[str]] = None) -> None:
        self._step += 1
        item = WorkingMemoryItem(
            proposition=proposition, confidence=confidence,
            source=source, step=self._step,
            depends_on=depends_on or [],
        )
        self._items[proposition] = item

        if len(self._items) > self._capacity:
            worst_key = min(self._items, key=lambda k: self._items[k].confidence)
            del self._items[worst_key]

    def contains(self, proposition: str) -> bool:
        return proposition in self._items

    def get(self, proposition: str) -> Optional[WorkingMemoryItem]:
        return self._items.get(proposition)

    def all_items(self) -> List[WorkingMemoryItem]:
        return sorted(self._items.values(), key=lambda i: i.step)

    def highest_confidence(self) -> Optional[WorkingMemoryItem]:
        if not self._items:
            return None
        return max(self._items.values(), key=lambda i: i.confidence)

    def clear(self) -> None:
        self._items.clear()
        self._step = 0

    def dump(self) -> List[Dict[str, Any]]:
        return [
            {"proposition": i.proposition, "confidence": i.confidence,
             "source": i.source, "step": i.step, "depends_on": i.depends_on}
            for i in self.all_items()
        ]


# ── Abductive Reasoning ─────────────────────────────────────────────────────

@dataclass
class Hypothesis:
    """A candidate explanation for an observed effect."""
    explanation: str
    confidence: float
    evidence_for: List[str] = field(default_factory=list)
    evidence_against: List[str] = field(default_factory=list)
    explanatory_depth: int = 0
    path: List[str] = field(default_factory=list)
    competing_hypotheses: int = 0

    @property
    def net_evidence(self) -> float:
        return len(self.evidence_for) / max(len(self.evidence_for) + len(self.evidence_against), 1)


class AbductiveReasoner:
    """Inference to the best explanation.

    Given an observed effect, generate competing hypotheses about what
    caused it, rank them by explanatory power, and select the best
    explanation.

    Scoring:
    - Evidence coverage: how many known effects does this cause also explain?
    - Explanatory depth: how deep is the causal chain?
    - Parsimony: fewer assumptions → higher score
    - Consistency: does this hypothesis contradict any known facts?
    """

    def __init__(self, graph: CausalGraph, max_hypotheses: int = 10,
                 max_depth: int = 4) -> None:
        self._graph = graph
        self._max_hypotheses = max_hypotheses
        self._backward = BackwardChainer(graph, max_depth=max_depth, min_confidence=0.1)
        self._forward = ForwardChainer(graph, max_depth=3, min_confidence=0.1)

    def explain(self, observation: str,
                additional_observations: Optional[List[str]] = None) -> List[Hypothesis]:
        """Generate and rank hypotheses for why `observation` is true."""
        observation = observation.lower().strip()
        observations = {observation}
        if additional_observations:
            observations.update(o.lower().strip() for o in additional_observations)

        candidates = self._backward.chain(observation, self._max_hypotheses * 2)
        if not candidates:
            return []

        hypotheses: List[Hypothesis] = []
        for candidate in candidates:
            h = Hypothesis(
                explanation=candidate.conclusion,
                confidence=candidate.confidence,
                explanatory_depth=candidate.depth,
                path=candidate.path,
            )

            effects = self._forward.chain(candidate.conclusion, 20)
            effect_set = {r.conclusion for r in effects}

            for obs in observations:
                if obs in effect_set or obs == observation:
                    h.evidence_for.append(obs)

            for edge in self._graph.outgoing(candidate.conclusion, RelationType.CONTRADICTS):
                if edge.target in observations:
                    h.evidence_against.append(edge.target)
            for edge in self._graph.outgoing(candidate.conclusion, RelationType.PREVENTS):
                if edge.target in observations:
                    h.evidence_against.append(edge.target)

            hypotheses.append(h)

        for h in hypotheses:
            h.competing_hypotheses = len(hypotheses) - 1

        hypotheses.sort(key=lambda h: self._score(h), reverse=True)
        return hypotheses[:self._max_hypotheses]

    def _score(self, h: Hypothesis) -> float:
        coverage = h.net_evidence
        depth_bonus = min(h.explanatory_depth / 4.0, 1.0)
        parsimony = 1.0 / (1.0 + len(h.path))
        confidence = h.confidence

        return (coverage * 0.35 + depth_bonus * 0.25
                + parsimony * 0.15 + confidence * 0.25)

    def best_explanation(self, observation: str,
                         additional_observations: Optional[List[str]] = None) -> Optional[Hypothesis]:
        hypotheses = self.explain(observation, additional_observations)
        return hypotheses[0] if hypotheses else None


# ── Counterfactual Reasoning ─────────────────────────────────────────────────

@dataclass
class CounterfactualResult:
    """What would change if a concept or edge were removed."""
    removed_concept: str
    affected_conclusions: List[str]
    broken_chains: List[List[str]]
    confidence_changes: Dict[str, float]
    cascading_effects: int
    summary: str


class CounterfactualReasoner:
    """Evaluate 'what if X didn't exist?' by temporarily removing a concept
    or edge and measuring the impact on downstream conclusions.

    This tests the structural importance of concepts in the graph.
    A concept whose removal breaks many chains is load-bearing;
    one whose removal changes nothing is peripheral.
    """

    def __init__(self, graph: CausalGraph, max_depth: int = 4) -> None:
        self._graph = graph
        self._max_depth = max_depth

    def remove_concept(self, concept: str) -> CounterfactualResult:
        concept = concept.lower().strip()

        before_conclusions = self._all_reachable_from_roots(exclude={concept})
        all_conclusions = self._all_reachable_from_roots(exclude=set())

        lost = all_conclusions - before_conclusions
        broken_chains = self._find_broken_chains(concept)

        conf_changes: Dict[str, float] = {}
        for conclusion in lost:
            node = self._graph.get_node(conclusion)
            if node:
                conf_changes[conclusion] = -1.0

        summary_parts = [f"Removing '{concept}' would:"]
        if lost:
            summary_parts.append(
                f"  - Eliminate {len(lost)} derived conclusion(s): "
                f"{', '.join(list(lost)[:5])}"
            )
        if broken_chains:
            summary_parts.append(
                f"  - Break {len(broken_chains)} reasoning chain(s)"
            )
        if not lost and not broken_chains:
            summary_parts.append("  - Have minimal impact on the knowledge graph")

        return CounterfactualResult(
            removed_concept=concept,
            affected_conclusions=list(lost),
            broken_chains=broken_chains,
            confidence_changes=conf_changes,
            cascading_effects=len(lost),
            summary="\n".join(summary_parts),
        )

    def what_if_edge_removed(self, source: str, relation: RelationType,
                              target: str) -> CounterfactualResult:
        source = source.lower().strip()
        target = target.lower().strip()

        fwd = ForwardChainer(self._graph, max_depth=self._max_depth, min_confidence=0.05)
        before = {r.conclusion for r in fwd.chain(source, 50)}

        edge = self._graph.get_edge(source, relation, target)
        if not edge:
            return CounterfactualResult(
                removed_concept=f"{source}→{target}",
                affected_conclusions=[], broken_chains=[],
                confidence_changes={}, cascading_effects=0,
                summary=f"Edge '{source} {relation.value} {target}' not found.",
            )

        downstream_of_target = {r.conclusion for r in fwd.chain(target, 50)}
        potentially_lost = downstream_of_target

        alternate_paths: Set[str] = set()
        for other_edge in self._graph.outgoing(source):
            if other_edge.target == target and other_edge.relation == relation:
                continue
            alt_fwd = {r.conclusion for r in fwd.chain(other_edge.target, 30)}
            alternate_paths.update(alt_fwd)

        actually_lost = potentially_lost - alternate_paths

        return CounterfactualResult(
            removed_concept=f"{source} {relation.value} {target}",
            affected_conclusions=list(actually_lost),
            broken_chains=[],
            confidence_changes={c: -1.0 for c in actually_lost},
            cascading_effects=len(actually_lost),
            summary=(
                f"Removing '{source} {relation.value} {target}' would "
                f"affect {len(actually_lost)} downstream conclusion(s). "
                f"{len(potentially_lost - actually_lost)} have alternate paths."
            ),
        )

    def _all_reachable_from_roots(self, exclude: Set[str]) -> Set[str]:
        roots: Set[str] = set()
        for node in self._graph.all_nodes():
            nid = node.node_id
            if nid in exclude:
                continue
            incoming = self._graph.incoming(nid)
            incoming_valid = [e for e in incoming if e.source not in exclude]
            if not incoming_valid:
                roots.add(nid)

        reachable: Set[str] = set()
        for root in roots:
            visited: Set[str] = set()
            queue = deque([root])
            while queue:
                current = queue.popleft()
                if current in visited or current in exclude:
                    continue
                visited.add(current)
                reachable.add(current)
                for edge in self._graph.outgoing(current):
                    if edge.target not in visited and edge.target not in exclude:
                        queue.append(edge.target)

        return reachable

    def _find_broken_chains(self, removed: str) -> List[List[str]]:
        chains: List[List[str]] = []
        for edge in self._graph.incoming(removed):
            for out_edge in self._graph.outgoing(removed):
                chains.append([edge.source, removed, out_edge.target])
        return chains[:20]


# ── Constraint Propagation ───────────────────────────────────────────────────

@dataclass
class Constraint:
    variable: str
    domain_values: Set[str]
    source: str = ""


@dataclass
class PropagationResult:
    assignments: Dict[str, str]
    confidence: float
    steps: int
    unsatisfied: List[str]
    explanation: str


class ConstraintPropagator:
    """Propagate constraints through the causal graph to narrow down
    possible states.

    Given a set of known facts (constraints), propagate through
    requires/enables/prevents edges to determine what must/cannot
    be true.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def propagate(self, known_true: List[str],
                  known_false: Optional[List[str]] = None) -> PropagationResult:
        true_set: Set[str] = {c.lower().strip() for c in known_true}
        false_set: Set[str] = {c.lower().strip() for c in (known_false or [])}
        inferred_true: Set[str] = set()
        inferred_false: Set[str] = set()
        unsatisfied: List[str] = []
        steps = 0

        changed = True
        while changed and steps < 50:
            changed = False
            steps += 1
            all_true = true_set | inferred_true

            for concept in list(all_true):
                for edge in self._graph.outgoing(concept, RelationType.CAUSES):
                    if edge.target not in all_true and edge.target not in inferred_true:
                        if edge.confidence >= 0.5:
                            inferred_true.add(edge.target)
                            changed = True

                for edge in self._graph.outgoing(concept, RelationType.ENABLES):
                    if edge.target not in all_true and edge.target not in inferred_true:
                        if edge.confidence >= 0.6:
                            inferred_true.add(edge.target)
                            changed = True

                for edge in self._graph.outgoing(concept, RelationType.PREVENTS):
                    if edge.target not in false_set and edge.target not in inferred_false:
                        if edge.confidence >= 0.5:
                            inferred_false.add(edge.target)
                            changed = True

            for concept in list(all_true):
                for edge in self._graph.outgoing(concept, RelationType.REQUIRES):
                    required = edge.target
                    if required in false_set or required in inferred_false:
                        unsatisfied.append(
                            f"'{concept}' requires '{required}' but it is false/prevented"
                        )

        all_true_final = true_set | inferred_true
        assignments = {}
        for c in all_true_final:
            assignments[c] = "true"
        for c in false_set | inferred_false:
            assignments[c] = "false"

        confidence = 1.0 - (len(unsatisfied) * 0.15)
        confidence = max(confidence, 0.0)

        parts = []
        if inferred_true:
            parts.append(f"Inferred true: {', '.join(list(inferred_true)[:5])}")
        if inferred_false:
            parts.append(f"Inferred false: {', '.join(list(inferred_false)[:5])}")
        if unsatisfied:
            parts.append(f"Unsatisfied constraints: {'; '.join(unsatisfied[:3])}")

        return PropagationResult(
            assignments=assignments,
            confidence=confidence,
            steps=steps,
            unsatisfied=unsatisfied,
            explanation=". ".join(parts) if parts else "No new inferences from given constraints.",
        )


# ── Multi-Step Deduction Engine ──────────────────────────────────────────────

@dataclass
class DeductionStep:
    step_number: int
    operation: str
    proposition: str
    confidence: float
    justification: str


@dataclass
class DeductionChain:
    goal: str
    steps: List[DeductionStep]
    conclusion: str
    confidence: float
    working_memory_snapshot: List[Dict[str, Any]]
    success: bool


class DeductionEngine:
    """Multi-step deduction with explicit working memory.

    Combines forward chaining, backward chaining, constraint propagation,
    and abductive reasoning into a coherent reasoning process that
    tracks its own state through working memory.
    """

    def __init__(self, graph: CausalGraph, memory_capacity: int = 9) -> None:
        self._graph = graph
        self._engine = InferenceEngine(graph, max_depth=5, min_confidence=0.1)
        self._abductive = AbductiveReasoner(graph)
        self._constraints = ConstraintPropagator(graph)
        self._counterfactual = CounterfactualReasoner(graph)
        self._memory = WorkingMemory(capacity=memory_capacity)

    @property
    def working_memory(self) -> WorkingMemory:
        return self._memory

    def deduce(self, premises: List[str], goal: str) -> DeductionChain:
        self._memory.clear()
        steps: List[DeductionStep] = []
        step_num = 0

        for premise in premises:
            step_num += 1
            p_clean = premise.lower().strip()
            self._memory.push(p_clean, 1.0, "premise")
            steps.append(DeductionStep(
                step_number=step_num, operation="assert_premise",
                proposition=p_clean, confidence=1.0,
                justification="Given premise",
            ))

        goal_clean = goal.lower().strip()

        prop_result = self._constraints.propagate(premises)
        for concept, state in prop_result.assignments.items():
            if state == "true" and not self._memory.contains(concept):
                step_num += 1
                self._memory.push(concept, 0.8, "constraint_propagation")
                steps.append(DeductionStep(
                    step_number=step_num, operation="propagate",
                    proposition=concept, confidence=0.8,
                    justification=f"Inferred via constraint propagation",
                ))

        if self._memory.contains(goal_clean):
            item = self._memory.get(goal_clean)
            return DeductionChain(
                goal=goal_clean, steps=steps,
                conclusion=goal_clean,
                confidence=item.confidence if item else 0.8,
                working_memory_snapshot=self._memory.dump(),
                success=True,
            )

        for premise in premises:
            p_clean = premise.lower().strip()
            paths = self._engine.connect(p_clean, goal_clean, max_paths=3)
            if paths:
                best = paths[0]
                for edge in best.edges:
                    if not self._memory.contains(edge.target):
                        step_num += 1
                        self._memory.push(
                            edge.target, best.confidence,
                            f"forward_chain from {edge.source}",
                        )
                        steps.append(DeductionStep(
                            step_number=step_num, operation="forward_chain",
                            proposition=edge.target,
                            confidence=best.confidence,
                            justification=(
                                f"{edge.source} {edge.relation.value} {edge.target}"
                            ),
                        ))

                if self._memory.contains(goal_clean):
                    item = self._memory.get(goal_clean)
                    return DeductionChain(
                        goal=goal_clean, steps=steps,
                        conclusion=goal_clean,
                        confidence=item.confidence if item else best.confidence,
                        working_memory_snapshot=self._memory.dump(),
                        success=True,
                    )

        hypotheses = self._abductive.explain(goal_clean)
        for h in hypotheses[:3]:
            premise_set = {p.lower().strip() for p in premises}
            if h.explanation in premise_set or self._memory.contains(h.explanation):
                step_num += 1
                self._memory.push(goal_clean, h.confidence * 0.9, "abductive")
                steps.append(DeductionStep(
                    step_number=step_num, operation="abductive_inference",
                    proposition=goal_clean,
                    confidence=h.confidence * 0.9,
                    justification=(
                        f"Best explanation: {h.explanation} explains {goal_clean} "
                        f"(depth={h.explanatory_depth})"
                    ),
                ))
                return DeductionChain(
                    goal=goal_clean, steps=steps,
                    conclusion=goal_clean,
                    confidence=h.confidence * 0.9,
                    working_memory_snapshot=self._memory.dump(),
                    success=True,
                )

        step_num += 1
        steps.append(DeductionStep(
            step_number=step_num, operation="fail",
            proposition=goal_clean, confidence=0.0,
            justification="Could not derive goal from given premises",
        ))

        return DeductionChain(
            goal=goal_clean, steps=steps,
            conclusion="", confidence=0.0,
            working_memory_snapshot=self._memory.dump(),
            success=False,
        )

    def analyze_importance(self, concept: str) -> Dict[str, Any]:
        cf = self._counterfactual.remove_concept(concept)
        return {
            "concept": concept,
            "cascading_effects": cf.cascading_effects,
            "affected_conclusions": cf.affected_conclusions[:10],
            "broken_chains": len(cf.broken_chains),
            "summary": cf.summary,
            "is_load_bearing": cf.cascading_effects > 3,
        }
