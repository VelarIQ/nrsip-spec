"""NRS Reasoning — Goal Decomposition & Planning.

Means-end analysis, subgoal generation, plan evaluation, precondition
checking, and action sequencing over the causal knowledge graph.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType
from .reasoning_inference import InferenceEngine, PathFinder


class ActionStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"


@dataclass
class PlanAction:
    """A single action in a plan."""
    action_id: str
    description: str
    preconditions: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)
    cost: float = 1.0
    confidence: float = 0.5
    status: ActionStatus = ActionStatus.PENDING
    depends_on: List[str] = field(default_factory=list)


@dataclass
class Plan:
    """An ordered sequence of actions to achieve a goal."""
    goal: str
    actions: List[PlanAction] = field(default_factory=list)
    preconditions_met: List[str] = field(default_factory=list)
    preconditions_unmet: List[str] = field(default_factory=list)
    total_cost: float = 0.0
    success_probability: float = 0.0
    reasoning_trace: List[str] = field(default_factory=list)

    @property
    def is_feasible(self) -> bool:
        return len(self.preconditions_unmet) == 0 and len(self.actions) > 0

    @property
    def action_count(self) -> int:
        return len(self.actions)


# ── Means-End Analyzer ───────────────────────────────────────────────────────

class MeansEndAnalyzer:
    """Find paths from current state to goal state through the causal graph.

    Uses backward chaining from the goal to find what needs to be true,
    then forward chaining from the current state to find what can be achieved.
    """

    def __init__(self, graph: CausalGraph, max_depth: int = 6) -> None:
        self._graph = graph
        self._engine = InferenceEngine(graph, max_depth=max_depth, min_confidence=0.1)
        self._pathfinder = PathFinder(graph, max_depth=max_depth, min_confidence=0.05)

    def analyze(self, current_state: List[str], goal: str) -> Dict[str, Any]:
        goal = goal.lower().strip()
        current = {s.lower().strip() for s in current_state}

        if goal in current:
            return {
                "status": "already_achieved",
                "goal": goal,
                "explanation": f"'{goal}' is already in the current state.",
            }

        paths_to_goal: List[Any] = []
        for state_concept in current:
            found = self._pathfinder.find_paths(state_concept, goal, max_paths=3)
            paths_to_goal.extend(found)

        if not paths_to_goal:
            backward = self._engine.backward(goal, max_results=10)
            potential_enablers = [r.conclusion for r in backward]
            return {
                "status": "no_direct_path",
                "goal": goal,
                "potential_enablers": potential_enablers[:5],
                "explanation": f"No direct path from current state to '{goal}'. "
                               f"Possible enablers: {potential_enablers[:3]}",
            }

        paths_to_goal.sort(key=lambda p: p.confidence, reverse=True)
        best = paths_to_goal[0]

        return {
            "status": "path_found",
            "goal": goal,
            "best_path": best.path,
            "confidence": best.confidence,
            "depth": best.depth,
            "alternatives": len(paths_to_goal),
            "explanation": f"Found {len(paths_to_goal)} path(s). "
                           f"Best: {' → '.join(best.path)} "
                           f"(confidence {best.confidence:.3f})",
        }


# ── Subgoal Generator ────────────────────────────────────────────────────────

class SubgoalGenerator:
    """Decompose a goal into achievable subgoals by finding required
    preconditions in the causal graph."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def decompose(self, goal: str, current_state: Optional[List[str]] = None,
                  max_subgoals: int = 25) -> List[str]:
        goal = goal.lower().strip()
        current = {s.lower().strip() for s in (current_state or [])}
        subgoals: List[str] = []
        visited: Set[str] = set()
        queue = deque([goal])

        while queue and len(subgoals) < max_subgoals:
            concept = queue.popleft()
            if concept in visited:
                continue
            visited.add(concept)

            for edge in self._graph.incoming(concept, RelationType.REQUIRES):
                if edge.source not in current and edge.source not in visited:
                    subgoals.append(edge.source)
                    queue.append(edge.source)

            for edge in self._graph.incoming(concept, RelationType.ENABLES):
                if edge.source not in current and edge.source not in visited:
                    subgoals.append(edge.source)
                    queue.append(edge.source)

            for edge in self._graph.incoming(concept, RelationType.CAUSES):
                if edge.source not in current and edge.source not in visited:
                    subgoals.append(edge.source)

        return subgoals

    def find_blockers(self, goal: str) -> List[str]:
        goal = goal.lower().strip()
        goal = re.sub(
            r"^(what\s+blocks?\s+|what\s+prevents?\s+|what\s+stops?\s+)",
            "",
            goal,
        )
        goal = re.sub(r"\?$", "", goal).strip()

        blockers: List[str] = []
        for edge in self._graph.incoming(goal, RelationType.PREVENTS):
            blockers.append(edge.source)
        for edge in self._graph.incoming(goal, RelationType.INHIBITS):
            blockers.append(edge.source)

        if not blockers:
            goal_tokens = set(goal.split()) - {
                "a", "an", "the", "to", "of", "for", "and", "or",
            }
            for node in self._graph.all_nodes():
                node_lower = node.concept.lower()
                if any(
                    tok in node_lower for tok in goal_tokens if len(tok) > 2
                ):
                    nid = node.node_id
                    for edge in self._graph.incoming(nid, RelationType.PREVENTS):
                        blockers.append(edge.source)
                    for edge in self._graph.incoming(nid, RelationType.INHIBITS):
                        blockers.append(edge.source)
                    for edge in self._graph.incoming(nid, RelationType.REQUIRES):
                        blockers.append(f"unmet:{edge.source}")

        return list(set(blockers))


# ── Plan Builder ─────────────────────────────────────────────────────────────

class PlanBuilder:
    """Build an executable plan from means-end analysis and subgoal decomposition."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._analyzer = MeansEndAnalyzer(graph)
        self._subgoals = SubgoalGenerator(graph)

    def build_plan(self, goal: str, current_state: Optional[List[str]] = None) -> Plan:
        current = current_state or []
        current_set = {s.lower().strip() for s in current}
        goal_clean = goal.lower().strip()
        plan = Plan(goal=goal_clean)

        if goal_clean in current_set:
            plan.reasoning_trace.append(f"Goal '{goal_clean}' already achieved.")
            plan.success_probability = 1.0
            return plan

        analysis = self._analyzer.analyze(current, goal_clean)
        plan.reasoning_trace.append(f"Means-end: {analysis['status']}")

        if analysis["status"] == "path_found":
            path = analysis["best_path"]
            for i in range(len(path) - 1):
                src, tgt = path[i], path[i + 1]
                edge = None
                for e in self._graph.outgoing(src):
                    if e.target == tgt:
                        edge = e
                        break

                action = PlanAction(
                    action_id=f"step-{i+1}",
                    description=f"{src} {edge.relation.value if edge else '→'} {tgt}",
                    preconditions=[src] if src not in current_set else [],
                    effects=[tgt],
                    confidence=edge.confidence if edge else 0.5,
                    depends_on=[f"step-{i}"] if i > 0 else [],
                )

                if src in current_set or i == 0:
                    action.status = ActionStatus.READY
                    plan.preconditions_met.append(src)
                else:
                    plan.preconditions_unmet.append(src)

                plan.actions.append(action)
                plan.total_cost += action.cost

            plan.success_probability = analysis["confidence"]

        subgoals = self._subgoals.decompose(goal_clean, current)
        if subgoals:
            plan.reasoning_trace.append(f"Subgoals identified: {subgoals[:5]}")

        blockers = self._subgoals.find_blockers(goal_clean)
        if blockers:
            plan.reasoning_trace.append(f"Blockers: {blockers}")
            for b in blockers:
                if b in current_set:
                    plan.preconditions_unmet.append(f"remove:{b}")

        return plan

    def evaluate_plan(self, plan: Plan) -> Dict[str, Any]:
        return {
            "feasible": plan.is_feasible,
            "actions": plan.action_count,
            "success_probability": plan.success_probability,
            "total_cost": plan.total_cost,
            "unmet_preconditions": plan.preconditions_unmet,
            "reasoning": plan.reasoning_trace,
        }


# ── Goal Planner (Unified) ──────────────────────────────────────────────────

class GoalPlanner:
    """Unified planning interface."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._builder = PlanBuilder(graph)

    def plan(self, goal: str, current_state: Optional[List[str]] = None) -> Plan:
        return self._builder.build_plan(goal, current_state)

    def evaluate(self, plan: Plan) -> Dict[str, Any]:
        return self._builder.evaluate_plan(plan)

    def what_do_i_need(self, goal: str) -> List[str]:
        gen = SubgoalGenerator(self._graph)
        return gen.decompose(goal)

    def what_blocks_me(self, goal: str) -> List[str]:
        gen = SubgoalGenerator(self._graph)
        return gen.find_blockers(goal)
