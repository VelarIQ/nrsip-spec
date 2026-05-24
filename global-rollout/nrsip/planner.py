"""NRS Goal Decomposition Planner — Multi-Step Reasoning Through Planning.

This gives NRS the ability to:
1. Decompose complex questions into sub-questions
2. Plan multi-step reasoning chains
3. Evaluate and compare alternative approaches
4. Track progress toward answering complex queries
5. Identify when sub-answers contradict or support each other

A human asked "What caused the fall of Rome?" doesn't just retrieve a fact —
they decompose into economic factors, military factors, political factors,
evaluate evidence for each, and synthesize a coherent explanation.
This planner enables that same process.

Operates above the causal-graph GoalPlanner in reasoning_planning.py:
that module navigates edges in a CausalGraph; *this* module decomposes
natural-language queries into structured HTN plans that can be executed
by any combination of retrieval, computation, and inference back-ends.
"""

from __future__ import annotations

import logging
import math
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    from nrsi.lang.cognitive_primitives import nrsi_decompose, DecomposeResult
except ImportError:
    nrsi_decompose = None

logger = logging.getLogger("nrs.planner")

# ── Identifiers ──────────────────────────────────────────────────────────────

def _uid(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def _now() -> float:
    return time.time()


# ── Goal Types ───────────────────────────────────────────────────────────────

class GoalType(str, Enum):
    ANSWER = "answer"
    PROVE = "prove"
    COMPARE = "compare"
    EXPLAIN = "explain"
    LIST = "list"
    COMPUTE = "compute"
    EVALUATE = "evaluate"
    TEMPORAL = "temporal"


class GoalStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


class StepAction(str, Enum):
    RETRIEVE = "retrieve"
    COMPUTE = "compute"
    INFER = "infer"
    COMPARE = "compare"
    SYNTHESIZE = "synthesize"
    VERIFY = "verify"
    DECOMPOSE = "decompose"
    RANK = "rank"
    ENUMERATE = "enumerate"


# ── Data Objects ─────────────────────────────────────────────────────────────

@dataclass
class Goal:
    description: str
    goal_type: GoalType
    goal_id: str = field(default_factory=lambda: _uid("goal-"))
    priority: float = 1.0
    parent: Optional[str] = None
    constraints: Dict[str, Any] = field(default_factory=dict)
    status: GoalStatus = GoalStatus.PENDING
    result: Optional[Any] = None
    created_at: float = field(default_factory=_now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "description": self.description,
            "goal_type": self.goal_type.value,
            "priority": self.priority,
            "parent": self.parent,
            "constraints": self.constraints,
            "status": self.status.value,
            "result": self.result,
            "created_at": self.created_at,
        }


@dataclass
class PlanStep:
    action: StepAction
    description: str
    step_id: str = field(default_factory=lambda: _uid("step-"))
    inputs: List[str] = field(default_factory=list)
    status: GoalStatus = GoalStatus.PENDING
    result: Optional[Any] = None
    confidence: float = 0.0
    error: Optional[str] = None
    optional: bool = False
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    @property
    def elapsed_ms(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at or _now()
        return (end - self.started_at) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "action": self.action.value,
            "description": self.description,
            "inputs": self.inputs,
            "status": self.status.value,
            "result": self.result,
            "confidence": self.confidence,
            "error": self.error,
            "optional": self.optional,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class HTNPlan:
    """Hierarchical Task Network plan for answering a query."""

    plan_id: str = field(default_factory=lambda: _uid("plan-"))
    goal: Optional[Goal] = None
    steps: List[PlanStep] = field(default_factory=list)
    estimated_confidence: float = 0.0
    actual_confidence: float = 0.0
    status: GoalStatus = GoalStatus.PENDING
    decomposition_type: str = ""
    synthesis: Optional[str] = None
    original_query: str = ""
    degraded: bool = False
    created_at: float = field(default_factory=_now)
    finished_at: Optional[float] = None

    @property
    def completed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status == GoalStatus.COMPLETED)

    @property
    def progress(self) -> float:
        if not self.steps:
            return 0.0
        return self.completed_steps / len(self.steps)

    @property
    def elapsed_ms(self) -> float:
        end = self.finished_at or _now()
        return (end - self.created_at) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "goal": self.goal.to_dict() if self.goal else None,
            "steps": [s.to_dict() for s in self.steps],
            "estimated_confidence": self.estimated_confidence,
            "actual_confidence": self.actual_confidence,
            "status": self.status.value,
            "decomposition_type": self.decomposition_type,
            "synthesis": self.synthesis,
            "original_query": self.original_query,
            "degraded": self.degraded,
            "progress": self.progress,
            "elapsed_ms": self.elapsed_ms,
        }


# ── Decomposition Templates ─────────────────────────────────────────────────
#
# Each template is a list of (StepAction, description_template) tuples.
# {goal} is replaced with the goal description at plan-build time.

_DECOMPOSITION_TEMPLATES: Dict[str, List[Tuple[StepAction, str]]] = {
    "causal": [
        (StepAction.RETRIEVE, "Identify candidate causes of {goal}"),
        (StepAction.VERIFY, "Verify each candidate cause against available evidence"),
        (StepAction.RANK, "Rank causes by impact and evidential support"),
        (StepAction.INFER, "Identify interactions between causal factors"),
        (StepAction.SYNTHESIZE, "Synthesize causal explanation for {goal}"),
    ],
    "comparative": [
        (StepAction.DECOMPOSE, "Identify entities being compared in {goal}"),
        (StepAction.RETRIEVE, "Gather information about first entity"),
        (StepAction.RETRIEVE, "Gather information about second entity"),
        (StepAction.ENUMERATE, "Identify comparison dimensions"),
        (StepAction.COMPARE, "Compare entities on each dimension"),
        (StepAction.SYNTHESIZE, "Summarize comparison and key differences"),
    ],
    "explanatory": [
        (StepAction.DECOMPOSE, "Identify components/mechanisms of {goal}"),
        (StepAction.RETRIEVE, "Explain each component individually"),
        (StepAction.INFER, "Map interactions between components"),
        (StepAction.VERIFY, "Verify explanation consistency"),
        (StepAction.SYNTHESIZE, "Build coherent explanation of how {goal} works"),
    ],
    "temporal": [
        (StepAction.RETRIEVE, "Identify key events/periods related to {goal}"),
        (StepAction.COMPUTE, "Establish chronological ordering"),
        (StepAction.INFER, "Identify causal connections between events"),
        (StepAction.RETRIEVE, "Gather context for pivotal transitions"),
        (StepAction.SYNTHESIZE, "Narrate temporal progression of {goal}"),
    ],
    "analytical": [
        (StepAction.RETRIEVE, "Gather data and evidence for {goal}"),
        (StepAction.DECOMPOSE, "Break down into analyzable dimensions"),
        (StepAction.COMPUTE, "Identify patterns and trends"),
        (StepAction.INFER, "Evaluate significance of each pattern"),
        (StepAction.VERIFY, "Check for confounds and alternative explanations"),
        (StepAction.SYNTHESIZE, "Synthesize analytical conclusion for {goal}"),
    ],
    "evaluative": [
        (StepAction.DECOMPOSE, "Frame the decision/evaluation in {goal}"),
        (StepAction.ENUMERATE, "List arguments in favour"),
        (StepAction.ENUMERATE, "List arguments against"),
        (StepAction.RETRIEVE, "Assess risks and unknowns"),
        (StepAction.COMPARE, "Weigh trade-offs across criteria"),
        (StepAction.SYNTHESIZE, "Produce balanced evaluative judgement"),
    ],
    "enumerative": [
        (StepAction.RETRIEVE, "Identify scope and criteria for {goal}"),
        (StepAction.ENUMERATE, "Enumerate candidate items"),
        (StepAction.VERIFY, "Filter items against criteria"),
        (StepAction.RANK, "Rank or group qualifying items"),
        (StepAction.SYNTHESIZE, "Present organized list for {goal}"),
    ],
    "proof": [
        (StepAction.DECOMPOSE, "Identify claim to prove in {goal}"),
        (StepAction.RETRIEVE, "Gather premises and axioms"),
        (StepAction.INFER, "Construct chain of deductions"),
        (StepAction.VERIFY, "Check each inference step for validity"),
        (StepAction.SYNTHESIZE, "Present proof or identify gaps"),
    ],
}


# ── Goal-type detection heuristics ───────────────────────────────────────────

_GOAL_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(why|what caused|what causes|reason for)\b", "causal"),
    (r"\b(compare|vs\.?|versus|differ|difference between)\b", "comparative"),
    (r"\b(how does|how do|mechanism|explain how|how\b.{0,20}\bworks?)\b", "explanatory"),
    (r"\b(history|timeline|when did|chronolog|evolution of)\b", "temporal"),
    (r"\b(analy[sz]\w*|assess\w*|examin\w*|investigat\w*|stud(?:y|ies|ied))\b", "analytical"),
    (r"\b(should|pros and cons|worth|advisable|recommend)\b", "evaluative"),
    (r"\b(list|enumerate|name all|what are the|types of|examples of)\b", "enumerative"),
    (r"\b(prove|demonstrate that|show that|is it true)\b", "proof"),
    (r"\b(compute|calculate|how much|how many|what is the value)\b", "analytical"),
]

_GOAL_TYPE_MAP: Dict[str, GoalType] = {
    "causal": GoalType.ANSWER,
    "comparative": GoalType.COMPARE,
    "explanatory": GoalType.EXPLAIN,
    "temporal": GoalType.TEMPORAL,
    "analytical": GoalType.ANSWER,
    "evaluative": GoalType.EVALUATE,
    "enumerative": GoalType.LIST,
    "proof": GoalType.PROVE,
}


# ── Goal Decomposer ─────────────────────────────────────────────────────────

class GoalDecomposer:
    """Decompose complex goals into achievable sub-goals.

    Decomposition strategies:
    - Causal:       "Why X?" -> [identify causes, verify, rank by impact]
    - Comparative:  "X vs Y?" -> [describe X, describe Y, dimensions, compare]
    - Explanatory:  "How X works?" -> [components, explain each, interactions]
    - Temporal:     "History of X?" -> [events, order, connections]
    - Analytical:   "Analyze X" -> [gather, patterns, significance, synthesize]
    - Evaluative:   "Should we X?" -> [pros, cons, risks, weigh]
    - Enumerative:  "List X" -> [scope, enumerate, filter, rank]
    - Proof:        "Prove X" -> [premises, deductions, verify, present]
    """

    def decompose(self, query: str, domain: str = "general") -> HTNPlan:
        """Decompose a query into a structured plan."""
        if nrsi_decompose is not None:
            nrsi_result = nrsi_decompose(query, max_depth=2, domain=domain)
            if nrsi_result.steps:
                goal_type = _GOAL_TYPE_MAP.get(nrsi_result.decomposition_type, GoalType.ANSWER)
                goal = Goal(
                    description=query.strip(),
                    goal_type=goal_type,
                    constraints={"domain": domain},
                )
                steps = []
                for i, s in enumerate(nrsi_result.steps):
                    action_name = s.get("action", "retrieve").upper()
                    try:
                        action = StepAction[action_name]
                    except KeyError:
                        action = StepAction.RETRIEVE
                    inputs = [steps[i - 1].step_id] if i > 0 else []
                    steps.append(PlanStep(
                        action=action,
                        description=s.get("description", ""),
                        inputs=inputs,
                    ))
                plan = HTNPlan(
                    goal=goal,
                    steps=steps,
                    estimated_confidence=nrsi_result.estimated_confidence,
                    decomposition_type=nrsi_result.decomposition_type,
                )
                logger.debug("NRSI decomposed '%s' -> %s (%d steps)",
                            query[:60], nrsi_result.decomposition_type, len(steps))
                return plan

        decomposition = self._detect_decomposition_type(query)
        goal_type = _GOAL_TYPE_MAP.get(decomposition, GoalType.ANSWER)

        goal = Goal(
            description=query.strip(),
            goal_type=goal_type,
            constraints={"domain": domain},
        )

        steps = self._generate_steps(goal, decomposition)
        estimated = self._estimate_confidence(decomposition, domain)

        plan = HTNPlan(
            goal=goal,
            steps=steps,
            estimated_confidence=estimated,
            decomposition_type=decomposition,
        )
        logger.debug("Decomposed '%s' -> %s (%d steps)", query[:60], decomposition, len(steps))
        return plan

    def _detect_decomposition_type(self, query: str) -> str:
        """Classify the query into a decomposition strategy."""
        q = query.lower().strip()
        scores: Dict[str, float] = defaultdict(float)

        for pattern, dtype in _GOAL_PATTERNS:
            if re.search(pattern, q, re.IGNORECASE):
                scores[dtype] += 1.0

        if scores:
            best = max(scores, key=scores.get)  # type: ignore[arg-type]
            return best
        return "analytical"

    def _generate_steps(self, goal: Goal, decomposition: str) -> List[PlanStep]:
        """Generate plan steps based on decomposition template."""
        template = _DECOMPOSITION_TEMPLATES.get(decomposition, _DECOMPOSITION_TEMPLATES["analytical"])
        steps: List[PlanStep] = []

        for i, (action, desc_template) in enumerate(template):
            desc = desc_template.replace("{goal}", goal.description)
            inputs = [steps[i - 1].step_id] if i > 0 else []
            steps.append(PlanStep(
                action=action,
                description=desc,
                inputs=inputs,
            ))

        return steps

    @staticmethod
    def _estimate_confidence(decomposition: str, domain: str) -> float:
        base = {
            "causal": 0.55,
            "comparative": 0.70,
            "explanatory": 0.60,
            "temporal": 0.65,
            "analytical": 0.50,
            "evaluative": 0.45,
            "enumerative": 0.75,
            "proof": 0.40,
        }.get(decomposition, 0.50)

        domain_boost = {
            "math": 0.10,
            "science": 0.05,
            "history": 0.05,
            "general": 0.0,
        }.get(domain, 0.0)

        return min(base + domain_boost, 0.95)


# ── Plan Executor ────────────────────────────────────────────────────────────

class PlanExecutor:
    """Execute plans step by step, tracking progress and handling failures.

    Capability functions are injected at execution time so the planner
    stays decoupled from the knowledge layer:
      - retrieve_fn(query) -> str
      - compute_fn(expression) -> str
      - infer_fn(premises, goal) -> str
    """

    MAX_RETRIES = 2

    def __init__(self) -> None:
        self._step_handlers: Dict[StepAction, str] = {
            StepAction.RETRIEVE: "retrieve_fn",
            StepAction.COMPUTE: "compute_fn",
            StepAction.INFER: "infer_fn",
            StepAction.COMPARE: "infer_fn",
            StepAction.SYNTHESIZE: "infer_fn",
            StepAction.VERIFY: "infer_fn",
            StepAction.DECOMPOSE: "infer_fn",
            StepAction.RANK: "infer_fn",
            StepAction.ENUMERATE: "retrieve_fn",
        }

    def execute_step(
        self,
        step: PlanStep,
        context: Dict[str, Any],
        capabilities: Dict[str, Callable],
    ) -> PlanStep:
        """Execute a single plan step using provided capabilities."""
        step.started_at = _now()
        step.status = GoalStatus.ACTIVE

        fn_key = self._step_handlers.get(step.action, "infer_fn")
        fn = capabilities.get(fn_key)

        if fn is None:
            step.status = GoalStatus.COMPLETED
            step.result = f"[no handler for {step.action.value}] {step.description}"
            step.confidence = 0.3
            step.finished_at = _now()
            return step

        gathered_inputs = []
        for ref_id in step.inputs:
            if ref_id in context:
                gathered_inputs.append(str(context[ref_id]))

        prompt = step.description
        if gathered_inputs:
            prompt += " | Context: " + "; ".join(gathered_inputs)

        retries = 0
        while retries <= self.MAX_RETRIES:
            try:
                raw = fn(prompt)
                step.result = raw
                step.confidence = self._score_result(raw)
                step.status = GoalStatus.COMPLETED
                step.error = None
                break
            except Exception as exc:
                retries += 1
                step.error = f"{type(exc).__name__}: {exc}"
                logger.warning("Step %s attempt %d failed: %s", step.step_id, retries, step.error)
                if retries > self.MAX_RETRIES:
                    step.status = GoalStatus.FAILED

        step.finished_at = _now()
        return step

    def execute_plan(
        self,
        plan: HTNPlan,
        capabilities: Dict[str, Callable],
    ) -> HTNPlan:
        """Execute all steps in sequence, feeding results forward."""
        plan.status = GoalStatus.ACTIVE
        context: Dict[str, Any] = {}

        for step in plan.steps:
            self.execute_step(step, context, capabilities)
            if step.status == GoalStatus.COMPLETED and step.result is not None:
                context[step.step_id] = step.result
            elif step.status == GoalStatus.FAILED:
                logger.warning("Step %s failed; attempting replan", step.step_id)
                replacement = self.replan_on_failure(plan, step)
                if replacement is not None:
                    self.execute_step(replacement, context, capabilities)
                    if replacement.status == GoalStatus.COMPLETED:
                        context[replacement.step_id] = replacement.result
                        step.result = replacement.result
                        step.confidence = replacement.confidence
                        step.status = GoalStatus.COMPLETED

        completed = sum(1 for s in plan.steps if s.status == GoalStatus.COMPLETED)
        if completed == len(plan.steps):
            plan.status = GoalStatus.COMPLETED
        elif completed > 0:
            plan.status = GoalStatus.ACTIVE
        else:
            plan.status = GoalStatus.FAILED

        confidences = [s.confidence for s in plan.steps if s.confidence > 0]
        plan.actual_confidence = _geometric_mean(confidences) if confidences else 0.0
        plan.finished_at = _now()
        return plan

    def replan_on_failure(self, plan: HTNPlan, failed_step: PlanStep) -> Optional[PlanStep]:
        """Generate a simpler replacement step when one fails."""
        if failed_step.action == StepAction.COMPUTE:
            return PlanStep(
                action=StepAction.RETRIEVE,
                description=f"Look up result instead of computing: {failed_step.description}",
                inputs=failed_step.inputs,
            )
        if failed_step.action == StepAction.INFER:
            return PlanStep(
                action=StepAction.RETRIEVE,
                description=f"Retrieve supporting evidence: {failed_step.description}",
                inputs=failed_step.inputs,
            )
        if failed_step.action == StepAction.VERIFY:
            return PlanStep(
                action=StepAction.RETRIEVE,
                description=f"Find corroborating sources: {failed_step.description}",
                inputs=failed_step.inputs,
            )
        return None

    @staticmethod
    def _score_result(raw: Any) -> float:
        """Heuristic confidence score for a step result."""
        if raw is None:
            return 0.0
        s = str(raw)
        if not s.strip():
            return 0.1
        length_score = min(len(s) / 200, 1.0) * 0.4
        specificity = 0.0
        specificity_signals = [
            r"\d{4}",
            r"\b(because|therefore|however|specifically)\b",
            r"\b(according to|evidence|study|source)\b",
            r"\b(approximately|percent|ratio)\b",
        ]
        for pattern in specificity_signals:
            if re.search(pattern, s, re.IGNORECASE):
                specificity += 0.15
        specificity = min(specificity, 0.6)
        return min(length_score + specificity, 1.0)


# ── Plan Synthesizer ─────────────────────────────────────────────────────────

class PlanSynthesizer:
    """Combine step results into a coherent answer."""

    _SYNTHESIS_TEMPLATES: Dict[str, str] = {
        "causal": (
            "The analysis identified the following factors:\n{factors}\n\n"
            "These factors interact as follows:\n{interactions}\n\n"
            "Overall: {conclusion}"
        ),
        "comparative": (
            "Comparison across {n_dims} dimensions:\n{dimensions}\n\n"
            "Key differences: {differences}\n"
            "Key similarities: {similarities}"
        ),
        "explanatory": (
            "{goal} works through these mechanisms:\n{mechanisms}\n\n"
            "These components interact: {interactions}\n\n"
            "In summary: {conclusion}"
        ),
        "temporal": (
            "Timeline of {goal}:\n{timeline}\n\n"
            "Key transitions: {transitions}\n"
            "Overall trajectory: {conclusion}"
        ),
        "analytical": (
            "Analysis of {goal}:\n\nData gathered:\n{data}\n\n"
            "Patterns identified:\n{patterns}\n\n"
            "Significance: {conclusion}"
        ),
        "evaluative": (
            "Evaluation of {goal}:\n\nArguments for:\n{pros}\n\n"
            "Arguments against:\n{cons}\n\n"
            "Risks: {risks}\n\nJudgement: {conclusion}"
        ),
        "enumerative": (
            "Items identified for {goal}:\n{items}\n\n"
            "({n_items} items after filtering and ranking)"
        ),
        "proof": (
            "Claim: {claim}\n\nPremises:\n{premises}\n\n"
            "Deduction chain:\n{chain}\n\n"
            "Validity: {conclusion}"
        ),
    }

    def synthesize(self, plan: HTNPlan) -> str:
        """Combine completed step results into a coherent narrative."""
        if not plan.steps:
            return "No steps were executed."

        results = []
        for step in plan.steps:
            if step.status == GoalStatus.COMPLETED and step.result:
                results.append(str(step.result))

        if not results:
            return "Plan execution produced no results."

        decomp = plan.decomposition_type
        goal_desc = plan.goal.description if plan.goal else "the query"

        if decomp in ("causal",):
            return self._synthesize_causal(goal_desc, plan.steps)
        if decomp in ("comparative",):
            return self._synthesize_comparative(goal_desc, plan.steps)
        if decomp in ("evaluative",):
            return self._synthesize_evaluative(goal_desc, plan.steps)
        return self._synthesize_generic(goal_desc, plan.steps)

    def _synthesize_causal(self, goal: str, steps: List[PlanStep]) -> str:
        parts = [f"Regarding: {goal}\n"]
        factor_results = [s for s in steps if s.action in (StepAction.RETRIEVE, StepAction.VERIFY)]
        ranking = [s for s in steps if s.action == StepAction.RANK]
        interactions = [s for s in steps if s.action == StepAction.INFER]
        synthesis = [s for s in steps if s.action == StepAction.SYNTHESIZE]

        if factor_results:
            parts.append("Identified factors:")
            for i, s in enumerate(factor_results, 1):
                parts.append(f"  {i}. {s.result or s.description}")

        if ranking:
            parts.append(f"\nRanking: {ranking[0].result or 'see above'}")

        if interactions:
            parts.append(f"\nInteractions: {interactions[0].result or 'complex multi-factor'}")

        if synthesis:
            parts.append(f"\nConclusion: {synthesis[0].result}")
        elif factor_results:
            parts.append(f"\nConclusion: Multiple factors contribute to {goal}.")

        return "\n".join(parts)

    def _synthesize_comparative(self, goal: str, steps: List[PlanStep]) -> str:
        parts = [f"Comparison: {goal}\n"]
        retrieval = [s for s in steps if s.action == StepAction.RETRIEVE]
        comparison = [s for s in steps if s.action == StepAction.COMPARE]
        synthesis = [s for s in steps if s.action == StepAction.SYNTHESIZE]

        for i, s in enumerate(retrieval):
            parts.append(f"Entity {i + 1}: {s.result or s.description}")

        if comparison:
            parts.append(f"\nDirect comparison: {comparison[0].result or 'see above'}")

        if synthesis:
            parts.append(f"\nSummary: {synthesis[0].result}")

        return "\n".join(parts)

    def _synthesize_evaluative(self, goal: str, steps: List[PlanStep]) -> str:
        parts = [f"Evaluation: {goal}\n"]
        pros = [s for s in steps if "favour" in s.description.lower() or "for" in s.description.lower()]
        cons = [s for s in steps if "against" in s.description.lower()]
        risks = [s for s in steps if "risk" in s.description.lower()]
        synthesis = [s for s in steps if s.action == StepAction.SYNTHESIZE]

        if pros:
            parts.append(f"For: {pros[0].result or 'see analysis'}")
        if cons:
            parts.append(f"Against: {cons[0].result or 'see analysis'}")
        if risks:
            parts.append(f"Risks: {risks[0].result or 'see analysis'}")
        if synthesis:
            parts.append(f"\nJudgement: {synthesis[0].result}")

        return "\n".join(parts)

    def _synthesize_generic(self, goal: str, steps: List[PlanStep]) -> str:
        parts = [f"Analysis of: {goal}\n"]
        for i, step in enumerate(steps, 1):
            if step.status == GoalStatus.COMPLETED and step.result:
                parts.append(f"Step {i} ({step.action.value}): {step.result}")
            elif step.status == GoalStatus.FAILED:
                parts.append(f"Step {i} ({step.action.value}): [failed] {step.error or ''}")

        synthesis_steps = [s for s in steps if s.action == StepAction.SYNTHESIZE]
        if synthesis_steps and synthesis_steps[0].result:
            parts.append(f"\nConclusion: {synthesis_steps[0].result}")

        return "\n".join(parts)


# ── Contradiction / Support Detector ─────────────────────────────────────────

class EvidenceCoherenceChecker:
    """Identify when sub-results contradict or support each other."""

    CONTRADICTION_SIGNALS = [
        (r"\bnot\b", r"\bis\b"),
        (r"\bincreased?\b", r"\bdecreased?\b"),
        (r"\bbetter\b", r"\bworse\b"),
        (r"\bsuccess\b", r"\bfailure\b"),
        (r"\btrue\b", r"\bfalse\b"),
        (r"\bpositive\b", r"\bnegative\b"),
        (r"\bmore\b", r"\bless\b"),
        (r"\bhigher\b", r"\blower\b"),
    ]

    def check_coherence(self, steps: List[PlanStep]) -> Dict[str, Any]:
        completed = [s for s in steps if s.status == GoalStatus.COMPLETED and s.result]
        if len(completed) < 2:
            return {"coherent": True, "contradictions": [], "supports": []}

        contradictions: List[Dict[str, str]] = []
        supports: List[Dict[str, str]] = []

        for i in range(len(completed)):
            for j in range(i + 1, len(completed)):
                a_text = str(completed[i].result).lower()
                b_text = str(completed[j].result).lower()
                rel = self._compare_pair(a_text, b_text)

                if rel == "contradiction":
                    contradictions.append({
                        "step_a": completed[i].step_id,
                        "step_b": completed[j].step_id,
                        "a_excerpt": str(completed[i].result)[:120],
                        "b_excerpt": str(completed[j].result)[:120],
                    })
                elif rel == "support":
                    supports.append({
                        "step_a": completed[i].step_id,
                        "step_b": completed[j].step_id,
                    })

        return {
            "coherent": len(contradictions) == 0,
            "contradictions": contradictions,
            "supports": supports,
            "n_checked_pairs": len(completed) * (len(completed) - 1) // 2,
        }

    def _compare_pair(self, a: str, b: str) -> str:
        a_words = set(a.split())
        b_words = set(b.split())
        overlap = a_words & b_words

        contradiction_score = 0
        for pos_pat, neg_pat in self.CONTRADICTION_SIGNALS:
            a_pos = bool(re.search(pos_pat, a))
            a_neg = bool(re.search(neg_pat, a))
            b_pos = bool(re.search(pos_pat, b))
            b_neg = bool(re.search(neg_pat, b))
            if (a_pos and b_neg) or (a_neg and b_pos):
                contradiction_score += 1

        if contradiction_score >= 2 and overlap:
            return "contradiction"

        if len(overlap) > max(len(a_words), len(b_words)) * 0.3:
            return "support"

        return "neutral"


# ── Unified Planner ──────────────────────────────────────────────────────────

class Planner:
    """Unified planning engine for NRS.

    Main API for goal decomposition, execution, and synthesis.
    """

    def __init__(self, max_history: int = 200) -> None:
        self._decomposer = GoalDecomposer()
        self._executor = PlanExecutor()
        self._synthesizer = PlanSynthesizer()
        self._coherence = EvidenceCoherenceChecker()
        self._active_plans: Dict[str, HTNPlan] = {}
        self._completed_plans: List[HTNPlan] = []
        self._max_history = max_history

    def plan(self, query: str, domain: str = "general",
             context: Optional[Dict[str, Any]] = None) -> HTNPlan:
        """Create a plan for answering a query.

        Uses template-based decomposition from GoalDecomposer as a
        baseline, then enriches with query-structure-aware steps that
        handle comparisons, causal chains, computations, and evaluations
        more effectively.
        """
        p = self._decomposer.decompose(query, domain)
        p.original_query = query

        enriched = self._enrich_steps(query, domain, p)
        if enriched:
            p.steps = enriched

        if context:
            if context.get("open_questions"):
                for oq in context["open_questions"][:3]:
                    p.steps.append(PlanStep(
                        step_id=_uid("oq_"),
                        action=StepAction.RETRIEVE,
                        description=f"Address open question: {oq}",
                    ))
            if context.get("primary_topic") and context["primary_topic"].lower() not in query.lower():
                p.steps.insert(0, PlanStep(
                    step_id=_uid("ctx_"),
                    action=StepAction.RETRIEVE,
                    description=f"Connect to prior topic: {context['primary_topic']}",
                ))
        self._active_plans[p.plan_id] = p
        return p

    def _enrich_steps(self, query: str, domain: str,
                      plan: HTNPlan) -> Optional[List[PlanStep]]:
        """Build richer step sequences by analysing query structure.

        Returns a new step list when the query matches a recognised
        pattern, or None to keep the template-based steps as-is.
        """
        ql = query.lower()
        steps: List[PlanStep] = []

        steps.append(PlanStep(
            action=StepAction.RETRIEVE,
            description=f"Gather relevant knowledge about: {query[:100]}",
            status=GoalStatus.PENDING, optional=False))

        if domain and domain != "general":
            steps.append(PlanStep(
                action=StepAction.RETRIEVE,
                description=f"Retrieve {domain}-specific context and definitions",
                status=GoalStatus.PENDING, optional=True))

        if any(w in ql for w in ("compare", "versus", "vs", "difference between", "contrast")):
            parts = re.split(r'\b(?:and|vs|versus|or|compared to)\b', query, flags=re.I)
            for part in parts[:3]:
                part = part.strip()
                if len(part) > 5:
                    steps.append(PlanStep(
                        action=StepAction.RETRIEVE,
                        description=f"Analyze: {part}",
                        status=GoalStatus.PENDING, optional=False))
            steps.append(PlanStep(
                action=StepAction.INFER,
                description="Compare and contrast the gathered information",
                status=GoalStatus.PENDING, optional=False))

        elif any(w in ql for w in ("why", "how", "cause", "effect", "impact", "consequence")):
            steps.append(PlanStep(
                action=StepAction.INFER,
                description="Identify causal relationships and mechanisms",
                status=GoalStatus.PENDING, optional=False))
            steps.append(PlanStep(
                action=StepAction.INFER,
                description="Trace cause-effect chains and evaluate strength",
                status=GoalStatus.PENDING, optional=False))

        elif any(w in ql for w in ("calculate", "compute", "solve", "equation", "formula")):
            steps.append(PlanStep(
                action=StepAction.COMPUTE,
                description=f"Compute: {query}",
                status=GoalStatus.PENDING, optional=False))
            steps.append(PlanStep(
                action=StepAction.INFER,
                description="Verify computation and explain steps",
                status=GoalStatus.PENDING, optional=False))

        elif any(w in ql for w in ("should", "best", "recommend", "evaluate", "assess")):
            steps.append(PlanStep(
                action=StepAction.RETRIEVE,
                description="Gather criteria and alternatives",
                status=GoalStatus.PENDING, optional=False))
            steps.append(PlanStep(
                action=StepAction.INFER,
                description="Evaluate alternatives against criteria",
                status=GoalStatus.PENDING, optional=False))
            steps.append(PlanStep(
                action=StepAction.INFER,
                description="Synthesize recommendation with trade-offs",
                status=GoalStatus.PENDING, optional=False))

        else:
            steps.append(PlanStep(
                action=StepAction.INFER,
                description="Analyze and reason about the gathered information",
                status=GoalStatus.PENDING, optional=False))

        steps.append(PlanStep(
            action=StepAction.SYNTHESIZE,
            description="Synthesize all findings into a comprehensive answer",
            status=GoalStatus.PENDING, optional=False))

        if len(steps) <= len(plan.steps):
            return None
        return steps

    def execute(
        self,
        plan: HTNPlan,
        knowledge_fn: Optional[Callable] = None,
        compute_fn: Optional[Callable] = None,
        retrieve_fn: Optional[Callable] = None,
        infer_fn: Optional[Callable] = None,
    ) -> HTNPlan:
        """Execute a plan using provided capability functions.

        At least one function should be provided; missing capabilities
        produce low-confidence placeholder results.
        """
        capabilities: Dict[str, Callable] = {}
        if retrieve_fn:
            capabilities["retrieve_fn"] = retrieve_fn
        if knowledge_fn:
            capabilities.setdefault("retrieve_fn", knowledge_fn)
        if compute_fn:
            capabilities["compute_fn"] = compute_fn
        if infer_fn:
            capabilities["infer_fn"] = infer_fn
        if retrieve_fn and "infer_fn" not in capabilities:
            capabilities["infer_fn"] = retrieve_fn

        plan = self._executor.execute_plan(plan, capabilities)

        coherence = self._coherence.check_coherence(plan.steps)
        if not coherence["coherent"]:
            logger.info("Plan %s has %d contradictions", plan.plan_id, len(coherence["contradictions"]))

        plan.synthesis = self._synthesizer.synthesize(plan)

        if plan.plan_id in self._active_plans:
            del self._active_plans[plan.plan_id]
        self._completed_plans.append(plan)
        if len(self._completed_plans) > self._max_history:
            self._completed_plans = self._completed_plans[-self._max_history:]

        return plan

    def repair(self, plan: HTNPlan, failed_step_idx: int,
               retrieve_fn: Optional[Callable] = None,
               compute_fn: Optional[Callable] = None,
               infer_fn: Optional[Callable] = None) -> HTNPlan:
        """Repair a plan when a step fails by replanning from the failure point.

        Three strategies are tried in order:
        1. Skip — if the failed step is optional, mark it skipped and re-execute.
        2. Decompose — replan the failed step into finer sub-steps.
        3. Degrade — mark the step failed and continue with remaining steps.
        """
        if failed_step_idx >= len(plan.steps):
            return plan

        failed_step = plan.steps[failed_step_idx]

        if failed_step.optional:
            failed_step.status = GoalStatus.COMPLETED
            failed_step.result = "[skipped — optional step]"
            return self.execute(plan, retrieve_fn=retrieve_fn,
                                compute_fn=compute_fn, infer_fn=infer_fn)

        sub_plan = self.plan(
            f"Alternative approach: {failed_step.description}",
            domain=(plan.goal.constraints.get("domain", "general")
                    if plan.goal else "general"))
        if sub_plan and len(sub_plan.steps) > 0:
            new_steps = (plan.steps[:failed_step_idx] +
                         sub_plan.steps +
                         plan.steps[failed_step_idx + 1:])
            plan.steps = new_steps
            return self.execute(plan, retrieve_fn=retrieve_fn,
                                compute_fn=compute_fn, infer_fn=infer_fn)

        failed_step.status = GoalStatus.FAILED
        failed_step.result = "Step failed, continuing with available information"
        capabilities: Dict[str, Callable] = {}
        if retrieve_fn:
            capabilities["retrieve_fn"] = retrieve_fn
        if compute_fn:
            capabilities["compute_fn"] = compute_fn
        if infer_fn:
            capabilities["infer_fn"] = infer_fn

        remaining = plan.steps[failed_step_idx + 1:]
        for step in remaining:
            if step.status == GoalStatus.PENDING:
                fn_key = self._executor._step_handlers.get(step.action, "infer_fn")
                fn = capabilities.get(fn_key)
                if fn is not None:
                    try:
                        step.result = fn(step.description)
                        step.status = GoalStatus.COMPLETED
                    except Exception:
                        step.status = GoalStatus.FAILED
        plan.degraded = True
        return plan

    def explain_plan(self, plan: HTNPlan) -> str:
        """Explain the plan in natural language."""
        if plan.goal is None:
            return "Empty plan."

        lines = [
            f"Plan to {plan.goal.goal_type.value}: {plan.goal.description}",
            f"Strategy: {plan.decomposition_type}",
            f"Steps ({len(plan.steps)}):",
        ]
        for i, step in enumerate(plan.steps, 1):
            deps = f" (depends on step {plan.steps.index(plan.steps[0]) + 1})" if step.inputs else ""
            status = step.status.value
            lines.append(f"  {i}. [{status}] {step.action.value}: {step.description}{deps}")

        lines.append(f"Estimated confidence: {plan.estimated_confidence:.0%}")
        if plan.actual_confidence > 0:
            lines.append(f"Actual confidence:    {plan.actual_confidence:.0%}")
        return "\n".join(lines)

    def synthesize_results(self, plan: HTNPlan) -> str:
        """Combine step results into a coherent answer."""
        return self._synthesizer.synthesize(plan)

    def check_coherence(self, plan: HTNPlan) -> Dict[str, Any]:
        """Check whether step results contradict or support each other."""
        return self._coherence.check_coherence(plan.steps)

    @property
    def stats(self) -> Dict[str, Any]:
        completed = self._completed_plans
        succeeded = [p for p in completed if p.status == GoalStatus.COMPLETED]
        confidences = [p.actual_confidence for p in succeeded if p.actual_confidence > 0]
        decomp_counts: Dict[str, int] = defaultdict(int)
        for p in completed:
            decomp_counts[p.decomposition_type] += 1

        return {
            "active_plans": len(self._active_plans),
            "completed_plans": len(completed),
            "success_rate": len(succeeded) / max(len(completed), 1),
            "mean_confidence": sum(confidences) / max(len(confidences), 1),
            "decomposition_distribution": dict(decomp_counts),
            "mean_steps_per_plan": (
                sum(len(p.steps) for p in completed) / max(len(completed), 1)
            ),
        }


# ── Helpers ──────────────────────────────────────────────────────────────────

def _geometric_mean(values: List[float]) -> float:
    if not values:
        return 0.0
    clamped = [max(v, 1e-9) for v in values]
    log_sum = sum(math.log(v) for v in clamped)
    return math.exp(log_sum / len(clamped))
