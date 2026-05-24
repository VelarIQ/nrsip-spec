"""NRS Reasoning — Formal Logic & Inference Engine.

First-order logic representation with Robinson unification, forward chaining
(data-driven derivation), backward chaining (goal-directed proof search),
contradiction detection, and pattern-based natural-language extraction.

Unlike the graph-based inference in reasoning_inference.py (which operates on
CausalGraph edges and typed relations), this module works with classical
logical forms: terms, literals, rules, and substitutions.  It is the
foundation for any reasoning that needs *proof-theoretic* guarantees rather
than probabilistic path-scoring.

All transformer-free.  No external ML dependencies.  Pure stdlib + typing.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple, Union

logger = logging.getLogger("nrs.logic-engine")

__all__ = [
    "Term",
    "Variable",
    "Constant",
    "Literal",
    "Rule",
    "Fact",
    "ProofStep",
    "ProofResult",
    "Contradiction",
    "LogicResult",
    "UnificationEngine",
    "ForwardChainer",
    "BackwardChainer",
    "ContradictionDetector",
    "NLToLogic",
    "LogicEngine",
]


# ── Knowledge Representation ────────────────────────────────────────────────


@dataclass(frozen=True)
class Term:
    """A logical term: constant, variable, or function application.

    Variables are distinguished by ``is_variable=True`` (convention: names
    starting with uppercase, e.g. ``X``, ``Who``).  Function terms carry
    positional args, e.g. ``f(a, g(X))`` is ``Term("f", (a, g_X))``.
    """

    name: str
    args: Tuple["Term", ...] = ()
    is_variable: bool = False

    def ground(self) -> bool:
        if self.is_variable:
            return False
        return all(a.ground() for a in self.args)

    def variables(self) -> FrozenSet[str]:
        if self.is_variable:
            return frozenset({self.name})
        vs: Set[str] = set()
        for a in self.args:
            vs |= a.variables()
        return frozenset(vs)

    def __str__(self) -> str:
        if not self.args:
            return self.name
        inner = ", ".join(str(a) for a in self.args)
        return f"{self.name}({inner})"


@dataclass(frozen=True)
class Literal:
    """A predicate applied to terms, possibly negated."""

    predicate: str
    terms: Tuple[Term, ...]
    negated: bool = False

    @property
    def arity(self) -> int:
        return len(self.terms)

    def complement(self) -> "Literal":
        return Literal(self.predicate, self.terms, not self.negated)

    def ground(self) -> bool:
        return all(t.ground() for t in self.terms)

    def variables(self) -> FrozenSet[str]:
        vs: Set[str] = set()
        for t in self.terms:
            vs |= t.variables()
        return frozenset(vs)

    def signature(self) -> Tuple[str, int, bool]:
        return (self.predicate, self.arity, self.negated)

    def __str__(self) -> str:
        prefix = "¬" if self.negated else ""
        inner = ", ".join(str(t) for t in self.terms)
        return f"{prefix}{self.predicate}({inner})"


@dataclass
class Rule:
    """An inference rule: head :- body (if body then head).

    ``confidence`` in [0,1] attenuates derivations.
    ``source`` tracks where the rule came from (NL extraction, manual, etc.).
    """

    head: Literal
    body: Tuple[Literal, ...]
    confidence: float = 1.0
    source: str = ""
    rule_id: str = ""

    def __post_init__(self) -> None:
        if not self.rule_id:
            h = hashlib.sha256(
                f"{self.head}:-{','.join(str(b) for b in self.body)}".encode()
            ).hexdigest()[:12]
            self.rule_id = f"rule-{h}"

    def __str__(self) -> str:
        body_s = ", ".join(str(b) for b in self.body)
        return f"{self.head} :- {body_s}" if self.body else str(self.head)


@dataclass
class Fact:
    """A ground literal with provenance."""

    literal: Literal
    confidence: float = 1.0
    source: str = ""
    derived_from: Tuple[str, ...] = ()
    fact_id: str = ""
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not self.fact_id:
            h = hashlib.sha256(str(self.literal).encode()).hexdigest()[:12]
            self.fact_id = f"fact-{h}"

    def __str__(self) -> str:
        conf = f" [{self.confidence:.2f}]" if self.confidence < 1.0 else ""
        return f"{self.literal}{conf}"


# ── Proof & Result Data ─────────────────────────────────────────────────────


@dataclass
class ProofStep:
    """One node in a proof tree."""

    goal: Literal
    rule_used: Optional[Rule] = None
    fact_used: Optional[Fact] = None
    substitution: Dict[str, Term] = field(default_factory=dict)
    subproofs: List["ProofStep"] = field(default_factory=list)

    def depth(self) -> int:
        if not self.subproofs:
            return 0
        return 1 + max(sp.depth() for sp in self.subproofs)


@dataclass
class ProofResult:
    """Outcome of a backward-chaining proof attempt."""

    proved: bool
    goal: Literal
    proof_tree: Optional[ProofStep] = None
    substitution: Dict[str, Term] = field(default_factory=dict)
    confidence: float = 0.0
    depth: int = 0


@dataclass
class Contradiction:
    """A detected inconsistency between two facts."""

    fact_a: Fact
    fact_b: Fact
    explanation: str = ""

    def __str__(self) -> str:
        return self.explanation or f"Contradiction: {self.fact_a} vs {self.fact_b}"


@dataclass
class LogicResult:
    """Full result of a high-level query against the engine."""

    answered: bool
    answer: str
    proof: Optional[ProofResult] = None
    derived_facts: List[Fact] = field(default_factory=list)
    contradictions: List[Contradiction] = field(default_factory=list)
    confidence: float = 0.0
    reasoning_trace: str = ""


# ── Unification Engine ──────────────────────────────────────────────────────


class UnificationEngine:
    """Robinson's unification with occurs check.

    Operates on ``Term`` objects and returns substitutions as
    ``Dict[str, Term]`` mapping variable names to their bindings.
    """

    def unify(
        self, x: Term, y: Term, subst: Optional[Dict[str, Term]] = None
    ) -> Optional[Dict[str, Term]]:
        if subst is None:
            subst = {}

        x = self._walk(x, subst)
        y = self._walk(y, subst)

        if x == y:
            return subst

        if x.is_variable:
            return self._unify_var(x, y, subst)
        if y.is_variable:
            return self._unify_var(y, x, subst)

        if x.name != y.name or len(x.args) != len(y.args):
            return None

        for ax, ay in zip(x.args, y.args):
            subst_or_none = self.unify(ax, ay, subst)
            if subst_or_none is None:
                return None
            subst = subst_or_none

        return subst

    def unify_literals(
        self, l1: Literal, l2: Literal, subst: Optional[Dict[str, Term]] = None
    ) -> Optional[Dict[str, Term]]:
        if l1.predicate != l2.predicate or l1.arity != l2.arity:
            return None
        if l1.negated != l2.negated:
            return None
        if subst is None:
            subst = {}
        for t1, t2 in zip(l1.terms, l2.terms):
            subst_or_none = self.unify(t1, t2, subst)
            if subst_or_none is None:
                return None
            subst = subst_or_none
        return subst

    def apply_substitution(self, term: Term, subst: Dict[str, Term]) -> Term:
        term = self._walk(term, subst)
        if term.is_variable:
            return term
        if not term.args:
            return term
        new_args = tuple(self.apply_substitution(a, subst) for a in term.args)
        return Term(term.name, new_args, False)

    def apply_substitution_literal(
        self, lit: Literal, subst: Dict[str, Term]
    ) -> Literal:
        new_terms = tuple(self.apply_substitution(t, subst) for t in lit.terms)
        return Literal(lit.predicate, new_terms, lit.negated)

    def occurs_check(self, var: Term, term: Term, subst: Dict[str, Term]) -> bool:
        """Return True if *var* occurs inside *term* (infinite-type guard)."""
        term = self._walk(term, subst)
        if var == term:
            return True
        if term.is_variable:
            return False
        return any(self.occurs_check(var, a, subst) for a in term.args)

    # -- internal helpers --

    def _walk(self, term: Term, subst: Dict[str, Term]) -> Term:
        """Chase variable bindings to their ultimate value."""
        while term.is_variable and term.name in subst:
            term = subst[term.name]
        return term

    def _unify_var(
        self, var: Term, term: Term, subst: Dict[str, Term]
    ) -> Optional[Dict[str, Term]]:
        if self.occurs_check(var, term, subst):
            return None
        new_subst = dict(subst)
        new_subst[var.name] = term
        return new_subst


# ── Forward Chaining ────────────────────────────────────────────────────────


class ForwardChainer:
    """Data-driven inference: apply rules to known facts to derive new facts.

    Runs to a fixpoint (no new facts produced) or until ``max_iterations``.
    Every derived fact records its provenance chain.
    """

    def __init__(self) -> None:
        self._facts: Dict[str, List[Fact]] = {}
        self._fact_set: Set[str] = set()
        self._rules: List[Rule] = []
        self._unifier = UnificationEngine()
        self._derived: List[Fact] = []
        self._max_depth = 50

    @property
    def all_facts(self) -> List[Fact]:
        out: List[Fact] = []
        for bucket in self._facts.values():
            out.extend(bucket)
        return out

    @property
    def rules(self) -> List[Rule]:
        return list(self._rules)

    def add_fact(self, fact: Fact) -> bool:
        key = str(fact.literal)
        if key in self._fact_set:
            return False
        self._fact_set.add(key)
        self._facts.setdefault(fact.literal.predicate, []).append(fact)
        return True

    def add_rule(self, rule: Rule) -> None:
        self._rules.append(rule)

    def lookup(self, predicate: str, negated: bool = False) -> List[Fact]:
        return [
            f
            for f in self._facts.get(predicate, [])
            if f.literal.negated == negated
        ]

    def chain(self, max_iterations: int = 50) -> List[Fact]:
        """Run forward chaining until fixpoint or budget exhaustion."""
        all_new: List[Fact] = []
        for iteration in range(max_iterations):
            new_this_round: List[Fact] = []
            for rule in self._rules:
                substitutions = self._match_body(rule.body, {}, 0)
                for subst in substitutions:
                    derived_lit = self._unifier.apply_substitution_literal(
                        rule.head, subst
                    )
                    if not derived_lit.ground():
                        continue

                    body_confidences = []
                    provenance_ids: List[str] = [rule.rule_id]
                    for bl in rule.body:
                        bound_bl = self._unifier.apply_substitution_literal(bl, subst)
                        matched = self._find_matching_fact(bound_bl)
                        if matched:
                            body_confidences.append(matched.confidence)
                            provenance_ids.append(matched.fact_id)

                    conf = min(body_confidences, default=1.0) * rule.confidence

                    new_fact = Fact(
                        literal=derived_lit,
                        confidence=conf,
                        source=f"derived:forward:{rule.rule_id}",
                        derived_from=tuple(provenance_ids),
                    )
                    if self.add_fact(new_fact):
                        new_this_round.append(new_fact)
                        self._derived.append(new_fact)

            all_new.extend(new_this_round)
            if not new_this_round:
                logger.debug("Forward chaining fixpoint at iteration %d", iteration)
                break
        return all_new

    def _match_body(
        self,
        body: Tuple[Literal, ...],
        subst: Dict[str, Term],
        depth: int,
    ) -> List[Dict[str, Term]]:
        """Recursively match each body literal against the fact base.

        Returns every complete substitution that satisfies the entire body.
        """
        if depth > self._max_depth:
            return []
        if not body:
            return [subst]

        first, rest = body[0], body[1:]
        results: List[Dict[str, Term]] = []
        bound_first = self._unifier.apply_substitution_literal(first, subst)

        for fact in self._facts.get(first.predicate, []):
            if fact.literal.negated != first.negated:
                continue
            unified = self._unifier.unify_literals(
                bound_first, fact.literal, dict(subst)
            )
            if unified is not None:
                sub_results = self._match_body(rest, unified, depth + 1)
                results.extend(sub_results)

        return results

    def _find_matching_fact(self, lit: Literal) -> Optional[Fact]:
        for f in self._facts.get(lit.predicate, []):
            if f.literal == lit:
                return f
        return None


# ── Backward Chaining ───────────────────────────────────────────────────────


class BackwardChainer:
    """Goal-directed proof search using SLD resolution.

    Attempts to prove a query by unifying it with known facts, then with
    rule heads and recursively proving each body literal.  Depth-limited
    to prevent infinite recursion on cyclic rule sets.
    """

    def __init__(self, forward: ForwardChainer) -> None:
        self._forward = forward
        self._unifier = UnificationEngine()
        self._visited: Set[str] = set()

    def prove(
        self, goal: Literal, max_depth: int = 50
    ) -> Optional[ProofResult]:
        self._visited = set()
        step = self._prove_goal(goal, {}, max_depth, 0)
        if step is None:
            return ProofResult(proved=False, goal=goal)
        conf = self._compute_confidence(step)
        return ProofResult(
            proved=True,
            goal=goal,
            proof_tree=step,
            substitution=step.substitution,
            confidence=conf,
            depth=step.depth(),
        )

    def prove_all(
        self,
        goals: List[Literal],
        subst: Optional[Dict[str, Term]] = None,
        max_depth: int = 50,
    ) -> List[ProofResult]:
        results: List[ProofResult] = []
        current_subst = subst if subst is not None else {}
        for g in goals:
            bound_g = self._unifier.apply_substitution_literal(g, current_subst)
            pr = self.prove(bound_g, max_depth)
            results.append(pr)
            if pr.proved and pr.substitution:
                current_subst = {**current_subst, **pr.substitution}
        return results

    def _prove_goal(
        self,
        goal: Literal,
        subst: Dict[str, Term],
        max_depth: int,
        depth: int,
    ) -> Optional[ProofStep]:
        if depth > max_depth:
            return None

        goal_key = f"{goal}@{depth}"
        if goal_key in self._visited:
            return None
        self._visited.add(goal_key)

        bound_goal = self._unifier.apply_substitution_literal(goal, subst)

        for fact in self._forward.lookup(bound_goal.predicate, bound_goal.negated):
            unified = self._unifier.unify_literals(
                bound_goal, fact.literal, dict(subst)
            )
            if unified is not None:
                return ProofStep(
                    goal=bound_goal,
                    fact_used=fact,
                    substitution=unified,
                )

        for rule in self._forward.rules:
            if rule.head.predicate != bound_goal.predicate:
                continue
            if rule.head.negated != bound_goal.negated:
                continue

            renamed_rule = self._rename_variables(rule, depth)
            unified = self._unifier.unify_literals(
                bound_goal, renamed_rule.head, dict(subst)
            )
            if unified is None:
                continue

            subproofs: List[ProofStep] = []
            current = unified
            failed = False
            for body_lit in renamed_rule.body:
                sp = self._prove_goal(body_lit, current, max_depth, depth + 1)
                if sp is None:
                    failed = True
                    break
                subproofs.append(sp)
                current = {**current, **sp.substitution}

            if not failed:
                return ProofStep(
                    goal=bound_goal,
                    rule_used=rule,
                    substitution=current,
                    subproofs=subproofs,
                )

        self._visited.discard(goal_key)
        return None

    def _rename_variables(self, rule: Rule, depth: int) -> Rule:
        """Alpha-rename rule variables to avoid capture between proof depths."""
        suffix = f"_d{depth}_{id(rule) % 10000}"
        mapping: Dict[str, Term] = {}

        def _rename_term(t: Term) -> Term:
            if t.is_variable:
                new_name = t.name + suffix
                new_t = Term(new_name, (), True)
                mapping[t.name] = new_t
                return new_t
            if t.args:
                return Term(t.name, tuple(_rename_term(a) for a in t.args), False)
            return t

        def _rename_lit(lit: Literal) -> Literal:
            return Literal(
                lit.predicate,
                tuple(_rename_term(t) for t in lit.terms),
                lit.negated,
            )

        new_head = _rename_lit(rule.head)
        new_body = tuple(_rename_lit(b) for b in rule.body)
        return Rule(new_head, new_body, rule.confidence, rule.source, rule.rule_id)

    @staticmethod
    def _compute_confidence(step: ProofStep) -> float:
        if step.fact_used:
            return step.fact_used.confidence
        if step.rule_used:
            sub_confs = [
                BackwardChainer._compute_confidence(sp) for sp in step.subproofs
            ]
            body_min = min(sub_confs) if sub_confs else 1.0
            return body_min * step.rule_used.confidence
        return 0.0


# ── Contradiction Detection ─────────────────────────────────────────────────


class ContradictionDetector:
    """Detect inconsistencies in the knowledge base.

    A fact ``P(a, b)`` contradicts ``¬P(a, b)`` when both are present.
    Optionally runs forward chaining first to surface derived contradictions.
    """

    def __init__(self) -> None:
        self._unifier = UnificationEngine()

    def check(self, facts: List[Fact]) -> List[Contradiction]:
        by_pred: Dict[str, List[Fact]] = {}
        for f in facts:
            by_pred.setdefault(f.literal.predicate, []).append(f)

        contradictions: List[Contradiction] = []
        seen: Set[str] = set()

        for pred, bucket in by_pred.items():
            positives = [f for f in bucket if not f.literal.negated]
            negatives = [f for f in bucket if f.literal.negated]

            for pos in positives:
                for neg in negatives:
                    if pos.literal.arity != neg.literal.arity:
                        continue
                    unified = self._unifier.unify_literals(
                        pos.literal, neg.literal.complement()
                    )
                    if unified is not None:
                        pair_key = _pair_key(pos.fact_id, neg.fact_id)
                        if pair_key in seen:
                            continue
                        seen.add(pair_key)
                        contradictions.append(
                            Contradiction(
                                fact_a=pos,
                                fact_b=neg,
                                explanation=(
                                    f"{pos.literal} contradicts {neg.literal}: "
                                    f"positive and negative forms unify under "
                                    f"{_fmt_subst(unified)}"
                                ),
                            )
                        )

        not_preds = [p for p in by_pred if p.startswith("not_")]
        for not_pred in not_preds:
            base_pred = not_pred[4:]
            if base_pred not in by_pred:
                continue
            for neg_f in by_pred[not_pred]:
                for pos_f in by_pred[base_pred]:
                    if pos_f.literal.negated:
                        continue
                    if neg_f.literal.arity != pos_f.literal.arity:
                        continue
                    terms_match = all(
                        str(a) == str(b)
                        for a, b in zip(neg_f.literal.terms, pos_f.literal.terms)
                    )
                    if terms_match:
                        pair_key = _pair_key(neg_f.fact_id, pos_f.fact_id)
                        if pair_key in seen:
                            continue
                        seen.add(pair_key)
                        contradictions.append(
                            Contradiction(
                                fact_a=pos_f,
                                fact_b=neg_f,
                                explanation=(
                                    f"{pos_f.literal} contradicts "
                                    f"{neg_f.literal}: {base_pred} vs "
                                    f"not_{base_pred} with same arguments"
                                ),
                            )
                        )

        is_a_facts = by_pred.get("is_a", [])
        if is_a_facts:
            is_a_pos = [f for f in is_a_facts if not f.literal.negated]
            is_not_facts = by_pred.get("is_not", [])
            if is_not_facts:
                for pos in is_a_pos:
                    for neg in is_not_facts:
                        if pos.literal.arity != neg.literal.arity:
                            continue
                        terms_match = all(
                            str(a) == str(b)
                            for a, b in zip(pos.literal.terms, neg.literal.terms)
                        )
                        if terms_match:
                            pair_key = _pair_key(pos.fact_id, neg.fact_id)
                            if pair_key in seen:
                                continue
                            seen.add(pair_key)
                            contradictions.append(
                                Contradiction(
                                    fact_a=pos,
                                    fact_b=neg,
                                    explanation=(
                                        f"{pos.literal} contradicts "
                                        f"{neg.literal}: is_a vs is_not"
                                    ),
                                )
                            )

        return contradictions

    def check_with_rules(
        self, facts: List[Fact], rules: List[Rule]
    ) -> List[Contradiction]:
        fc = ForwardChainer()
        for f in facts:
            fc.add_fact(f)
        for r in rules:
            fc.add_rule(r)
        fc.chain(max_iterations=20)
        return self.check(fc.all_facts)


# ── Natural Language → Logic ────────────────────────────────────────────────


class NLToLogic:
    """Convert natural language statements to logical form.

    Pattern-based extraction — not a full NLU system, but handles the
    common structures that appear in everyday reasoning and conversation.
    """

    PATTERNS: List[Tuple[str, str]] = [
        (r"^if\s+(.+?)\s*,?\s*then\s+(.+)$", "implies"),
        (r"^all\s+(.+?)\s+(?:are|is)\s+(?:a |an |the )?(.+)$", "all_are"),
        (r"^every\s+(.+?)\s+(?:are|is)\s+(?:a |an |the )?(.+)$", "all_are"),
        (r"^any\s+(.+?)\s+(?:are|is)\s+(?:a |an |the )?(.+)$", "all_are"),
        (r"^no\s+(.+?)\s+(?:are|is)\s+(?:a |an |the )?(.+)$", "none_are"),
        (r"^(.+?)\s+(?:is not|are not|isn't|aren't)\s+(?:a |an |the )?(.+)$", "is_not"),
        (r"^(.+?)\s+(?:can|could|may|might)\s+(.+)$", "can_do"),
        (r"^(.+?)\s+(?:is|are)\s+(?:a |an |the )?(.+)$", "is_a"),
        (r"^(.+?)\s+(?:causes?|caused)\s+(.+)$", "causes"),
        (r"^(.+?)\s+(?:has|have|had)\s+(?:a |an |the )?(.+)$", "has_property"),
        (r"^(.+?)\s+(?:leads?\s+to|results?\s+in)\s+(.+)$", "leads_to"),
        (r"^(.+?)\s+(?:requires?|needs?)\s+(?:a |an |the )?(.+)$", "requires"),
        (r"^(.+?)\s+(?:prevents?|blocks?)\s+(.+)$", "prevents"),
        (r"^(.+?)\s+(?:increases?|raises?)\s+(.+)$", "increases"),
        (r"^(.+?)\s+(?:decreases?|reduces?|lowers?)\s+(.+)$", "decreases"),
    ]

    _SENTENCE_SPLIT = re.compile(r"[.;!\n]+")

    def extract(self, text: str, source: str = "") -> List[Union[Fact, Rule]]:
        results: List[Union[Fact, Rule]] = []
        sentences = [s.strip() for s in self._SENTENCE_SPLIT.split(text) if s.strip()]

        for sentence in sentences:
            sentence_lower = sentence.lower().rstrip(".")
            matched = False

            for pattern, kind in self.PATTERNS:
                m = re.match(pattern, sentence_lower, re.IGNORECASE)
                if not m:
                    continue
                matched = True
                subj = _normalise_term(m.group(1))
                obj = _normalise_term(m.group(2))

                if kind == "implies":
                    body_items = self._extract_conjunction(subj)
                    head_items = self._extract_conjunction(obj)
                    for head_s in head_items:
                        head_lit = _make_literal("holds", head_s)
                        body_lits = tuple(_make_literal("holds", b) for b in body_items)
                        results.append(
                            Rule(
                                head=head_lit,
                                body=body_lits,
                                confidence=0.9,
                                source=source or "nl_extraction",
                            )
                        )
                elif kind == "is_not":
                    obj_s = _singularise(obj)
                    lit = Literal("is_a", (_const(subj), _const(obj_s)), negated=True)
                    results.append(
                        Fact(literal=lit, confidence=0.9, source=source or "nl_extraction")
                    )
                elif kind == "none_are":
                    subj_s = _singularise(subj)
                    obj_s = _singularise(obj)
                    results.append(
                        Rule(
                            head=Literal("is_a", (_var("X"), _const(obj_s)), negated=True),
                            body=(Literal("is_a", (_var("X"), _const(subj_s))),),
                            confidence=0.9,
                            source=source or "nl_extraction",
                        )
                    )
                elif kind == "all_are":
                    subj_s = _singularise(subj)
                    obj_s = _singularise(obj)
                    results.append(
                        Rule(
                            head=Literal("is_a", (_var("X"), _const(obj_s))),
                            body=(Literal("is_a", (_var("X"), _const(subj_s))),),
                            confidence=0.9,
                            source=source or "nl_extraction",
                        )
                    )
                elif kind == "is_a":
                    obj_s = _singularise(obj)
                    lit = Literal("is_a", (_const(subj), _const(obj_s)))
                    results.append(
                        Fact(literal=lit, confidence=0.9, source=source or "nl_extraction")
                    )
                else:
                    predicate = kind
                    lit = Literal(predicate, (_const(subj), _const(obj)))
                    results.append(
                        Fact(literal=lit, confidence=0.9, source=source or "nl_extraction")
                    )
                break

            if not matched and sentence_lower:
                prop = _normalise_term(sentence_lower)
                if prop:
                    lit = Literal("holds", (_const(prop),))
                    results.append(
                        Fact(literal=lit, confidence=0.85, source=source or "nl_extraction")
                    )

        return results

    def extract_from_conversation(
        self, history: List[Dict[str, Any]], source: str = "conversation"
    ) -> List[Union[Fact, Rule]]:
        items: List[Union[Fact, Rule]] = []
        for msg in history:
            content = msg.get("content", "")
            if not isinstance(content, str) or not content.strip():
                continue
            role = msg.get("role", "user")
            items.extend(self.extract(content, source=f"{source}:{role}"))
        return items

    @staticmethod
    def _extract_conjunction(text: str) -> List[str]:
        parts = re.split(r"\s+and\s+", text)
        return [p.strip() for p in parts if p.strip()]


# ── Main Logic Engine ───────────────────────────────────────────────────────


class LogicEngine:
    """Unified logic and inference engine for NRS.

    Wraps forward/backward chaining, contradiction detection, and
    NL extraction behind a single query-oriented API.
    """

    def __init__(self) -> None:
        self._forward = ForwardChainer()
        self._backward = BackwardChainer(self._forward)
        self._contradictions = ContradictionDetector()
        self._nl = NLToLogic()
        self._proof_count = 0
        self._derivation_count = 0
        self._query_count = 0
        self._start_time = time.time()
        self._is_a_index: Dict[str, Set[str]] = {}
        self._is_pred_index: Dict[str, Set[str]] = {}
        self._is_pred_rule_index: Dict[str, Set[str]] = {}
        self._seed_common_sense()

    def _seed_common_sense(self) -> None:
        """Seed fundamental logical axioms and common-sense rules."""
        X = Variable("X")
        Y = Variable("Y")
        Z = Variable("Z")

        # Transitivity: if X is_a Y and Y is_a Z, then X is_a Z
        self.add_rule(Rule(
            head=Literal("is_a", (X, Z)),
            body=(Literal("is_a", (X, Y)), Literal("is_a", (Y, Z))),
            confidence=0.95, source="axiom"))

        # Symmetry of similarity
        self.add_rule(Rule(
            head=Literal("similar", (Y, X)),
            body=(Literal("similar", (X, Y)),),
            confidence=0.95, source="axiom"))

        # Part-whole transitivity
        self.add_rule(Rule(
            head=Literal("part_of", (X, Z)),
            body=(Literal("part_of", (X, Y)), Literal("part_of", (Y, Z))),
            confidence=0.9, source="axiom"))

        # Cause-effect chain
        self.add_rule(Rule(
            head=Literal("causes", (X, Z)),
            body=(Literal("causes", (X, Y)), Literal("causes", (Y, Z))),
            confidence=0.75, source="axiom"))

        # Contrapositive: if A→B then ¬B→¬A
        self.add_rule(Rule(
            head=Literal("not_A", (X,)),
            body=(Literal("implies", (Constant("A"), Constant("B"))),
                  Literal("not_B", (X,))),
            confidence=0.95, source="axiom"))

        categories = {
            "mammal": ["animal"], "bird": ["animal"], "fish": ["animal"],
            "reptile": ["animal"], "insect": ["animal"],
            "dog": ["mammal"], "cat": ["mammal"], "whale": ["mammal"],
            "eagle": ["bird"], "penguin": ["bird"],
            "planet": ["celestial_body"], "star": ["celestial_body"],
            "electron": ["particle"], "proton": ["particle"],
        }
        for child, parents in categories.items():
            for parent in parents:
                fact = Fact(
                    literal=Literal("is_a", (Constant(child), Constant(parent))),
                    confidence=0.99, source="common_sense")
                self._forward.add_fact(fact)
                self._index_is_a_fact(fact)

    # -- knowledge ingestion ---

    def add_fact(self, fact: Fact) -> bool:
        added = self._forward.add_fact(fact)
        if added:
            self._index_is_a_fact(fact)
            self._index_is_pred_fact(fact)
        return added

    def _index_is_a_fact(self, fact: Fact) -> None:
        """Maintain a fast subject->object index for is_a facts."""
        lit = fact.literal
        if lit.negated:
            return
        if lit.predicate == "is_a" and len(lit.terms) == 2:
            subj_t, obj_t = lit.terms
            if not subj_t.is_variable and not obj_t.is_variable:
                self._is_a_index.setdefault(subj_t.name, set()).add(obj_t.name)

    def _index_is_pred_fact(self, fact: Fact) -> None:
        """Index facts like is_mammal(dog) for fast chain lookup."""
        lit = fact.literal
        if lit.negated or not lit.predicate.startswith("is_") or lit.predicate == "is_a":
            return
        if len(lit.terms) == 1 and not lit.terms[0].is_variable:
            category = lit.predicate[3:]
            subject = lit.terms[0].name
            self._is_pred_index.setdefault(subject, set()).add(category)

    def _index_is_pred_rule(self, rule: Rule) -> None:
        """Index rules like is_animal(X) :- is_mammal(X) for chain lookup."""
        h = rule.head
        if not h.predicate.startswith("is_") or h.predicate == "is_a":
            return
        if len(h.terms) == 1 and h.terms[0].is_variable:
            for bl in rule.body:
                if bl.predicate.startswith("is_") and bl.predicate != "is_a":
                    child_cat = bl.predicate[3:]
                    parent_cat = h.predicate[3:]
                    self._is_pred_rule_index.setdefault(child_cat, set()).add(parent_cat)

    def _check_is_a_chain(self, subject: str, target: str, max_depth: int = 15) -> bool:
        """BFS over is_a, is_X predicate, and is_X rule indexes.

        Automatically tries singular forms of subject and target to handle
        plural/singular mismatches (e.g. 'dogs' vs 'dog').
        """
        targets = {target, _singularise(target)}
        seeds = list({subject, _singularise(subject)})
        visited: Set[str] = set()
        queue = seeds
        for _ in range(max_depth):
            next_queue: List[str] = []
            for s in queue:
                if s in visited:
                    continue
                visited.add(s)
                parents = self._is_a_index.get(s, set())
                if parents & targets:
                    return True
                next_queue.extend(parents - visited)
                pred_parents = self._is_pred_index.get(s, set())
                if pred_parents & targets:
                    return True
                next_queue.extend(pred_parents - visited)
                rule_parents = self._is_pred_rule_index.get(s, set())
                if rule_parents & targets:
                    return True
                next_queue.extend(rule_parents - visited)
            queue = next_queue
            if not queue:
                break
        return False

    def add_rule(self, rule: Rule) -> None:
        self._forward.add_rule(rule)
        self._index_is_pred_rule(rule)

    def ingest_text(self, text: str, source: str = "") -> Dict[str, int]:
        items = self._nl.extract(text, source)
        counts = self._ingest_items(items)

        # ── Extended NL pattern extraction ──────────────────────────────

        # "All X are Y" → ∀x: X(x) → Y(x)
        for m in re.finditer(
            r'[Aa]ll\s+([\w\s]+?)\s+(?:are|is)\s+([\w\s]+?)(?:\.|$)',
            text,
        ):
            subj = m.group(1).strip().lower().replace(" ", "_")
            pred = m.group(2).strip().lower().replace(" ", "_")
            self.add_rule(Rule(
                head=Literal(pred, (Variable("X"),)),
                body=(Literal(subj, (Variable("X"),)),),
                confidence=0.85, source=source or "nl_extended"))
            counts["rules_added"] = counts.get("rules_added", 0) + 1

        # "X causes Y" / "X leads to Y" / "X results in Y"
        for m in re.finditer(
            r'([\w\s]+?)\s+(?:causes?|leads?\s+to|results?\s+in)\s+([\w\s]+?)(?:\.|$)',
            text,
            re.I,
        ):
            cause = m.group(1).strip().lower().replace(" ", "_")
            effect = m.group(2).strip().lower().replace(" ", "_")
            self.add_rule(Rule(
                head=Literal(effect, (Variable("X"),)),
                body=(Literal(cause, (Variable("X"),)),),
                confidence=0.7, source=source or "nl_extended"))
            counts["rules_added"] = counts.get("rules_added", 0) + 1

        # "If X then Y"
        for m in re.finditer(r'[Ii]f\s+(.+?)\s+then\s+(.+?)(?:\.|$)', text):
            antecedent, consequent = m.group(1).strip(), m.group(2).strip()
            ant_words = [w.lower() for w in antecedent.split() if len(w) > 2]
            con_words = [w.lower() for w in consequent.split() if len(w) > 2]
            if ant_words and con_words:
                self.add_rule(Rule(
                    head=Literal(con_words[0], (Variable("X"),)),
                    body=(Literal(ant_words[0], (Variable("X"),)),),
                    confidence=0.65, source=source or "nl_extended"))
                counts["rules_added"] = counts.get("rules_added", 0) + 1

        for m in re.finditer(r'(\w+)\s+(?:is\s+not|cannot|can\'t|doesn\'t|isn\'t)\s+(\w+)', text, re.I):
            subj, pred = m.group(1).lower(), m.group(2).lower()
            self.add_fact(Fact(
                literal=Literal(f"not_{pred}", (Constant(subj),)),
                confidence=0.8, source=source or "nl_extended"))
            counts["facts_added"] = counts.get("facts_added", 0) + 1

        return counts

    def ingest_conversation(
        self, history: List[Dict[str, Any]]
    ) -> Dict[str, int]:
        items = self._nl.extract_from_conversation(history)
        return self._ingest_items(items)

    def _ingest_items(self, items: List[Union[Fact, Rule]]) -> Dict[str, int]:
        facts_added = 0
        rules_added = 0
        for item in items:
            if isinstance(item, Fact):
                if self.add_fact(item):
                    facts_added += 1
            elif isinstance(item, Rule):
                self.add_rule(item)
                rules_added += 1
        return {"facts_added": facts_added, "rules_added": rules_added}

    # -- inference ---

    def derive_new_knowledge(self, max_iterations: int = 50) -> List[Fact]:
        new = self._forward.chain(max_iterations)
        self._derivation_count += len(new)
        for fact in new:
            self._index_is_a_fact(fact)
            self._index_is_pred_fact(fact)
        return new

    def query(self, question: str) -> LogicResult:
        """Answer a question using backward chaining only.

        Forward chaining must be called *before* query (the runner does
        this).  query() never triggers derive_new_knowledge — it only
        searches the existing KB via backward chaining plus a fast BFS
        shortcut for transitive is_a chains.
        """
        self._query_count += 1

        goals = self._parse_question(question)
        if not goals:
            return LogicResult(
                answered=False,
                answer="Could not parse question into logical form.",
                reasoning_trace=f"Input: {question!r} -> no parseable goals",
            )

        trace_parts: List[str] = [f"Parsed goals: {[str(g) for g in goals]}"]

        for goal in goals:
            if (
                not goal.negated
                and goal.predicate == "is_a"
                and len(goal.terms) == 2
                and not goal.terms[0].is_variable
                and not goal.terms[1].is_variable
            ):
                subj_name = goal.terms[0].name
                target_name = goal.terms[1].name
                if self._check_is_a_chain(subj_name, target_name):
                    self._proof_count += 1
                    trace_parts.append(
                        f"Proved {goal} via is_a chain (BFS shortcut)"
                    )
                    return LogicResult(
                        answered=True,
                        answer=f"{subj_name} is_a {target_name} (transitive chain)",
                        confidence=0.9,
                        reasoning_trace="\n".join(trace_parts),
                    )

            if (
                not goal.negated
                and goal.predicate.startswith("is_")
                and goal.predicate != "is_a"
                and len(goal.terms) == 1
                and not goal.terms[0].is_variable
            ):
                subj = goal.terms[0].name
                target_cat = goal.predicate[3:]
                if self._check_is_a_chain(subj, target_cat):
                    self._proof_count += 1
                    trace_parts.append(
                        f"Proved {goal} via is_pred chain (BFS shortcut)"
                    )
                    return LogicResult(
                        answered=True,
                        answer=f"{subj} is {target_cat} (transitive chain)",
                        confidence=0.9,
                        reasoning_trace="\n".join(trace_parts),
                    )

            hit = self._quick_fact_lookup(goal)
            if hit is not None:
                self._proof_count += 1
                trace_parts.append(f"Proved {goal} via direct fact lookup")
                return LogicResult(
                    answered=True,
                    answer=f"{goal} is a known fact (confidence {hit.confidence:.2f})",
                    confidence=hit.confidence,
                    reasoning_trace="\n".join(trace_parts),
                )

            bfs_covered = (
                (goal.predicate == "is_a" and len(goal.terms) == 2
                 and not goal.terms[0].is_variable and not goal.terms[1].is_variable)
                or (goal.predicate.startswith("is_") and goal.predicate != "is_a"
                    and len(goal.terms) == 1 and not goal.terms[0].is_variable)
            )
            if bfs_covered:
                trace_parts.append(f"BFS already checked {goal} — skip backward chaining")
                continue

            result = self._backward.prove(goal, max_depth=15)
            if result.proved:
                self._proof_count += 1
                explanation = self._explain_proof(result)
                trace_parts.append(
                    f"Proved {goal} via backward chaining (depth {result.depth})"
                )
                return LogicResult(
                    answered=True,
                    answer=explanation,
                    proof=result,
                    confidence=result.confidence,
                    reasoning_trace="\n".join(trace_parts),
                )

        trace_parts.append("Could not prove any candidate goal")
        return LogicResult(
            answered=False,
            answer="Unable to prove the statement from known facts and rules.",
            reasoning_trace="\n".join(trace_parts),
        )

    def _quick_fact_lookup(self, goal: Literal) -> Optional[Fact]:
        """O(n) scan of the predicate bucket for an exact ground match."""
        if goal.terms and any(t.is_variable for t in goal.terms):
            return None
        for fact in self._forward.lookup(goal.predicate, goal.negated):
            if fact.literal == goal:
                return fact
        return None

    # -- consistency ---

    def check_consistency(self) -> List[Contradiction]:
        return self._contradictions.check(self._forward.all_facts)

    def check_consistency_deep(self) -> List[Contradiction]:
        return self._contradictions.check_with_rules(
            self._forward.all_facts, self._forward.rules
        )

    # -- explanation ---

    def explain_proof(self, proof: ProofResult) -> str:
        if proof.proof_tree is None:
            return "No proof tree available."
        return self._explain_proof(proof)

    def _explain_proof(self, proof: ProofResult) -> str:
        if proof.proof_tree is None:
            return f"Goal {proof.goal} has no proof tree."
        lines: List[str] = []
        self._explain_step(proof.proof_tree, lines, 0)
        return "\n".join(lines)

    def _explain_step(
        self, step: ProofStep, lines: List[str], indent: int
    ) -> None:
        prefix = "  " * indent
        if step.fact_used:
            lines.append(
                f"{prefix}Known fact: {step.fact_used.literal} "
                f"(confidence {step.fact_used.confidence:.2f}, "
                f"source: {step.fact_used.source})"
            )
        elif step.rule_used:
            lines.append(
                f"{prefix}Apply rule: {step.rule_used} "
                f"(confidence {step.rule_used.confidence:.2f})"
            )
            for sp in step.subproofs:
                self._explain_step(sp, lines, indent + 1)
        else:
            lines.append(f"{prefix}Goal: {step.goal}")

    # -- question parsing ---

    def _parse_question(self, question: str) -> List[Literal]:
        q = question.strip().rstrip("?").lower()

        m_all = re.match(r"^are\s+all\s+(.+?)\s+(.+)$", q)
        if m_all:
            subj = _normalise_term(m_all.group(1), singularise=True)
            obj = _normalise_term(m_all.group(2), singularise=True)
            subj_raw = _normalise_term(m_all.group(1))
            obj_raw = _normalise_term(m_all.group(2))
            goals = [
                Literal("is_a", (_const(subj), _const(obj))),
                Literal(f"is_{obj}", (_const(subj),)),
                Literal("is_a", (_var("X"), _const(obj))),
                Literal("all_are", (_const(subj), _const(obj))),
            ]
            if subj_raw != subj:
                goals.append(Literal("is_a", (_const(subj_raw), _const(obj))))
                goals.append(Literal(f"is_{obj}", (_const(subj_raw),)))
            if obj_raw != obj:
                goals.append(Literal("is_a", (_const(subj), _const(obj_raw))))
                goals.append(Literal(f"is_{obj_raw}", (_const(subj),)))
            return goals

        m = re.match(r"^(?:is|are|does|do|can|will|has|have)\s+(.+?)\s+(?:a |an |the )?(.+)$", q)
        if m:
            raw_obj_text = m.group(2).strip()
            subj = _normalise_term(m.group(1), singularise=True)
            subj_raw = _normalise_term(m.group(1))
            obj = _normalise_term(m.group(2), singularise=True)
            obj_raw = _normalise_term(m.group(2))
            goals = [
                Literal("is_a", (_const(subj), _const(obj))),
                Literal(f"is_{obj}", (_const(subj),)),
            ]

            _verb_patterns: Dict[str, str] = {
                r"have|has": "has_property",
                r"conduct|conducts": "conducts",
                r"contain|contains": "contains",
                r"measure|measures": "measures",
                r"cause|causes": "causes",
            }
            for verb_re, pred_name in _verb_patterns.items():
                if re.search(verb_re, q):
                    goals.append(Literal(pred_name, (_const(subj), _const(obj))))

            goals.append(Literal(obj, (_const(subj),)))
            goals.append(Literal(subj, (_const(obj),)))
            goals.append(Literal("holds", (_const(f"{subj}_{obj}"),)))

            verb_m = re.match(
                r"^(have|has|conduct|conducts?|contain|contains?|measure|measures?|"
                r"cause|causes?|lead|do|can|eat|eats?)\s+(.+)$",
                raw_obj_text,
            )
            if verb_m:
                bare_obj = _normalise_term(verb_m.group(2), singularise=True)
                bare_obj_raw = _normalise_term(verb_m.group(2))
                for s in {subj, subj_raw}:
                    for o in {bare_obj, bare_obj_raw}:
                        goals.append(Literal(f"is_{o}", (_const(s),)))
                    goals.append(Literal("is_a", (_const(s), _const(bare_obj))))

            obj_words = raw_obj_text.split()
            if len(obj_words) >= 2:
                last_word = _normalise_term(obj_words[-1], singularise=True)
                last_word_raw = _normalise_term(obj_words[-1])
                for s in {subj, subj_raw}:
                    for o in {last_word, last_word_raw}:
                        goals.append(Literal(f"is_{o}", (_const(s),)))

            if subj_raw != subj:
                goals.append(Literal("is_a", (_const(subj_raw), _const(obj))))
                goals.append(Literal(f"is_{obj}", (_const(subj_raw),)))
            if obj_raw != obj:
                goals.append(Literal(f"is_{obj_raw}", (_const(subj),)))
            return goals

        m = re.match(r"^(?:does|do|can|will)\s+(.+?)\s+(cause|prevent|require|increase|decrease|lead\s+to|has|have)\s+(.+)$", q)
        if m:
            subj = _normalise_term(m.group(1))
            pred = _normalise_pred(m.group(2))
            obj = _normalise_term(m.group(3))
            goals = [
                Literal(pred, (_const(subj), _const(obj))),
                Literal("is_a", (_const(subj), _const(obj))),
                Literal(f"is_{obj}", (_const(subj),)),
                Literal("holds", (_const(f"{subj}_{obj}"),)),
            ]
            return goals

        m = re.match(r"^what\s+(?:does|do|is|are)\s+(.+?)(?:\s+cause| lead to| require)?$", q)
        if m:
            subj = _normalise_term(m.group(1))
            return [Literal("is_a", (_const(subj), _var("What")))]

        items = self._nl.extract(q)
        goals: List[Literal] = []
        for item in items:
            if isinstance(item, Fact):
                goals.append(item.literal)
            elif isinstance(item, Rule):
                goals.append(item.head)
        return goals

    # -- stats ---

    @property
    def stats(self) -> Dict[str, Any]:
        total_facts = len(self._forward.all_facts)
        total_rules = len(self._forward.rules)
        return {
            "total_facts": total_facts,
            "total_rules": total_rules,
            "proofs_completed": self._proof_count,
            "derivations": self._derivation_count,
            "queries": self._query_count,
            "uptime_seconds": round(time.time() - self._start_time, 2),
        }


# ── Module-level Helpers ────────────────────────────────────────────────────


def _const(name: str) -> Term:
    return Term(name.strip(), (), False)


def _var(name: str) -> Term:
    return Term(name.strip(), (), True)


def Variable(name: str) -> Term:
    """Convenience constructor for variable terms (used in rule/fact building)."""
    return Term(name.strip(), (), True)


def Constant(name: str) -> Term:
    """Convenience constructor for constant terms (used in rule/fact building)."""
    return Term(name.strip(), (), False)


def _make_literal(pred: str, text: str, negated: bool = False) -> Literal:
    return Literal(pred, (_const(text),), negated)


def _normalise_term(text: str, singularise: bool = False) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9_\s]", "", text)
    text = re.sub(r"\s+", "_", text).strip("_")
    if singularise:
        text = _singularise(text)
    return text


def _singularise(word: str) -> str:
    """Best-effort English singular form (covers common suffixes)."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ves") and len(word) > 4:
        return word[:-3] + "f"
    if word.endswith("ses") or word.endswith("xes") or word.endswith("zes"):
        return word[:-2]
    if word.endswith("ches") or word.endswith("shes"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _normalise_pred(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", "_", text)
    mapping = {
        "cause": "causes",
        "prevent": "prevents",
        "require": "requires",
        "increase": "increases",
        "decrease": "decreases",
        "lead_to": "leads_to",
        "has": "has",
        "have": "has",
    }
    return mapping.get(text, text)


def _pair_key(a: str, b: str) -> str:
    return f"{min(a, b)}|{max(a, b)}"


def _fmt_subst(subst: Dict[str, Term]) -> str:
    if not subst:
        return "{}"
    parts = [f"{k}={v}" for k, v in subst.items()]
    return "{" + ", ".join(parts) + "}"
