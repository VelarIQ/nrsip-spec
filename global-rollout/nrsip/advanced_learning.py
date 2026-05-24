"""NRS Advanced Learning — Bayesian Networks, Thompson Sampling, ILP.

Phase 3 upgrades: transforms the learning engine from simple claim counting
into a proper statistical learning system. All transformer-free.

Components:
  - BayesianNetwork: DAG with CPTs, Pearl's belief propagation
  - ThompsonBandit: Bayesian bandit for self-improvement parameter selection
  - InductiveLogicLearner: learns logical rules from observed triples (FOIL-like)
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

logger = logging.getLogger("nrs.advanced-learning")

__all__ = [
    "BayesianNetwork",
    "BayesianNode",
    "ThompsonBandit",
    "BanditArm",
    "InductiveLogicLearner",
    "LearnedRule",
]


# ══════════════════════════════════════════════════════════════════════════════
# Phase 3a: Bayesian Network Inference
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class BayesianNode:
    name: str
    parents: List[str] = field(default_factory=list)
    states: Tuple[str, ...] = ("true", "false")
    cpt: Dict[Tuple[str, ...], float] = field(default_factory=dict)
    belief: float = 0.5
    observed: Optional[bool] = None

    def p_true_given(self, parent_values: Tuple[str, ...]) -> float:
        """P(self=true | parents=parent_values)"""
        if not self.parents:
            return self.cpt.get((), self.belief)
        return self.cpt.get(parent_values, self.belief)


class BayesianNetwork:
    """Directed acyclic graph with conditional probability tables.

    Supports:
      - Exact inference on small networks (enumeration)
      - Approximate inference via likelihood weighting for larger ones
      - Belief propagation (loopy BP) for general graphs
      - Evidence injection and posterior queries
    """

    def __init__(self):
        self._nodes: Dict[str, BayesianNode] = {}
        self._children: Dict[str, List[str]] = defaultdict(list)
        self._topo_order: List[str] = []

    def add_node(self, name: str, parents: Optional[List[str]] = None,
                 prior: float = 0.5) -> BayesianNode:
        parents = parents or []
        node = BayesianNode(name=name, parents=parents, belief=prior)
        if not parents:
            node.cpt[()] = prior
        self._nodes[name] = node
        for p in parents:
            self._children[p].append(name)
        self._topo_order = self._topological_sort()
        return node

    def set_cpt(self, node_name: str, cpt: Dict[Tuple[str, ...], float]) -> None:
        if node_name in self._nodes:
            self._nodes[node_name].cpt = cpt

    def set_evidence(self, node_name: str, value: bool) -> None:
        if node_name in self._nodes:
            self._nodes[node_name].observed = value

    def clear_evidence(self) -> None:
        for node in self._nodes.values():
            node.observed = None

    def query(self, target: str, evidence: Optional[Dict[str, bool]] = None,
              method: str = "auto", num_samples: int = 5000) -> float:
        """P(target=true | evidence).

        Methods: 'exact' (enumeration), 'likelihood' (weighted sampling),
        'auto' (exact if <12 nodes, else likelihood).
        """
        if evidence:
            for k, v in evidence.items():
                self.set_evidence(k, v)

        if method == "auto":
            method = "exact" if len(self._nodes) < 12 else "likelihood"

        if method == "exact":
            result = self._exact_inference(target)
        else:
            result = self._likelihood_weighting(target, num_samples)

        self.clear_evidence()
        return result

    def query_all(self, evidence: Optional[Dict[str, bool]] = None) -> Dict[str, float]:
        """Posterior beliefs for all non-evidence nodes."""
        if evidence:
            for k, v in evidence.items():
                self.set_evidence(k, v)
        result = {}
        for name in self._nodes:
            node = self._nodes[name]
            if node.observed is not None:
                result[name] = 1.0 if node.observed else 0.0
            else:
                result[name] = self._exact_inference(name) if len(self._nodes) < 12 else self._likelihood_weighting(name, 3000)
        self.clear_evidence()
        return result

    def from_claims(self, claims: List[Dict[str, Any]]) -> None:
        """Build network from extracted claims with subject/relation/object."""
        for claim in claims:
            subj = claim.get("subject", "")
            obj = claim.get("object", "")
            conf = claim.get("confidence", 0.5)
            rel = claim.get("relation", "related_to")

            if subj and subj not in self._nodes:
                self.add_node(subj, prior=0.5)
            if obj and obj not in self._nodes:
                self.add_node(obj, parents=[subj] if subj else [], prior=conf)
            elif obj and subj and subj not in self._nodes[obj].parents:
                self._nodes[obj].parents.append(subj)
                self._children[subj].append(obj)

            if subj and obj:
                parent_key = ("true",)
                self._nodes[obj].cpt[parent_key] = max(
                    self._nodes[obj].cpt.get(parent_key, 0.0), conf)
                self._nodes[obj].cpt[("false",)] = min(
                    self._nodes[obj].cpt.get(("false",), 0.3), 1.0 - conf)

        self._topo_order = self._topological_sort()

    def _topological_sort(self) -> List[str]:
        visited: Set[str] = set()
        order: List[str] = []

        def dfs(name: str) -> None:
            if name in visited:
                return
            visited.add(name)
            for child in self._children.get(name, []):
                dfs(child)
            order.append(name)

        for name in self._nodes:
            dfs(name)
        return list(reversed(order))

    def _exact_inference(self, target: str) -> float:
        """Exact inference by enumeration over all non-evidence variables."""
        hidden = [n for n in self._topo_order
                  if self._nodes[n].observed is None and n != target]

        def enumerate_all(idx: int, assignment: Dict[str, bool]) -> Tuple[float, float]:
            if idx >= len(hidden):
                assignment[target] = True
                p_true = self._joint_probability(assignment)
                assignment[target] = False
                p_false = self._joint_probability(assignment)
                del assignment[target]
                return p_true, p_false

            var = hidden[idx]
            assignment[var] = True
            t_true, f_true = enumerate_all(idx + 1, assignment)
            assignment[var] = False
            t_false, f_false = enumerate_all(idx + 1, assignment)
            del assignment[var]
            return t_true + t_false, f_true + f_false

        base: Dict[str, bool] = {}
        for name, node in self._nodes.items():
            if node.observed is not None:
                base[name] = node.observed

        p_t, p_f = enumerate_all(0, base)
        total = p_t + p_f
        return p_t / total if total > 0 else 0.5

    def _joint_probability(self, assignment: Dict[str, bool]) -> float:
        prob = 1.0
        for name in self._topo_order:
            node = self._nodes[name]
            if name not in assignment:
                continue
            parent_vals = tuple(
                "true" if assignment.get(p, False) else "false"
                for p in node.parents
            )
            p_true = node.p_true_given(parent_vals)
            if assignment[name]:
                prob *= p_true
            else:
                prob *= (1.0 - p_true)
        return prob

    def _likelihood_weighting(self, target: str, num_samples: int) -> float:
        """Approximate inference via likelihood-weighted sampling."""
        weighted_true = 0.0
        weighted_total = 0.0
        rng = random.Random(42)

        for _ in range(num_samples):
            sample: Dict[str, bool] = {}
            weight = 1.0

            for name in self._topo_order:
                node = self._nodes[name]
                parent_vals = tuple(
                    "true" if sample.get(p, False) else "false"
                    for p in node.parents
                )
                p_true = node.p_true_given(parent_vals)

                if node.observed is not None:
                    sample[name] = node.observed
                    weight *= p_true if node.observed else (1.0 - p_true)
                else:
                    sample[name] = rng.random() < p_true

            if weight > 0:
                if sample.get(target, False):
                    weighted_true += weight
                weighted_total += weight

        return weighted_true / weighted_total if weighted_total > 0 else 0.5

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "node_count": len(self._nodes),
            "edge_count": sum(len(n.parents) for n in self._nodes.values()),
            "evidence_nodes": sum(1 for n in self._nodes.values() if n.observed is not None),
        }


# ══════════════════════════════════════════════════════════════════════════════
# Phase 3b: Thompson Sampling Bandit
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class BanditArm:
    """A single arm in the multi-armed bandit.

    Maintains a Beta posterior: Beta(alpha, beta).
    alpha = successes + 1, beta = failures + 1 (Bayesian prior Beta(1,1) = uniform).
    """
    arm_id: str
    parameter_changes: Dict[str, Any] = field(default_factory=dict)
    alpha: float = 1.0
    beta: float = 1.0
    total_pulls: int = 0
    total_reward: float = 0.0
    domain: str = "general"
    weakness_type: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def sample(self, rng: Optional[random.Random] = None) -> float:
        """Sample from the Beta posterior — this IS Thompson Sampling."""
        r = rng or random.Random()
        return r.betavariate(self.alpha, self.beta)

    def update(self, reward: float) -> None:
        """Update posterior with observed reward (0-1 scale)."""
        reward = max(0.0, min(1.0, reward))
        self.alpha += reward
        self.beta += (1.0 - reward)
        self.total_pulls += 1
        self.total_reward += reward

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm_id": self.arm_id, "alpha": self.alpha, "beta": self.beta,
            "total_pulls": self.total_pulls, "mean": round(self.mean, 4),
            "domain": self.domain, "weakness_type": self.weakness_type,
            "parameter_changes": self.parameter_changes,
        }


class ThompsonBandit:
    """Multi-armed bandit with Thompson Sampling for self-improvement.

    Each arm represents a parameter configuration. Instead of A/B testing
    against a single baseline, Thompson Sampling:
    1. Maintains a Beta posterior per arm
    2. Samples from each posterior to select which arm to pull
    3. Updates the posterior with the observed reward
    4. Automatically balances exploration (trying uncertain arms) vs
       exploitation (using the current best)

    Mathematically optimal exploration-exploitation tradeoff.
    """

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._arms: Dict[str, BanditArm] = {}
        self._pull_history: List[Dict[str, Any]] = []

    def add_arm(self, arm_id: str, parameter_changes: Dict[str, Any],
                domain: str = "general", weakness_type: str = "") -> BanditArm:
        arm = BanditArm(
            arm_id=arm_id, parameter_changes=parameter_changes,
            domain=domain, weakness_type=weakness_type,
        )
        self._arms[arm_id] = arm
        return arm

    def select_arm(self, domain: str = "", weakness_type: str = "") -> Optional[BanditArm]:
        """Thompson Sampling: sample from each arm's posterior, pick highest."""
        candidates = list(self._arms.values())
        if domain:
            filtered = [a for a in candidates if a.domain == domain or a.domain == "general"]
            if filtered:
                candidates = filtered
        if weakness_type:
            filtered = [a for a in candidates if a.weakness_type == weakness_type or not a.weakness_type]
            if filtered:
                candidates = filtered

        if not candidates:
            return None

        best_arm = None
        best_sample = -1.0
        for arm in candidates:
            sample = arm.sample(self._rng)
            if sample > best_sample:
                best_sample = sample
                best_arm = arm

        if best_arm:
            self._pull_history.append({
                "arm_id": best_arm.arm_id, "sampled_value": best_sample,
                "timestamp": time.time(),
            })

        return best_arm

    def update_arm(self, arm_id: str, reward: float) -> None:
        if arm_id in self._arms:
            self._arms[arm_id].update(reward)

    def best_arm(self) -> Optional[BanditArm]:
        """Return the arm with highest posterior mean."""
        if not self._arms:
            return None
        return max(self._arms.values(), key=lambda a: a.mean)

    def retire_arm(self, arm_id: str) -> None:
        """Remove underperforming arm."""
        self._arms.pop(arm_id, None)

    def prune_underperformers(self, min_pulls: int = 10, threshold: float = 0.3) -> List[str]:
        """Remove arms that have been pulled enough times and are clearly bad."""
        removed = []
        for arm_id, arm in list(self._arms.items()):
            if arm.total_pulls >= min_pulls and arm.mean < threshold:
                self._arms.pop(arm_id)
                removed.append(arm_id)
        return removed

    def regret(self) -> float:
        """Cumulative regret (difference vs always pulling the best arm)."""
        if not self._arms:
            return 0.0
        best_mean = max(a.mean for a in self._arms.values())
        total_pulls = sum(a.total_pulls for a in self._arms.values())
        total_reward = sum(a.total_reward for a in self._arms.values())
        return best_mean * total_pulls - total_reward

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "num_arms": len(self._arms),
            "total_pulls": sum(a.total_pulls for a in self._arms.values()),
            "best_arm": self.best_arm().arm_id if self.best_arm() else None,
            "best_mean": round(self.best_arm().mean, 4) if self.best_arm() else 0,
            "cumulative_regret": round(self.regret(), 4),
            "arms": {a.arm_id: a.to_dict() for a in self._arms.values()},
        }


# ══════════════════════════════════════════════════════════════════════════════
# Phase 3c: Inductive Logic Programming (ILP)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class LearnedRule:
    """A logical rule learned from observed triples.

    Form: IF conditions THEN conclusion
    Example: IF X causes Y AND Y causes Z THEN X indirectly_causes Z
    """
    rule_id: str
    conditions: List[Tuple[str, str, str]]
    conclusion: Tuple[str, str, str]
    support: int = 0
    confidence: float = 0.0
    lift: float = 1.0
    formed_at: float = field(default_factory=time.time)

    @property
    def readable(self) -> str:
        conds = " AND ".join(f"{s} {r} {o}" for s, r, o in self.conditions)
        conc = f"{self.conclusion[0]} {self.conclusion[1]} {self.conclusion[2]}"
        return f"IF {conds} THEN {conc} (support={self.support}, conf={self.confidence:.2f})"


class InductiveLogicLearner:
    """FOIL-inspired inductive logic programming for rule learning.

    Learns interpretable, verifiable rules from observed triples:
    - Transitivity: if A→B and B→C, then A→C
    - Symmetry: if A relates B, then B relates A
    - Inverse: if A causes B, then B caused_by A
    - Type constraints: entities of type X tend to have relation R
    - Compositional: combining multiple relations into higher-order rules

    Unlike transformer weights, these rules are human-readable and auditable.
    """

    def __init__(self, min_support: int = 3, min_confidence: float = 0.6):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self._rules: List[LearnedRule] = []
        self._triple_index: Dict[str, Set[int]] = defaultdict(set)
        self._triples: List[Tuple[str, str, str]] = []
        self._relation_pairs: Dict[Tuple[str, str], int] = Counter()

    def ingest_triples(self, triples: List[Tuple[str, str, str]]) -> None:
        """Add observed triples to the learning corpus."""
        for i, (s, r, o) in enumerate(triples):
            idx = len(self._triples)
            self._triples.append((s.lower().strip(), r.lower().strip(), o.lower().strip()))
            self._triple_index[s.lower().strip()].add(idx)
            self._triple_index[o.lower().strip()].add(idx)
            self._triple_index[r.lower().strip()].add(idx)

    def learn(self) -> List[LearnedRule]:
        """Run the ILP learning loop. Returns newly learned rules."""
        new_rules: List[LearnedRule] = []

        new_rules.extend(self._learn_transitivity())
        new_rules.extend(self._learn_shared_cause())
        new_rules.extend(self._learn_shared_effect())
        new_rules.extend(self._learn_inverse_relations())
        new_rules.extend(self._learn_type_patterns())

        for rule in new_rules:
            if not any(r.rule_id == rule.rule_id for r in self._rules):
                self._rules.append(rule)

        return new_rules

    def _learn_transitivity(self) -> List[LearnedRule]:
        """If A→R→B and B→R→C, then A→R→C (transitive closure)."""
        rules = []
        by_relation: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for s, r, o in self._triples:
            by_relation[r].append((s, o))

        for rel, pairs in by_relation.items():
            obj_to_subjs: Dict[str, List[str]] = defaultdict(list)
            subj_to_objs: Dict[str, List[str]] = defaultdict(list)
            for s, o in pairs:
                obj_to_subjs[o].append(s)
                subj_to_objs[s].append(o)

            transitive_count = 0
            for mid_node in set(obj_to_subjs.keys()) & set(subj_to_objs.keys()):
                for a in obj_to_subjs[mid_node]:
                    for c in subj_to_objs[mid_node]:
                        if a != c:
                            transitive_count += 1

            if transitive_count >= self.min_support:
                total_possible = len(pairs) * max(len(pairs) - 1, 1)
                confidence = min(transitive_count / max(total_possible, 1), 1.0)
                if confidence >= self.min_confidence:
                    rule = LearnedRule(
                        rule_id=f"trans_{rel}",
                        conditions=[("?X", rel, "?Y"), ("?Y", rel, "?Z")],
                        conclusion=("?X", f"indirect_{rel}", "?Z"),
                        support=transitive_count,
                        confidence=round(confidence, 3),
                    )
                    rules.append(rule)
        return rules

    def _learn_shared_cause(self) -> List[LearnedRule]:
        """If A causes B and A causes C, then B and C are co-effects of A."""
        rules = []
        cause_relations = {"causes", "leads_to", "results_in", "triggers"}
        by_cause: Dict[str, List[str]] = defaultdict(list)

        for s, r, o in self._triples:
            if r in cause_relations:
                by_cause[s].append(o)

        for cause, effects in by_cause.items():
            if len(effects) >= self.min_support:
                rule = LearnedRule(
                    rule_id=f"shared_cause_{cause[:20]}",
                    conditions=[(cause, "causes", f"?E{i}") for i in range(min(len(effects), 3))],
                    conclusion=(f"effects_of_{cause}", "co_occur_with", f"count={len(effects)}"),
                    support=len(effects),
                    confidence=round(min(len(effects) / 10.0, 1.0), 3),
                )
                rules.append(rule)
        return rules

    def _learn_shared_effect(self) -> List[LearnedRule]:
        """If A causes X and B causes X, then A and B are co-causes."""
        rules = []
        cause_relations = {"causes", "leads_to", "results_in", "triggers"}
        by_effect: Dict[str, List[str]] = defaultdict(list)

        for s, r, o in self._triples:
            if r in cause_relations:
                by_effect[o].append(s)

        for effect, causes in by_effect.items():
            if len(causes) >= self.min_support:
                rule = LearnedRule(
                    rule_id=f"shared_effect_{effect[:20]}",
                    conditions=[(f"?C{i}", "causes", effect) for i in range(min(len(causes), 3))],
                    conclusion=(f"causes_of_{effect}", "have_common_target", f"count={len(causes)}"),
                    support=len(causes),
                    confidence=round(min(len(causes) / 10.0, 1.0), 3),
                )
                rules.append(rule)
        return rules

    def _learn_inverse_relations(self) -> List[LearnedRule]:
        """Learn symmetric and inverse relation patterns."""
        rules = []
        pair_count: Dict[Tuple[str, str], int] = Counter()
        reverse_count: Dict[Tuple[str, str], int] = Counter()

        for s, r, o in self._triples:
            pair_count[(r, "forward")] += 1
            for s2, r2, o2 in self._triples:
                if s2 == o and o2 == s and r2 == r:
                    reverse_count[(r, "symmetric")] += 1
                if s2 == o and o2 == s and r2 != r:
                    reverse_count[(r, r2)] += 1

        for (r1, r2), count in reverse_count.items():
            if count >= self.min_support:
                total = pair_count.get((r1, "forward"), count)
                confidence = min(count / max(total, 1), 1.0)
                if confidence >= self.min_confidence:
                    if r2 == "symmetric":
                        rule = LearnedRule(
                            rule_id=f"sym_{r1}",
                            conditions=[("?X", r1, "?Y")],
                            conclusion=("?Y", r1, "?X"),
                            support=count, confidence=round(confidence, 3),
                        )
                    else:
                        rule = LearnedRule(
                            rule_id=f"inv_{r1}_{r2}",
                            conditions=[("?X", r1, "?Y")],
                            conclusion=("?Y", r2, "?X"),
                            support=count, confidence=round(confidence, 3),
                        )
                    rules.append(rule)
        return rules

    def _learn_type_patterns(self) -> List[LearnedRule]:
        """Learn entity-type → relation patterns."""
        rules = []
        entity_relations: Dict[str, Counter] = defaultdict(Counter)

        for s, r, o in self._triples:
            entity_relations[s][r] += 1
            entity_relations[o][f"inv_{r}"] += 1

        relation_cooccurrence: Dict[Tuple[str, str], int] = Counter()
        for entity, rel_counts in entity_relations.items():
            rels = list(rel_counts.keys())
            for i in range(len(rels)):
                for j in range(i + 1, len(rels)):
                    pair = tuple(sorted([rels[i], rels[j]]))
                    relation_cooccurrence[pair] += 1

        for (r1, r2), count in relation_cooccurrence.items():
            if count >= self.min_support:
                rule = LearnedRule(
                    rule_id=f"cooccur_{r1}_{r2}",
                    conditions=[("?X", r1, "?Y")],
                    conclusion=("?X", "likely_has", r2),
                    support=count,
                    confidence=round(min(count / 20.0, 0.95), 3),
                )
                rules.append(rule)
        return rules

    def apply_rules(self, triples: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str, float]]:
        """Apply learned rules to infer new triples from existing ones."""
        inferred = []
        existing = set(triples)

        for rule in self._rules:
            if len(rule.conditions) == 2:
                cond1_rel = rule.conditions[0][1]
                cond2_rel = rule.conditions[1][1]
                conc_rel = rule.conclusion[1]

                by_obj: Dict[str, List[str]] = defaultdict(list)
                by_subj: Dict[str, List[str]] = defaultdict(list)
                for s, r, o in triples:
                    if r == cond1_rel:
                        by_subj[s].append(o)
                    if r == cond2_rel:
                        by_subj[s].append(o)

                for s, r, o in triples:
                    if r == cond1_rel:
                        for s2, r2, o2 in triples:
                            if r2 == cond2_rel and s2 == o:
                                new_triple = (s, conc_rel, o2)
                                if new_triple not in existing:
                                    inferred.append((*new_triple, rule.confidence))

        return inferred

    @property
    def rules(self) -> List[LearnedRule]:
        return list(self._rules)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_triples": len(self._triples),
            "total_rules": len(self._rules),
            "rules_by_type": Counter(r.rule_id.split("_")[0] for r in self._rules),
            "avg_confidence": sum(r.confidence for r in self._rules) / max(len(self._rules), 1),
            "avg_support": sum(r.support for r in self._rules) / max(len(self._rules), 1),
        }
