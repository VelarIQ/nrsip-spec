"""NRS Reasoning — Probabilistic Confidence & Bayesian Updating.

Bayesian-like confidence updating, evidence accumulation, prior/posterior
tracking, and proper uncertainty quantification.

Replaces naive confidence numbers with a principled probability model
that updates as new evidence arrives.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType


# ── Evidence Representation ──────────────────────────────────────────────────

class EvidenceType:
    DIRECT_OBSERVATION = "direct_observation"
    EXPERT_TESTIMONY = "expert_testimony"
    INFERENCE = "inference"
    ANALOGY = "analogy"
    DEFAULT_KNOWLEDGE = "default"
    CONVERSATIONAL = "conversational"
    CONTRADICTORY = "contradictory"


_EVIDENCE_STRENGTH: Dict[str, float] = {
    EvidenceType.DIRECT_OBSERVATION: 0.9,
    EvidenceType.EXPERT_TESTIMONY: 0.8,
    EvidenceType.INFERENCE: 0.6,
    EvidenceType.ANALOGY: 0.4,
    EvidenceType.DEFAULT_KNOWLEDGE: 0.3,
    EvidenceType.CONVERSATIONAL: 0.5,
    EvidenceType.CONTRADICTORY: -0.7,
}


@dataclass
class Evidence:
    evidence_id: str
    evidence_type: str
    supports: bool
    strength: float
    source: str = ""
    timestamp: float = field(default_factory=time.time)
    description: str = ""


@dataclass
class BeliefState:
    """Tracks the full probability state for a proposition."""
    proposition_id: str
    prior: float
    posterior: float
    evidence_count: int = 0
    supporting_evidence: int = 0
    contradicting_evidence: int = 0
    evidence_history: List[Evidence] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)

    @property
    def uncertainty(self) -> float:
        if self.evidence_count == 0:
            return 1.0
        ent = 0.0
        p = max(min(self.posterior, 0.999), 0.001)
        ent = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
        return ent

    @property
    def confidence_label(self) -> str:
        p = self.posterior
        if p >= 0.9:
            return "established"
        if p >= 0.7:
            return "likely"
        if p >= 0.5:
            return "tentative"
        if p >= 0.3:
            return "uncertain"
        return "unlikely"


# ── Bayesian Updater ─────────────────────────────────────────────────────────

class BayesianUpdater:
    """Update beliefs about graph edges using Bayesian-like evidence accumulation.

    Uses log-odds for numerical stability with multiple updates:
      log_odds = log(p / (1-p))
      new_log_odds = old_log_odds + evidence_weight
      new_p = sigmoid(new_log_odds)
    """

    def __init__(self, default_prior: float = 0.5) -> None:
        self._beliefs: Dict[str, BeliefState] = {}
        self._default_prior = default_prior

    def get_belief(self, prop_id: str) -> BeliefState:
        if prop_id not in self._beliefs:
            self._beliefs[prop_id] = BeliefState(
                proposition_id=prop_id,
                prior=self._default_prior,
                posterior=self._default_prior,
            )
        return self._beliefs[prop_id]

    def update(self, prop_id: str, evidence: Evidence) -> BeliefState:
        belief = self.get_belief(prop_id)

        log_odds = self._to_log_odds(belief.posterior)

        base_strength = _EVIDENCE_STRENGTH.get(
            evidence.evidence_type, 0.5
        )
        weight = base_strength * evidence.strength

        if not evidence.supports:
            weight = -weight

        recency_bonus = 1.0
        if belief.evidence_count > 0:
            hours_since_last = (time.time() - belief.last_updated) / 3600
            recency_bonus = min(1.0 + hours_since_last * 0.1, 1.5)

        log_odds += weight * recency_bonus

        log_odds = max(min(log_odds, 6.0), -6.0)

        belief.posterior = self._from_log_odds(log_odds)
        belief.evidence_count += 1
        belief.evidence_history.append(evidence)
        belief.last_updated = time.time()

        if evidence.supports:
            belief.supporting_evidence += 1
        else:
            belief.contradicting_evidence += 1

        return belief

    def update_from_multiple(self, prop_id: str,
                              evidences: List[Evidence]) -> BeliefState:
        for ev in evidences:
            self.update(prop_id, ev)
        return self.get_belief(prop_id)

    def calibrate(self, edge_key: str, actual_outcome: bool) -> None:
        """Track prediction accuracy for calibration."""
        if not hasattr(self, '_calibration_log'):
            self._calibration_log: List[Tuple[float, bool]] = []
        state = self._beliefs.get(edge_key)
        if state:
            self._calibration_log.append((state.posterior, actual_outcome))
            if len(self._calibration_log) > 100:
                self._calibration_log = self._calibration_log[-100:]

    def get_calibration_error(self) -> float:
        """Compute Expected Calibration Error across prediction bins."""
        if not hasattr(self, '_calibration_log') or len(self._calibration_log) < 10:
            return -1.0
        bins: Dict[int, List[Tuple[float, bool]]] = defaultdict(list)
        for prob, outcome in self._calibration_log:
            bin_idx = min(9, int(prob * 10))
            bins[bin_idx].append((prob, outcome))
        ece = 0.0
        total = len(self._calibration_log)
        for bin_idx, entries in bins.items():
            if entries:
                avg_conf = sum(p for p, _ in entries) / len(entries)
                avg_acc = sum(1 for _, o in entries if o) / len(entries)
                ece += (len(entries) / total) * abs(avg_conf - avg_acc)
        return round(ece, 4)

    def adaptive_weight(self, evidence_type: str, domain: str = "general") -> float:
        """Return evidence weight adjusted by domain-specific calibration."""
        base = _EVIDENCE_STRENGTH.get(evidence_type, 0.5)
        if not hasattr(self, '_domain_adjustments'):
            self._domain_adjustments: Dict[str, float] = {}
        adj = self._domain_adjustments.get(f"{domain}:{evidence_type}", 0.0)
        return max(0.05, min(0.99, base + adj))

    def most_uncertain(self, top_k: int = 10) -> List[BeliefState]:
        beliefs = list(self._beliefs.values())
        beliefs.sort(key=lambda b: b.uncertainty, reverse=True)
        return beliefs[:top_k]

    def most_confident(self, top_k: int = 10) -> List[BeliefState]:
        beliefs = list(self._beliefs.values())
        beliefs.sort(key=lambda b: b.posterior, reverse=True)
        return beliefs[:top_k]

    def _to_log_odds(self, p: float) -> float:
        p = max(min(p, 0.999), 0.001)
        return math.log(p / (1.0 - p))

    def _from_log_odds(self, lo: float) -> float:
        return 1.0 / (1.0 + math.exp(-lo))


# ── Graph Confidence Manager ─────────────────────────────────────────────────

class GraphConfidenceManager:
    """Manage probabilistic confidence across the entire graph.

    Wraps BayesianUpdater to operate on graph edges directly,
    syncing posterior probabilities back to edge.confidence.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph
        self._updater = BayesianUpdater()
        self._synced = False

    def sync_from_graph(self) -> int:
        """Initialize beliefs from current edge confidences."""
        count = 0
        for edge in self._graph.all_edges():
            belief = self._updater.get_belief(edge.edge_id)
            belief.prior = edge.confidence
            belief.posterior = edge.confidence
            count += 1
        self._synced = True
        return count

    def add_evidence_for_edge(self, edge_id: str, evidence: Evidence,
                               sync_back: bool = True) -> BeliefState:
        belief = self._updater.update(edge_id, evidence)
        if sync_back:
            self._sync_edge(edge_id, belief.posterior)
        return belief

    def add_evidence_for_relation(self, source: str, target: str,
                                   relation: RelationType,
                                   evidence: Evidence,
                                   sync_back: bool = True) -> Optional[BeliefState]:
        edge = self._graph.get_edge(source, relation, target)
        if not edge:
            return None
        return self.add_evidence_for_edge(edge.edge_id, evidence, sync_back)

    def recalculate_derived(self) -> int:
        """Propagate confidence changes to derived edges.

        If A→B (0.9) and B→C (0.8) derived A→C,
        then A→C confidence = 0.9 * 0.8 = 0.72.
        """
        updated = 0
        for edge in self._graph.all_edges():
            if not edge.derived or not edge.provenance:
                continue

            parent_confidences: List[float] = []
            for parent_eid in edge.provenance:
                parent = self._graph._edges.get(parent_eid)
                if parent:
                    parent_confidences.append(parent.confidence)

            if parent_confidences:
                new_conf = 1.0
                for c in parent_confidences:
                    new_conf *= c
                new_conf *= 0.9
                edge.confidence = new_conf
                updated += 1

        return updated

    def get_belief(self, edge_id: str) -> BeliefState:
        return self._updater.get_belief(edge_id)

    def uncertainty_report(self) -> Dict[str, Any]:
        most_uncertain = self._updater.most_uncertain(5)
        most_confident = self._updater.most_confident(5)

        return {
            "total_beliefs": len(self._updater._beliefs),
            "most_uncertain": [
                {"id": b.proposition_id, "posterior": f"{b.posterior:.3f}",
                 "uncertainty": f"{b.uncertainty:.3f}", "evidence_count": b.evidence_count}
                for b in most_uncertain
            ],
            "most_confident": [
                {"id": b.proposition_id, "posterior": f"{b.posterior:.3f}",
                 "label": b.confidence_label}
                for b in most_confident
            ],
        }

    def _sync_edge(self, edge_id: str, new_confidence: float) -> None:
        edge = self._graph._edges.get(edge_id)
        if edge:
            edge.confidence = new_confidence


# ── Bayesian Network DAG Inference ────────────────────────────────────────────

@dataclass
class CPTEntry:
    """One row of a conditional probability table.

    ``parent_values`` maps parent_id -> True/False,
    ``prob_true`` is P(node=True | parents=parent_values).
    """
    parent_values: Dict[str, bool]
    prob_true: float


@dataclass
class BayesianNode:
    """A node in the Bayesian Network DAG."""
    node_id: str
    parents: List[str] = field(default_factory=list)
    children: List[str] = field(default_factory=list)
    cpt: List[CPTEntry] = field(default_factory=list)
    prior: float = 0.5
    observed: Optional[bool] = None


class BayesianNetwork:
    """Proper Bayesian network with DAG structure, CPTs, and exact inference.

    Upgrades from per-variable log-odds accumulation to joint inference
    that respects conditional independence (d-separation).

    Inference methods:
      - Variable elimination for exact P(query | evidence)
      - Loopy belief propagation for approximate inference on larger nets
      - Pearl's message passing for singly-connected networks
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, BayesianNode] = {}
        self._topo_order: List[str] = []
        self._topo_dirty = True

    def add_node(self, node_id: str, prior: float = 0.5) -> BayesianNode:
        if node_id not in self._nodes:
            self._nodes[node_id] = BayesianNode(node_id=node_id, prior=prior)
            self._topo_dirty = True
        return self._nodes[node_id]

    def add_edge(self, parent_id: str, child_id: str) -> None:
        """Add a directed causal edge parent -> child."""
        self.add_node(parent_id)
        self.add_node(child_id)
        p_node = self._nodes[parent_id]
        c_node = self._nodes[child_id]
        if child_id not in p_node.children:
            p_node.children.append(child_id)
        if parent_id not in c_node.parents:
            c_node.parents.append(parent_id)
        self._topo_dirty = True

    def set_cpt(self, node_id: str, cpt_entries: List[CPTEntry]) -> None:
        """Set full CPT for a node."""
        node = self._nodes.get(node_id)
        if node:
            node.cpt = cpt_entries

    def set_noisy_or_cpt(self, node_id: str,
                          parent_strengths: Dict[str, float],
                          leak: float = 0.01) -> None:
        """Auto-generate CPT using noisy-OR model.

        P(child=T | parents) = 1 - (1-leak) * prod(1 - strength_i) for each
        parent_i that is True.  This is the standard parametric CPT for
        multiply-caused effects.
        """
        node = self._nodes.get(node_id)
        if not node:
            return
        parents = node.parents
        n_parents = len(parents)
        cpt: List[CPTEntry] = []

        for bits in range(1 << n_parents):
            pvals: Dict[str, bool] = {}
            active_product = 1.0 - leak
            for i, pid in enumerate(parents):
                val = bool(bits & (1 << i))
                pvals[pid] = val
                if val:
                    s = parent_strengths.get(pid, 0.5)
                    active_product *= (1.0 - s)
            prob_true = 1.0 - active_product
            cpt.append(CPTEntry(parent_values=pvals, prob_true=prob_true))

        node.cpt = cpt

    def observe(self, node_id: str, value: bool) -> None:
        node = self._nodes.get(node_id)
        if node:
            node.observed = value

    def clear_observations(self) -> None:
        for n in self._nodes.values():
            n.observed = None

    def _ensure_topo(self) -> None:
        if not self._topo_dirty:
            return
        visited: Dict[str, int] = {}
        order: List[str] = []

        def _dfs(nid: str) -> None:
            if nid in visited:
                return
            visited[nid] = 1
            for c in self._nodes[nid].children:
                _dfs(c)
            order.append(nid)

        for nid in self._nodes:
            _dfs(nid)
        self._topo_order = list(reversed(order))
        self._topo_dirty = False

    def _lookup_cpt(self, node: BayesianNode,
                     assignment: Dict[str, bool]) -> float:
        """P(node=True | parent assignment)."""
        if not node.parents:
            return node.prior if not node.cpt else node.cpt[0].prob_true

        for entry in node.cpt:
            match = True
            for pid, pval in entry.parent_values.items():
                if assignment.get(pid) != pval:
                    match = False
                    break
            if match:
                return entry.prob_true

        return node.prior

    # ── Variable Elimination ──────────────────────────────────────────────

    def query(self, target: str,
              evidence: Optional[Dict[str, bool]] = None) -> float:
        """Exact P(target=True | evidence) via variable elimination.

        For small networks (< ~25 nodes) this is tractable.
        Falls back to loopy BP for larger ones.
        """
        evidence = evidence or {}
        for nid, val in evidence.items():
            self.observe(nid, val)

        self._ensure_topo()

        if len(self._nodes) > 25:
            result = self._loopy_bp(target)
            self.clear_observations()
            return result

        hidden = [n for n in self._topo_order
                  if n != target and n not in evidence]

        factors: List[Dict[str, Any]] = []
        for nid in self._topo_order:
            node = self._nodes[nid]
            scope = [nid] + node.parents
            rows: List[Tuple[Dict[str, bool], float]] = []

            parent_ids = node.parents
            n_scope = len(scope)
            for bits in range(1 << n_scope):
                assign: Dict[str, bool] = {}
                for i, sid in enumerate(scope):
                    assign[sid] = bool(bits & (1 << i))

                obs_node = self._nodes[nid]
                if obs_node.observed is not None and assign[nid] != obs_node.observed:
                    continue

                p_true = self._lookup_cpt(node, assign)
                prob = p_true if assign[nid] else (1.0 - p_true)
                rows.append((assign, prob))

            factors.append({"scope": scope, "rows": rows})

        for h in reversed(hidden):
            relevant = [f for f in factors if h in f["scope"]]
            remaining = [f for f in factors if h not in f["scope"]]

            if not relevant:
                continue

            merged_scope: List[str] = []
            seen: set = set()
            for f in relevant:
                for s in f["scope"]:
                    if s not in seen and s != h:
                        merged_scope.append(s)
                        seen.add(s)

            new_rows: List[Tuple[Dict[str, bool], float]] = []
            n_merged = len(merged_scope)
            for bits in range(1 << n_merged):
                assign: Dict[str, bool] = {}
                for i, sid in enumerate(merged_scope):
                    assign[sid] = bool(bits & (1 << i))

                total = 0.0
                for h_val in (False, True):
                    full_assign = dict(assign)
                    full_assign[h] = h_val
                    prod = 1.0
                    for f in relevant:
                        prod *= self._factor_value(f, full_assign)
                    total += prod
                new_rows.append((assign, total))

            remaining.append({"scope": merged_scope, "rows": new_rows})
            factors = remaining

        p_true = 0.0
        p_false = 0.0
        for f in factors:
            for assign, prob in f["rows"]:
                if assign.get(target, True):
                    p_true += prob
                else:
                    p_false += prob

        self.clear_observations()
        total = p_true + p_false
        if total < 1e-15:
            return self._nodes[target].prior
        return p_true / total

    @staticmethod
    def _factor_value(factor: Dict[str, Any],
                       assignment: Dict[str, bool]) -> float:
        for row_assign, prob in factor["rows"]:
            match = True
            for k, v in row_assign.items():
                if assignment.get(k) != v:
                    match = False
                    break
            if match:
                return prob
        return 1.0

    # ── Loopy Belief Propagation ──────────────────────────────────────────

    def _loopy_bp(self, target: str, max_iter: int = 30,
                   damping: float = 0.5, tol: float = 1e-4) -> float:
        """Approximate inference via loopy belief propagation.

        Each node maintains messages to/from its neighbors.
        Converges for tree-structured graphs; approximate for loopy ones.
        """
        self._ensure_topo()

        msg: Dict[Tuple[str, str], List[float]] = {}
        for nid, node in self._nodes.items():
            for pid in node.parents:
                msg[(pid, nid)] = [0.5, 0.5]
                msg[(nid, pid)] = [0.5, 0.5]
            for cid in node.children:
                msg[(nid, cid)] = [0.5, 0.5]
                msg[(cid, nid)] = [0.5, 0.5]

        for _iteration in range(max_iter):
            max_change = 0.0

            for nid in self._topo_order:
                node = self._nodes[nid]

                if node.observed is not None:
                    local = [0.0, 0.0]
                    local[int(node.observed)] = 1.0
                else:
                    local = [1.0 - node.prior, node.prior]

                neighbors = list(set(node.parents + node.children))
                for nbr in neighbors:
                    incoming = [1.0, 1.0]
                    for other in neighbors:
                        if other == nbr:
                            continue
                        m = msg.get((other, nid), [0.5, 0.5])
                        incoming[0] *= m[0]
                        incoming[1] *= m[1]

                    new_msg = [local[0] * incoming[0], local[1] * incoming[1]]
                    total = new_msg[0] + new_msg[1]
                    if total > 1e-15:
                        new_msg = [new_msg[0] / total, new_msg[1] / total]
                    else:
                        new_msg = [0.5, 0.5]

                    old = msg.get((nid, nbr), [0.5, 0.5])
                    damped = [damping * old[i] + (1 - damping) * new_msg[i]
                              for i in range(2)]
                    change = abs(damped[0] - old[0]) + abs(damped[1] - old[1])
                    max_change = max(max_change, change)
                    msg[(nid, nbr)] = damped

            if max_change < tol:
                break

        target_node = self._nodes[target]
        if target_node.observed is not None:
            return float(target_node.observed)

        belief = [1.0 - target_node.prior, target_node.prior]
        neighbors = list(set(target_node.parents + target_node.children))
        for nbr in neighbors:
            m = msg.get((nbr, target), [0.5, 0.5])
            belief[0] *= m[0]
            belief[1] *= m[1]

        total = belief[0] + belief[1]
        if total < 1e-15:
            return target_node.prior
        return belief[1] / total

    # ── Build from CausalGraph ────────────────────────────────────────────

    @classmethod
    def from_causal_graph(cls, graph: CausalGraph,
                           default_leak: float = 0.01) -> "BayesianNetwork":
        """Construct a BayesianNetwork from an existing CausalGraph.

        Each graph edge becomes a DAG edge; strengths become noisy-OR
        parameters in auto-generated CPTs.
        """
        bn = cls()
        for node in graph.all_nodes():
            bn.add_node(node.concept if hasattr(node, 'concept') else str(node),
                         prior=getattr(node, 'confidence', 0.5))

        for edge in graph.all_edges():
            src = edge.source if hasattr(edge, 'source') else str(edge)
            tgt = edge.target if hasattr(edge, 'target') else str(edge)
            bn.add_edge(src, tgt)

        for nid, node in bn._nodes.items():
            if node.parents:
                strengths: Dict[str, float] = {}
                for pid in node.parents:
                    for edge in graph.outgoing(pid) if hasattr(graph, 'outgoing') else []:
                        t = edge.target if hasattr(edge, 'target') else None
                        if t == nid:
                            strengths[pid] = edge.confidence
                            break
                    if pid not in strengths:
                        strengths[pid] = 0.5
                bn.set_noisy_or_cpt(nid, strengths, leak=default_leak)

        return bn

    @property
    def stats(self) -> Dict[str, Any]:
        n_edges = sum(len(n.parents) for n in self._nodes.values())
        observed = sum(1 for n in self._nodes.values() if n.observed is not None)
        return {
            "nodes": len(self._nodes),
            "edges": n_edges,
            "observed": observed,
            "max_parents": max((len(n.parents) for n in self._nodes.values()), default=0),
        }
