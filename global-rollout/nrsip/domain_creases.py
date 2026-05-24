"""Domain Creases, Crease Registry, and Integration Core.

Ported from nrsi-guide-cursor-package/source/core/creases.py and lobes.py
for the global-rollout runtime.  Self-contained — no dependency on the
nrsi package.

Patent-covered:
  - Domain Creases (modular knowledge modules, cortical fold analogy)
  - Axiom Tier hierarchy (T0-T3)
  - Crease lifecycle (TRAINING → VALIDATING → LOCKED → GROWING → RETIRED)
  - Integration Core (cross-lobe coordination, white-matter analogy)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ── Axiom Tiers ──────────────────────────────────────────────────────────────

class CreaseAxiomTier(IntEnum):
    T0_AXIOM = 0
    T1_FACT = 1
    T2_DOMAIN = 2
    T3_DYNAMIC = 3


@dataclass
class CreaseAxiom:
    key: str
    value: Any
    tier: CreaseAxiomTier
    domain: Optional[str] = None
    source: str = "system"
    immutable: bool = False
    validated_at: float = field(default_factory=time.time)

    def __post_init__(self):
        if self.tier == CreaseAxiomTier.T0_AXIOM:
            self.immutable = True


class AxiomBase:
    def __init__(self):
        self._axioms: Dict[str, CreaseAxiom] = {}
        self._by_tier: Dict[CreaseAxiomTier, Dict[str, CreaseAxiom]] = {
            t: {} for t in CreaseAxiomTier
        }
        self._by_domain: Dict[str, Dict[str, CreaseAxiom]] = {}

    def add_axiom(self, key: str, value: Any, tier: CreaseAxiomTier,
                  domain: Optional[str] = None, source: str = "system") -> CreaseAxiom:
        existing = self._axioms.get(key)
        if existing and existing.immutable:
            raise ValueError(f"Cannot overwrite immutable axiom '{key}' (tier={existing.tier.name})")

        axiom = CreaseAxiom(key=key, value=value, tier=tier, domain=domain, source=source)
        self._axioms[key] = axiom
        self._by_tier[tier][key] = axiom

        if domain:
            self._by_domain.setdefault(domain, {})[key] = axiom
        return axiom

    def get(self, key: str) -> Optional[CreaseAxiom]:
        return self._axioms.get(key)

    def get_tier(self, tier: CreaseAxiomTier) -> Dict[str, CreaseAxiom]:
        return dict(self._by_tier[tier])

    def get_domain(self, domain: str) -> Dict[str, CreaseAxiom]:
        return dict(self._by_domain.get(domain, {}))

    def is_consistent(self, key: str, proposed_value: Any) -> bool:
        existing = self._axioms.get(key)
        if existing is None:
            return True
        return existing.value == proposed_value

    def validate_against_axioms(self, key: str, value: Any,
                                tier: CreaseAxiomTier) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "key": key, "proposed_tier": tier.name,
            "consistent": True, "conflicts": [],
        }
        existing = self._axioms.get(key)
        if existing:
            if existing.tier.value < tier.value and existing.value != value:
                result["consistent"] = False
                result["conflicts"].append({
                    "existing_tier": existing.tier.name,
                    "existing_value": existing.value,
                    "proposed_value": value,
                })
            elif existing.immutable and existing.value != value:
                result["consistent"] = False
                result["conflicts"].append({
                    "existing_tier": existing.tier.name,
                    "reason": "immutable axiom cannot be overwritten",
                })
        return result

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total": len(self._axioms),
            "by_tier": {t.name: len(a) for t, a in self._by_tier.items()},
            "domains": list(self._by_domain.keys()),
            "immutable": sum(1 for a in self._axioms.values() if a.immutable),
        }


# ── Crease Lifecycle ─────────────────────────────────────────────────────────

class CreaseState(Enum):
    TRAINING = "training"
    VALIDATING = "validating"
    LOCKED = "locked"
    GROWING = "growing"
    RETIRED = "retired"


@dataclass
class CreaseLayer:
    layer_id: int
    name: str
    facts: Dict[str, Any] = field(default_factory=dict)
    fact_count: int = 0

    def add(self, key: str, value: Any) -> None:
        self.facts[key] = value
        self.fact_count = len(self.facts)

    def get(self, key: str) -> Optional[Any]:
        return self.facts.get(key)


# ── Domain Crease ────────────────────────────────────────────────────────────

class DomainCrease:
    """Modular Knowledge Module — analogous to cortical folds.

    4 internal layers:
      L1 Core Facts, L2 Inference Patterns, L3 Validation Criteria,
      L4 Terminology.
    Trained once, then LOCKED. New knowledge enters only through
    Symbiotic Mesh validated additions.
    """

    def __init__(self, domain: str, version: str = "1.0"):
        self.domain = domain
        self.version = version
        self.state = CreaseState.TRAINING
        self.created_at = time.time()
        self.locked_at: Optional[float] = None
        self.training_accuracy: Optional[float] = None

        self.layers: Dict[int, CreaseLayer] = {
            1: CreaseLayer(1, "Core Facts"),
            2: CreaseLayer(2, "Inference Patterns"),
            3: CreaseLayer(3, "Validation Criteria"),
            4: CreaseLayer(4, "Terminology"),
        }
        self._validators: Dict[str, Callable] = {}
        self._growth_log: List[Dict[str, Any]] = []
        self._total_facts = 0
        self._queries_served = 0

    def add_fact(self, key: str, value: Any, layer: int = 1) -> None:
        if self.state in (CreaseState.LOCKED, CreaseState.GROWING):
            raise ValueError(f"Crease '{self.domain}' is locked. Use grow().")
        self.layers[layer].add(key, value)
        self._total_facts += 1

    def add_inference(self, key: str, conclusion: str,
                      premises: Optional[List[str]] = None) -> None:
        self.layers[2].add(key, {"conclusion": conclusion, "premises": premises or []})
        self._total_facts += 1

    def add_validation_rule(self, key: str, rule: Callable) -> None:
        self._validators[key] = rule
        self.layers[3].add(key, f"validator:{key}")

    def add_terminology(self, abbreviation: str, full_term: str) -> None:
        self.layers[4].add(abbreviation, full_term)

    def lock(self, training_accuracy: float = 0.999) -> None:
        if training_accuracy < 0.999:
            raise ValueError(
                f"Training accuracy {training_accuracy:.4f} below 99.9% threshold."
            )
        self.state = CreaseState.LOCKED
        self.locked_at = time.time()
        self.training_accuracy = training_accuracy

    def unlock_for_growth(self) -> None:
        """Transition LOCKED -> GROWING to accept mesh-validated additions."""
        if self.state != CreaseState.LOCKED:
            raise ValueError(
                f"Can only unlock a LOCKED crease, current state={self.state.value}"
            )
        self.state = CreaseState.GROWING

    def grow(self, key: str, value: Any, source: str,
             mesh_validated: bool = False, layer: int = 1) -> None:
        if self.state not in (CreaseState.GROWING, CreaseState.LOCKED):
            raise ValueError(f"Crease '{self.domain}' state={self.state.value}, cannot grow.")
        if not mesh_validated:
            raise ValueError("All post-lock additions MUST be Mesh-validated.")
        self.layers[layer].add(key, value)
        self._total_facts += 1
        self._growth_log.append({
            "key": key, "source": source, "layer": layer,
            "added_at": time.time(),
        })

    def query(self, key: str) -> Optional[Any]:
        self._queries_served += 1
        for layer in self.layers.values():
            result = layer.get(key)
            if result is not None:
                return result
        return None

    def search(self, query: str,
               min_relevance: float = 0.3) -> List[Tuple[str, Any, float]]:
        """Search across all layers for facts relevant to a free-text query."""
        self._queries_served += 1
        results: List[Tuple[str, Any, float]] = []
        q_words = {w.lower() for w in query.split() if len(w) > 3}
        if not q_words:
            return results

        for layer in self.layers.values():
            for key, value in layer.facts.items():
                key_words = {w.lower() for w in key.replace("_", " ").split()
                             if len(w) > 2}
                val_text = str(value).lower() if value else ""
                val_words = {w for w in val_text.split() if len(w) > 3}

                overlap = len(q_words & (key_words | val_words))
                if overlap > 0:
                    relevance = min(1.0, overlap / max(len(q_words), 1))
                    if relevance >= min_relevance:
                        results.append((key, value, relevance))

        results.sort(key=lambda x: x[2], reverse=True)
        return results[:10]

    def validate_domain(self, data: Dict[str, Any]) -> Dict[str, bool]:
        results = {}
        for name, validator in self._validators.items():
            try:
                results[name] = validator(data)
            except Exception:
                results[name] = False
        return results

    def resolve_terminology(self, term: str) -> Optional[str]:
        return self.layers[4].get(term)

    @property
    def total_facts(self) -> int:
        return sum(l.fact_count for l in self.layers.values())

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "domain": self.domain, "version": self.version,
            "state": self.state.value,
            "training_accuracy": self.training_accuracy,
            "layers": {l.name: l.fact_count for l in self.layers.values()},
            "total_facts": self.total_facts,
            "growth_additions": len(self._growth_log),
            "queries_served": self._queries_served,
            "validators": len(self._validators),
        }


# ── Crease Registry ──────────────────────────────────────────────────────────

class CreaseRegistry:
    """Registry of all domain creases — complete set of cortical folds."""

    def __init__(self):
        self._creases: Dict[str, DomainCrease] = {}
        self.axiom_base = AxiomBase()

    def create(self, domain: str, version: str = "1.0") -> DomainCrease:
        crease = DomainCrease(domain, version)
        self._creases[domain] = crease
        return crease

    def get(self, domain: str) -> Optional[DomainCrease]:
        return self._creases.get(domain)

    def query_across_domains(self, key: str) -> Dict[str, Any]:
        results = {}
        for domain, crease in self._creases.items():
            result = crease.query(key)
            if result is not None:
                results[domain] = result
        return results

    @property
    def domains(self) -> List[str]:
        return list(self._creases.keys())

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_creases": len(self._creases),
            "domains": self.domains,
            "creases": {d: c.stats for d, c in self._creases.items()},
            "axiom_base": self.axiom_base.stats,
        }


# ── Integration Core ─────────────────────────────────────────────────────────

class LobeType(Enum):
    LINGUISTIC = "linguistic"
    LOGICAL = "logical"
    MATHEMATICAL = "mathematical"
    SPATIAL = "spatial"
    TEMPORAL = "temporal"
    CREATIVE = "creative"


@dataclass
class LobeResult:
    lobe: LobeType
    value: Any
    confidence: float
    processing_time_ms: float = 0.0
    needs_escalation: bool = False
    escalation_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntegrationMessage:
    source_lobe: LobeType
    target_lobe: LobeType
    content: Any
    message_type: str = "data"
    priority: int = 0
    created_at: float = field(default_factory=time.time)


class ProcessingLobe:
    """Base processing lobe with crease support."""

    def __init__(self, lobe_type: LobeType, params_b: float):
        self.lobe_type = lobe_type
        self.params_b = params_b
        self._creases: Dict[str, DomainCrease] = {}
        self._processors: List[Callable] = []
        self._queries = 0
        self._escalations = 0
        self._total_time_ms = 0.0

    def attach_crease(self, crease: DomainCrease) -> None:
        self._creases[crease.domain] = crease

    def register_processor(self, fn: Callable) -> None:
        self._processors.append(fn)

    def process(self, query: str, domain: Optional[str] = None,
                context: Optional[Dict[str, Any]] = None) -> LobeResult:
        t0 = time.time()
        self._queries += 1

        result_value = None
        confidence = 0.0
        needs_escalation = False
        escalation_reason = None
        metadata: Dict[str, Any] = {"domain": domain}

        if domain and domain in self._creases:
            crease = self._creases[domain]
            crease_result = crease.query(query)
            if crease_result is not None:
                result_value = crease_result
                confidence = 0.85
                metadata["source"] = "domain_crease"
            else:
                search_results = crease.search(query, min_relevance=0.3)
                if search_results:
                    result_value = search_results[0][1]
                    confidence = search_results[0][2] * 0.85
                    metadata["source"] = "domain_crease_fuzzy"
                    metadata["match_key"] = search_results[0][0]

        for processor in self._processors:
            try:
                proc_result = processor(query, domain=domain, context=context or {})
                if proc_result is not None:
                    if isinstance(proc_result, dict):
                        result_value = proc_result.get("value", result_value)
                        confidence = max(confidence, proc_result.get("confidence", 0.0))
                        metadata.update(proc_result.get("metadata", {}))
                    else:
                        result_value = proc_result
                        confidence = max(confidence, 0.7)
            except Exception as e:
                metadata["processor_error"] = str(e)

        if confidence < 0.5:
            needs_escalation = True
            escalation_reason = f"Low confidence ({confidence:.2f}) in {self.lobe_type.value}"
            self._escalations += 1

        elapsed_ms = (time.time() - t0) * 1000
        self._total_time_ms += elapsed_ms

        # Epistemic calibration: confidence proportional to actual content
        if result_value is None or (
            isinstance(result_value, str) and len(result_value.strip()) < 20
        ):
            confidence = min(confidence, 0.1)
        elif isinstance(result_value, str) and len(result_value.strip()) < 50:
            confidence = min(confidence, 0.3)

        if confidence < 0.5 and not needs_escalation:
            needs_escalation = True
            escalation_reason = (
                f"Low confidence ({confidence:.2f}) in {self.lobe_type.value}"
            )
            self._escalations += 1

        return LobeResult(
            lobe=self.lobe_type, value=result_value, confidence=confidence,
            processing_time_ms=elapsed_ms, needs_escalation=needs_escalation,
            escalation_reason=escalation_reason, metadata=metadata,
        )

    @property
    def stats(self) -> Dict[str, Any]:
        avg_ms = self._total_time_ms / self._queries if self._queries > 0 else 0
        return {
            "lobe": self.lobe_type.value, "params_b": self.params_b,
            "creases": list(self._creases.keys()),
            "processors": len(self._processors),
            "queries": self._queries, "escalations": self._escalations,
            "avg_time_ms": round(avg_ms, 2),
        }


class IntegrationCore:
    """Cross-Lobe Coordination — white matter tracts analogy.

    Manages communication between processing lobes for multi-lobe queries.
    Supports merge strategies: highest_confidence, unanimous, weighted_average, all.
    """

    def __init__(self):
        self._lobes: Dict[LobeType, ProcessingLobe] = {}
        self._message_bus: List[IntegrationMessage] = []
        self._single_lobe_queries = 0
        self._multi_lobe_queries = 0
        self._messages_sent = 0

    def register_lobe(self, lobe: ProcessingLobe) -> None:
        self._lobes[lobe.lobe_type] = lobe

    def get_lobe(self, lobe_type: LobeType) -> Optional[ProcessingLobe]:
        return self._lobes.get(lobe_type)

    def send_message(self, msg: IntegrationMessage) -> None:
        self._message_bus.append(msg)
        self._messages_sent += 1

    def process_single(self, query: str, lobe_type: LobeType,
                       domain: Optional[str] = None,
                       context: Optional[Dict[str, Any]] = None) -> LobeResult:
        self._single_lobe_queries += 1
        lobe = self._lobes.get(lobe_type)
        if lobe is None:
            return LobeResult(lobe=lobe_type, value=None, confidence=0.0,
                              needs_escalation=True,
                              escalation_reason=f"Lobe {lobe_type.value} not registered")
        return lobe.process(query, domain=domain, context=context)

    def process_multi(self, query: str, lobe_types: List[LobeType],
                      domain: Optional[str] = None,
                      context: Optional[Dict[str, Any]] = None,
                      merge: str = "highest_confidence") -> Dict[str, Any]:
        self._multi_lobe_queries += 1
        results: List[LobeResult] = []

        for lt in lobe_types:
            lobe = self._lobes.get(lt)
            if lobe:
                r = lobe.process(query, domain=domain, context=context)
                results.append(r)
                for other_lt in lobe_types:
                    if other_lt != lt:
                        self.send_message(IntegrationMessage(
                            source_lobe=lt, target_lobe=other_lt,
                            content={"confidence": r.confidence, "value": r.value},
                        ))

        if not results:
            return {"value": None, "confidence": 0.0, "lobes_activated": [],
                    "merge_strategy": merge}

        if merge == "highest_confidence":
            best = max(results, key=lambda r: r.confidence)
            return {
                "value": best.value, "confidence": best.confidence,
                "primary_lobe": best.lobe.value,
                "lobes_activated": [r.lobe.value for r in results],
                "merge_strategy": merge, "all_results": results,
            }
        elif merge == "unanimous":
            passing = [r for r in results if r.confidence >= 0.5]
            unanimous = len(passing) == len(results)
            best = max(results, key=lambda r: r.confidence) if results else None
            return {
                "value": best.value if best else None,
                "confidence": min(r.confidence for r in results) if unanimous else 0.0,
                "unanimous": unanimous,
                "lobes_activated": [r.lobe.value for r in results],
                "merge_strategy": merge,
            }
        elif merge == "all":
            return {
                "results": results,
                "lobes_activated": [r.lobe.value for r in results],
                "merge_strategy": merge,
            }
        else:
            total_conf = sum(r.confidence for r in results)
            if total_conf == 0:
                return {"value": None, "confidence": 0.0, "merge_strategy": merge}
            best = max(results, key=lambda r: r.confidence)
            avg_conf = total_conf / len(results)
            return {
                "value": best.value, "confidence": avg_conf,
                "lobes_activated": [r.lobe.value for r in results],
                "merge_strategy": merge,
            }

    def process_weighted(
        self,
        query: str,
        lobe_weights: List[Tuple[str, float]],
        domain: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Process through multiple lobes with explicit mode-derived weights.

        When creative weight > 0.6 the creative lobe runs first and its
        output seeds later lobes as context (creative-first pipeline).
        """
        self._multi_lobe_queries += 1
        results: List[LobeResult] = []
        creative_first = False
        creative_weight = 0.0
        creative_result: Optional[LobeResult] = None

        for lobe_name, weight in lobe_weights:
            if lobe_name == "creative" and weight > 0.6:
                creative_first = True
                creative_weight = weight
                break

        if creative_first:
            creative_lt = LobeType.CREATIVE
            lobe = self._lobes.get(creative_lt)
            if lobe:
                creative_result = lobe.process(query, domain=domain, context=context or {})
                results.append(creative_result)

        ctx = dict(context or {})
        if creative_result and creative_result.value:
            ctx["creative_seed"] = str(creative_result.value)[:500]
            ctx["lobe_results"] = [creative_result]

        for lobe_name, weight in lobe_weights:
            if creative_first and lobe_name == "creative":
                continue
            try:
                lt = LobeType(lobe_name)
            except ValueError:
                continue
            lobe = self._lobes.get(lt)
            if lobe:
                r = lobe.process(query, domain=domain, context=ctx)
                results.append(r)

        if not results:
            return {
                "value": None,
                "confidence": 0.0,
                "lobes_activated": [],
                "merge_strategy": "weighted",
            }

        weight_map = {name: w for name, w in lobe_weights}
        total_weighted_conf = 0.0
        total_weight = 0.0
        best_value = None
        best_score = -1.0

        for r in results:
            w = weight_map.get(r.lobe.value, 0.5)
            scored = r.confidence * w
            total_weighted_conf += scored
            total_weight += w
            if scored > best_score:
                best_score = scored
                best_value = r.value

        avg_conf = total_weighted_conf / total_weight if total_weight > 0 else 0.0

        return {
            "value": best_value,
            "confidence": avg_conf,
            "primary_lobe": results[0].lobe.value if results else "unknown",
            "lobes_activated": [r.lobe.value for r in results],
            "merge_strategy": "weighted",
            "creative_first": creative_first,
            "all_results": results,
        }

    @property
    def registered_lobes(self) -> List[str]:
        return [lt.value for lt in self._lobes.keys()]

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "registered_lobes": self.registered_lobes,
            "single_lobe_queries": self._single_lobe_queries,
            "multi_lobe_queries": self._multi_lobe_queries,
            "messages_sent": self._messages_sent,
            "lobe_stats": {lt.value: l.stats for lt, l in self._lobes.items()},
        }
