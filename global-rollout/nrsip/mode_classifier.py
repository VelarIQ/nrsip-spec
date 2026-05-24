"""Mode classification utilities for runtime policy routing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, Tuple


class ProcessingMode(str, Enum):
    DETERMINISTIC = "DETERMINISTIC"
    PROBABILISTIC = "PROBABILISTIC"
    HYBRID = "HYBRID"


@dataclass(frozen=True)
class ModePolicy:
    mode: ProcessingMode
    confidence: float
    signals: Dict[str, float]
    decision_id: str


DETERMINISTIC_SIGNALS: FrozenSet[str] = frozenset({
    "proof", "prove", "derive", "calculation", "equation", "audit",
    "verify", "evidence", "legal", "policy", "safety", "sensitive",
    "medical", "diagnostic", "diagnose", "fact", "citation", "source",
    "calculate", "deterministic", "analyze", "analysis", "logic",
    "reason", "reasoning", "validate", "invariant",
})

CREATIVE_SIGNALS: FrozenSet[str] = frozenset({
    "story", "poem", "poetry", "essay", "creative", "imagine", "brainstorm",
    "brainstorming", "pitch", "marketing copy", "copywrite", "slogan",
    "metaphor", "analogy", "music", "image", "visual", "design", "brand",
})

FACTUAL_SIGNALS: FrozenSet[str] = frozenset({
    "when", "who", "where", "what", "how", "why", "history", "define",
    "definition", "explain", "lookup", "summarize", "summary", "timeline",
    "schedule", "status", "facts", "document", "list", "report",
})

HIGH_RISK_DOMAINS: FrozenSet[str] = frozenset({
    "finance", "health", "legal", "medical", "trading", "autonomy",
    "safety", "aviation", "security", "telecom", "insurance",
})


def _contains_any(text: str, items: FrozenSet[str]) -> int:
    t = text.lower()
    return sum(1 for token in items if token in t)


def compute_confidence(query: str, domain: str, mode: ProcessingMode) -> float:
    base = 0.45
    if mode == ProcessingMode.DETERMINISTIC:
        base += 0.2 * (_contains_any(query, DETERMINISTIC_SIGNALS))
        if domain.lower() in HIGH_RISK_DOMAINS:
            base += 0.15
    elif mode == ProcessingMode.PROBABILISTIC:
        base += 0.2 * (_contains_any(query, CREATIVE_SIGNALS))
    elif mode == ProcessingMode.HYBRID:
        base += 0.2 * min(_contains_any(query, FACTUAL_SIGNALS), 2)
    return max(0.0, min(1.0, base))


def _normalize_domain(domain: str) -> str:
    d = (domain or "general").strip().lower()
    return d or "general"


def mode_decision_id(mode_inputs: Dict[str, Any]) -> str:
    source = "|".join(
        [
            str(mode_inputs.get("query", "")),
            str(mode_inputs.get("domain", "")),
            str(mode_inputs.get("context_override", "")),
            str(mode_inputs.get("mode_hint", "")),
        ]
    ).lower().encode("utf-8")
    return hashlib.sha256(source).hexdigest()[:16]


def classify_mode(query: str, domain: str = "general",
                 context_override: str = "",
                 mode_hint: str = "") -> Tuple[ProcessingMode, Dict[str, Any]]:
    q = (query or "").strip()
    norm_domain = _normalize_domain(domain)
    hint = (mode_hint or "").upper()
    creative_hits = _contains_any(q, CREATIVE_SIGNALS)
    deterministic_hits = _contains_any(q, DETERMINISTIC_SIGNALS)
    inquiry_hits = _contains_any(q, FACTUAL_SIGNALS)
    has_creative = bool(creative_hits)
    # "factual signal" in the public API / test contract means the query
    # contains fact-verification cues (verify, fact, prove, evidence,
    # cite, ...). Those live in DETERMINISTIC_SIGNALS internally — the
    # naming is for callers/tests, the routing is for the classifier.
    has_factual = bool(deterministic_hits)
    has_inquiry = bool(inquiry_hits)
    high_risk = bool(norm_domain in HIGH_RISK_DOMAINS)
    signals: Dict[str, float] = {
        "deterministic": float(deterministic_hits),
        "probabilistic": float(creative_hits),
        "hybrid": float(inquiry_hits),
        "domain_risk": 1.0 if high_risk else 0.0,
    }

    # Explicit context_override wins over signal-based classification —
    # mirrors the contract codified in nrsi/stdlib/mode_classifier.nrsi
    # and tested by tests/test_e2e_flow.py::test_explicit_override_honored.
    override_norm = (context_override or "").strip().upper()
    if override_norm in ProcessingMode.__members__:
        mode = ProcessingMode[override_norm]
    elif hint in ProcessingMode.__members__:
        mode = ProcessingMode[hint]
    elif hint in {"CREATIVE", "IMAGINATIVE", "BRAINSTORM"}:
        mode = ProcessingMode.PROBABILISTIC
    else:
        # Mixed-signal queries (creative AND factual cues both present)
        # collapse to HYBRID — matches test_mixed_signals_hybrid contract.
        if has_creative and has_factual:
            mode = ProcessingMode.HYBRID
        elif high_risk:
            mode = ProcessingMode.DETERMINISTIC
        elif has_factual:
            mode = ProcessingMode.DETERMINISTIC
        elif has_creative:
            mode = ProcessingMode.PROBABILISTIC
        elif has_inquiry:
            mode = ProcessingMode.HYBRID
        elif norm_domain in {"telecom", "finance", "legal", "medical"}:
            mode = ProcessingMode.DETERMINISTIC
        else:
            mode = ProcessingMode.HYBRID

    confidence = compute_confidence(q, norm_domain, mode)
    out = {
        "mode": mode.value,
        "confidence": confidence,
        "signals": signals,
        "domain": norm_domain,
        # Flat boolean keys for test ergonomics + parity with the .nrsi
        # stdlib (nrsi/stdlib/mode_classifier.nrsi exposes the same).
        # has_factual_signal := has fact-verification cues (verify, fact,
        # prove, evidence, ...) — drives DETERMINISTIC mode.
        # has_inquiry_signal := has WH/lookup cues (what, when, who, ...)
        # — drives HYBRID mode in the absence of stronger signals.
        "has_creative_signal": has_creative,
        "has_factual_signal": has_factual,
        "has_inquiry_signal": has_inquiry,
        "high_risk_domain": high_risk,
        # Both "override" (lowercase, what callers actually used) and
        # "context_override" (full key name) for backwards compat.
        "override": (context_override or "").strip().lower(),
        "context_override": context_override,
        "decision_id": mode_decision_id({
            "query": q,
            "domain": norm_domain,
            "context_override": context_override,
            "mode_hint": mode_hint,
        }),
    }
    return mode, out


def classify(query: str, domain: str = "general", mode_hint: str = "",
             context_override: str = "") -> Tuple[ProcessingMode, Dict[str, Any]]:
    return classify_mode(query, domain=domain, context_override=context_override, mode_hint=mode_hint)
