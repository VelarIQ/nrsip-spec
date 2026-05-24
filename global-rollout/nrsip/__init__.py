"""Lazy exports for `nrsip`.

Avoid eager package imports so transport-facing services can import narrow
modules like `nrsip.nrsip_signing` without pulling in unrelated optional
reasoning and metacognition stacks at startup.
"""

from __future__ import annotations

from importlib import import_module

_SEARCH_MODULES = (
    "nrsip.transport_policy",
    "nrsip.integrity_gates",
    "nrsip.session_store",
    "nrsip.metacognition_bridge",
    "nrsip.metacognition_governance",
    "nrsip.reasoning_bridge",
    "nrsip.reasoning_governance",
    "nrsip.reasoning_semantic",
    "nrsip.reasoning_temporal",
    "nrsip.reasoning_social",
    "nrsip.reasoning_planning",
    "nrsip.reasoning_learning",
    "nrsip.reasoning_commonsense",
    "nrsip.reasoning_bayesian",
    "nrsip.reasoning_language",
    "nrsip.reasoning_epistemic",
    "nrsip.reasoning_coherence",
    "nrsip.reasoning_synthesis",
    "nrsip.reasoning_adversarial",
    "nrsip.reasoning_provenance",
    "nrsip.reasoning_web",
    "nrsip.web_retrieval",
    "nrsip.cognitive_integration",
    "nrsip.planner",
    "nrsip.working_memory",
    "nrsip.learning_engine",
    "nrsip.code_executor",
)


def __getattr__(name: str):
    for module_name in _SEARCH_MODULES:
        try:
            module = import_module(module_name)
        except Exception:
            continue
        if hasattr(module, name):
            value = getattr(module, name)
            globals()[name] = value
            return value
    raise AttributeError(f"module 'nrsip' has no attribute {name!r}")


def __dir__() -> list[str]:
    names = set(globals())
    for module_name in _SEARCH_MODULES:
        try:
            module = import_module(module_name)
        except Exception:
            continue
        names.update(getattr(module, "__all__", ()))
        names.update(name for name in vars(module) if not name.startswith("_"))
    return sorted(names)
