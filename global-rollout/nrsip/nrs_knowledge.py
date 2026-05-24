"""Persistent versioned knowledge management."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from nrsip.nrs_types import Confidence, NRSIData, TrustLevel, raw
from nrsip.nrs_errors import KnowledgeMutationError, KnowledgeNotFoundError


@dataclass
class KnowledgeFact:
    name: str
    value: Any
    confidence: float
    source: str
    unit: Optional[str] = None
    validated_by: Optional[str] = None
    registered_at: float = field(default_factory=time.time)
    deprecated: bool = False
    deprecated_at: Optional[float] = None
    deprecated_by: Optional[str] = None
    deprecated_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "value": self.value,
            "confidence": self.confidence,
            "source": self.source,
            "unit": self.unit,
            "validated_by": self.validated_by,
            "registered_at": self.registered_at,
            "deprecated": self.deprecated,
        }
        if self.deprecated:
            d["deprecated_at"] = self.deprecated_at
            d["deprecated_by"] = self.deprecated_by
            d["deprecated_reason"] = self.deprecated_reason
        return d


class KnowledgePattern:
    """A versioned, optionally immutable collection of domain knowledge facts."""

    def __init__(
        self,
        domain: str,
        version: str = "1.0.0",
        immutable: bool = True,
        description: Optional[str] = None,
        parent_version: Optional[str] = None,
    ):
        self._domain = domain
        self._version = version
        self._immutable = immutable
        self._description = description
        self._parent_version = parent_version
        self._facts: Dict[str, KnowledgeFact] = {}
        self._audit_log: List[Dict[str, Any]] = []
        self._created_at = time.time()

    # -- mutators -------------------------------------------------------------

    def register(
        self,
        name: str,
        value: Any,
        confidence: float,
        source: str,
        unit: Optional[str] = None,
        validated_by: Optional[str] = None,
    ) -> KnowledgeFact:
        if name in self._facts and self._immutable:
            raise KnowledgeMutationError(
                pattern_name=f"{self._domain}@{self._version}",
                fact_name=name,
                suggestion="Use evolve() to create a new version with modifications.",
            )
        confidence = Confidence.validate(confidence)
        fact = KnowledgeFact(
            name=name,
            value=value,
            confidence=confidence,
            source=source,
            unit=unit,
            validated_by=validated_by,
        )
        self._facts[name] = fact
        self._audit_log.append({
            "action": "register",
            "fact": name,
            "confidence": confidence,
            "source": source,
            "timestamp": time.time(),
        })
        return fact

    def deprecate(self, fact: str, reason: str, deprecated_by: str) -> None:
        f = self.get(fact, include_deprecated=True)
        f.deprecated = True
        f.deprecated_at = time.time()
        f.deprecated_by = deprecated_by
        f.deprecated_reason = reason
        self._audit_log.append({
            "action": "deprecate",
            "fact": fact,
            "reason": reason,
            "deprecated_by": deprecated_by,
            "timestamp": time.time(),
        })

    # -- accessors ------------------------------------------------------------

    def get(self, fact: str, include_deprecated: bool = False) -> KnowledgeFact:
        if fact not in self._facts:
            raise KnowledgeNotFoundError(
                pattern_name=f"{self._domain}@{self._version}",
                fact_name=fact,
            )
        f = self._facts[fact]
        if f.deprecated and not include_deprecated:
            raise KnowledgeNotFoundError(
                pattern_name=f"{self._domain}@{self._version}",
                fact_name=fact,
                suggestion=f"Fact '{fact}' is deprecated: {f.deprecated_reason}",
            )
        return f

    def get_value(self, fact: str) -> Any:
        return self.get(fact).value

    def has(self, fact: str) -> bool:
        return fact in self._facts and not self._facts[fact].deprecated

    def get_as_nrsi(self, fact: str) -> NRSIData:
        f = self.get(fact)
        nrsi = raw(f.value)
        gate_name = f"knowledge_pattern:{self._domain}@{self._version}"
        reason = f"Knowledge fact '{fact}' from source '{f.source}'"
        if f.confidence >= Confidence.HIGH:
            nrsi = nrsi.elevate(
                to_level=TrustLevel.TRUSTED,
                confidence=f.confidence,
                gate_name=gate_name,
                reason=reason,
            )
        elif f.confidence >= Confidence.LOW:
            nrsi = nrsi.elevate(
                to_level=TrustLevel.VALIDATED,
                confidence=f.confidence,
                gate_name=gate_name,
                reason=reason,
            )
        return nrsi

    # -- versioning -----------------------------------------------------------

    def evolve(self, version: str, description: Optional[str] = None) -> KnowledgePattern:
        new_pattern = KnowledgePattern(
            domain=self._domain,
            version=version,
            immutable=self._immutable,
            description=description,
            parent_version=self._version,
        )
        for name, fact in self._facts.items():
            if not fact.deprecated:
                new_pattern._facts[name] = KnowledgeFact(
                    name=fact.name,
                    value=fact.value,
                    confidence=fact.confidence,
                    source=fact.source,
                    unit=fact.unit,
                    validated_by=fact.validated_by,
                    registered_at=fact.registered_at,
                )
        new_pattern._audit_log.append({
            "action": "evolved_from",
            "parent_version": self._version,
            "inherited_facts": len(new_pattern._facts),
            "timestamp": time.time(),
        })
        return new_pattern

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self._domain,
            "version": self._version,
            "immutable": self._immutable,
            "description": self._description,
            "parent_version": self._parent_version,
            "created_at": self._created_at,
            "facts": {n: f.to_dict() for n, f in self._facts.items()},
            "audit_log": list(self._audit_log),
        }

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> KnowledgePattern:
        with open(path) as fh:
            data = json.load(fh)
        pattern = cls(
            domain=data["domain"],
            version=data["version"],
            immutable=data.get("immutable", True),
            description=data.get("description"),
            parent_version=data.get("parent_version"),
        )
        pattern._created_at = data.get("created_at", time.time())
        for name, fd in data.get("facts", {}).items():
            pattern._facts[name] = KnowledgeFact(
                name=fd["name"],
                value=fd["value"],
                confidence=fd["confidence"],
                source=fd["source"],
                unit=fd.get("unit"),
                validated_by=fd.get("validated_by"),
                registered_at=fd.get("registered_at", time.time()),
                deprecated=fd.get("deprecated", False),
                deprecated_at=fd.get("deprecated_at"),
                deprecated_by=fd.get("deprecated_by"),
                deprecated_reason=fd.get("deprecated_reason"),
            )
        pattern._audit_log = data.get("audit_log", [])
        return pattern

    # -- properties -----------------------------------------------------------

    @property
    def facts(self) -> Dict[str, KnowledgeFact]:
        return {n: f for n, f in self._facts.items() if not f.deprecated}

    @property
    def all_facts(self) -> Dict[str, KnowledgeFact]:
        return dict(self._facts)

    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        return list(self._audit_log)


class KnowledgeBase:
    """Aggregates multiple :class:`KnowledgePattern` instances across domains."""

    def __init__(self, name: str = "default"):
        self._name = name
        self._patterns: Dict[str, Dict[str, KnowledgePattern]] = {}

    def add(self, pattern: KnowledgePattern) -> None:
        domain = pattern._domain
        version = pattern._version
        self._patterns.setdefault(domain, {})[version] = pattern

    def get_pattern(self, domain: str, version: Optional[str] = None) -> KnowledgePattern:
        if domain not in self._patterns:
            raise KnowledgeNotFoundError(
                pattern_name=domain,
                fact_name="*",
                suggestion=f"Domain '{domain}' not found in knowledge base.",
            )
        versions = self._patterns[domain]
        if version is not None:
            if version not in versions:
                raise KnowledgeNotFoundError(
                    pattern_name=f"{domain}@{version}",
                    fact_name="*",
                    suggestion=f"Version '{version}' not found for domain '{domain}'.",
                )
            return versions[version]
        return list(versions.values())[-1]

    def query(self, domain: str, fact: str, version: Optional[str] = None) -> Any:
        return self.get_pattern(domain, version).get_value(fact)

    @property
    def domains(self) -> List[str]:
        return list(self._patterns.keys())

    @property
    def stats(self) -> Dict[str, Any]:
        total_facts = 0
        total_patterns = 0
        for versions in self._patterns.values():
            total_patterns += len(versions)
            for pattern in versions.values():
                total_facts += len(pattern.facts)
        return {
            "name": self._name,
            "domains": len(self._patterns),
            "total_patterns": total_patterns,
            "total_facts": total_facts,
        }
