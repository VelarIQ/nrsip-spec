"""NIF governance registry and certification stubs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


class CertificationLevel(str, Enum):
    BASIC = "BASIC"
    STANDARD = "STANDARD"
    ADVANCED = "ADVANCED"
    PREMIUM = "PREMIUM"


@dataclass(frozen=True)
class ProtocolVersion:
    major: int = 1
    minor: int = 0
    patch: int = 0

    @property
    def version_string(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass
class NIFCertification:
    provider_id: str
    provider_name: str
    level: CertificationLevel
    test_results: Dict[str, object]
    auditor: str = ""
    active: bool = True


@dataclass
class AddressAllocation:
    provider_id: str
    provider_name: str
    prefix: str
    region: str = ""
    active: bool = True


@dataclass(frozen=True)
class NIFSpec:
    spec_id: str
    title: str
    description: str = ""
    requirements: List[str] | None = None


# compatibility globals for legacy imports
IP_REGISTRY: Dict[str, NIFCertification] = {}
SPEC_REGISTRY: Dict[str, NIFSpec] = {}
ADDRESS_REGISTRY: Dict[str, AddressAllocation] = {}


class NIFGovernance:
    def __init__(self) -> None:
        self.current_version = ProtocolVersion()

    def register_spec(self, spec_id: str, title: str, description: str = "",
                     requirements: Optional[List[str]] = None) -> NIFSpec:
        spec = NIFSpec(
            spec_id=spec_id,
            title=title,
            description=description,
            requirements=requirements or [],
        )
        SPEC_REGISTRY[spec_id] = spec
        return spec

    def get_spec(self, spec_id: str) -> Optional[NIFSpec]:
        return SPEC_REGISTRY.get(spec_id)

    def certify_provider(
        self,
        provider_id: str,
        provider_name: str,
        level: CertificationLevel = CertificationLevel.BASIC,
        test_results: Optional[Dict[str, object]] = None,
        auditor: str = "",
    ) -> NIFCertification:
        cert = NIFCertification(
            provider_id=provider_id,
            provider_name=provider_name,
            level=level,
            test_results=test_results or {},
            auditor=auditor,
            active=True,
        )
        IP_REGISTRY[provider_id] = cert
        return cert

    def is_provider_certified(self, provider_id: str) -> bool:
        cert = IP_REGISTRY.get(provider_id)
        return bool(cert and cert.active)

    def allocate_address_block(
        self,
        provider_id: str,
        provider_name: str,
        prefix: str,
        region: str = "",
    ) -> AddressAllocation:
        alloc = AddressAllocation(
            provider_id=provider_id,
            provider_name=provider_name,
            prefix=prefix,
            region=region,
            active=True,
        )
        ADDRESS_REGISTRY[provider_id] = alloc
        return alloc

    def get_address_block(self, provider_id: str) -> Optional[AddressAllocation]:
        return ADDRESS_REGISTRY.get(provider_id)
