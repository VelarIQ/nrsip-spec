"""NRSIP Federated Registry Hierarchy — DNS-Modeled Discovery.

Three-level hierarchy analogous to DNS:

  1. Root Registries — maintain global provider list and address block allocations.
     Americas (ns1.neuralinternet.org), EMEA (ns2), APAC (ns3).

  2. Provider Registries — maintain instance inventories within their allocation,
     including domain capabilities, load metrics, and trust scores.

  3. Local Caches — cache recent lookups with configurable TTL, reducing registry
     traffic to near-zero for steady-state operation.

Query resolution: local cache → provider registry → root registry.
Responses include instance addresses, load metrics, and trust scores
for client-side routing decisions.

Registry protocol uses NRSIP control-plane packets (128 bytes each).

Patent-covered: Federated registry, DNS-modeled discovery, provider registries.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RegistryEntry:
    """An entry in any level of the registry hierarchy."""
    entity_id: str
    entity_type: str           # nrs_instance, user, application, service
    provider: str
    region: str
    nrsip_address: str
    capabilities: List[str] = field(default_factory=list)  # domain capabilities
    load_pct: float = 0.0
    trust_score: float = 0.0
    alive: bool = True
    last_heartbeat_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderBlock:
    """Provider allocation in the root registry."""
    provider_id: str
    provider_name: str
    address_prefix: str     # e.g., 2620:be1a:0001::/48
    regions: List[str]
    registry_url: str
    registered_at_ms: int = 0


# ─── Local Cache (Level 3) ──────────────────────────────────────────

class LocalRegistryCache:
    """Local cache with configurable TTL, reducing registry traffic to near-zero."""

    def __init__(self, capacity: int = 10000, default_ttl_ms: int = 300_000):
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._capacity = capacity
        self._default_ttl_ms = default_ttl_ms
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[List[RegistryEntry]]:
        cached = self._cache.get(key)
        if cached is None:
            self._misses += 1
            return None
        if int(time.time() * 1000) - cached["stored_at_ms"] > cached["ttl_ms"]:
            del self._cache[key]
            self._misses += 1
            return None
        self._cache.move_to_end(key)
        self._hits += 1
        return cached["entries"]

    def put(self, key: str, entries: List[RegistryEntry],
            ttl_ms: Optional[int] = None) -> None:
        if len(self._cache) >= self._capacity:
            self._cache.popitem(last=False)
        self._cache[key] = {
            "entries": entries,
            "stored_at_ms": int(time.time() * 1000),
            "ttl_ms": ttl_ms or self._default_ttl_ms,
        }

    def invalidate(self, key: str) -> None:
        self._cache.pop(key, None)

    def clear(self) -> None:
        self._cache.clear()

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    @property
    def size(self) -> int:
        return len(self._cache)


# ─── Provider Registry (Level 2) ────────────────────────────────────

class ProviderRegistry:
    """Provider-level registry maintaining instance inventory.

    Tracks domain capabilities, load metrics, trust scores for
    all instances within this provider's allocation.
    """

    def __init__(self, provider_id: str, provider_name: str, address_prefix: str):
        self.provider_id = provider_id
        self.provider_name = provider_name
        self.address_prefix = address_prefix
        self._entries: Dict[str, RegistryEntry] = {}

    def register(self, entry: RegistryEntry) -> None:
        self._entries[entry.entity_id] = entry

    def deregister(self, entity_id: str) -> None:
        self._entries.pop(entity_id, None)

    def heartbeat(self, entity_id: str, load_pct: float = 0.0,
                  trust_score: Optional[float] = None) -> None:
        entry = self._entries.get(entity_id)
        if entry:
            entry.last_heartbeat_ms = int(time.time() * 1000)
            entry.load_pct = load_pct
            entry.alive = True
            if trust_score is not None:
                entry.trust_score = trust_score

    def discover(
        self,
        capability: Optional[str] = None,
        region: Optional[str] = None,
        min_trust_score: float = 0.0,
        max_load_pct: float = 100.0,
        alive_only: bool = True,
    ) -> List[RegistryEntry]:
        """Find instances matching criteria."""
        results = []
        for entry in self._entries.values():
            if alive_only and not entry.alive:
                continue
            if capability and capability not in entry.capabilities:
                continue
            if region and entry.region != region:
                continue
            if entry.trust_score < min_trust_score:
                continue
            if entry.load_pct > max_load_pct:
                continue
            results.append(entry)
        return sorted(results, key=lambda e: (-e.trust_score, e.load_pct))

    def count(self) -> int:
        return len(self._entries)


# ─── Root Registry (Level 1) ────────────────────────────────────────

class RootRegistry:
    """Root registry maintaining global provider list and address allocations.

    Analogous to root DNS servers.
    Three root registries: Americas, EMEA, APAC.
    """

    ROOT_SERVERS = {
        "americas": "ns1.neuralinternet.org",
        "emea": "ns2.neuralinternet.org",
        "apac": "ns3.neuralinternet.org",
    }

    def __init__(self, root_id: str = "americas"):
        self.root_id = root_id
        self.root_hostname = self.ROOT_SERVERS.get(root_id, "ns1.neuralinternet.org")
        self._providers: Dict[str, ProviderBlock] = {}
        self._provider_registries: Dict[str, ProviderRegistry] = {}

    def register_provider(self, block: ProviderBlock,
                          registry: ProviderRegistry) -> None:
        self._providers[block.provider_id] = block
        self._provider_registries[block.provider_id] = registry

    def get_provider_registry(self, provider_id: str) -> Optional[ProviderRegistry]:
        return self._provider_registries.get(provider_id)

    def resolve(
        self,
        capability: Optional[str] = None,
        region: Optional[str] = None,
        min_trust_score: float = 0.0,
    ) -> List[RegistryEntry]:
        """Resolve a query across all provider registries."""
        results = []
        for registry in self._provider_registries.values():
            results.extend(registry.discover(
                capability=capability,
                region=region,
                min_trust_score=min_trust_score,
            ))
        return sorted(results, key=lambda e: (-e.trust_score, e.load_pct))

    def list_providers(self) -> List[ProviderBlock]:
        return list(self._providers.values())

    def provider_count(self) -> int:
        return len(self._providers)


# ─── Federated Resolver ─────────────────────────────────────────────

class FederatedResolver:
    """Three-level resolution: local cache → provider registry → root registry."""

    def __init__(self, root: RootRegistry, local_cache: Optional[LocalRegistryCache] = None):
        self._root = root
        self._cache = local_cache or LocalRegistryCache()

    def resolve(
        self,
        capability: Optional[str] = None,
        region: Optional[str] = None,
        min_trust_score: float = 0.0,
    ) -> List[RegistryEntry]:
        cache_key = f"{capability or '*'}:{region or '*'}:{min_trust_score}"

        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        results = self._root.resolve(
            capability=capability,
            region=region,
            min_trust_score=min_trust_score,
        )

        self._cache.put(cache_key, results)
        return results

    @property
    def cache_hit_rate(self) -> float:
        return self._cache.hit_rate
