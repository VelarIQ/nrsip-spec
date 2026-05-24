"""NRSIP IPv6 Neuron Addressing — 2620:be1a::/32.

Every neuron in the NRS network receives a globally routable IPv6 address
encoding provider, region, crease, and neuron ID within a standard /32 allocation.

The IPv6 overlay is identity/catalog metadata — packet routing between NRS
services uses ``node_id`` strings via the service mesh, not L3 overlay routing.
An optional IPv4 mapping (``ipv4_overlay_from_ipv6``) provides a deterministic
``10.200.x.x`` address derived from the IPv6 for legacy compatibility metadata.

Address format:
  2620:be1a:PPPP:RRRR:CCCC:CCCC:NNNN:NNNN
  ├── 2620:be1a       = VelarIQ allocation (/32)  ("vela" → b=v, e=e, 1=l, a=a)
  ├── PPPP            = Provider ID (16 bits → 65,536 providers)
  ├── RRRR            = Region ID  (16 bits → 65,536 regions)
  ├── CCCC:CCCC       = Crease/domain ID (32 bits → 4B domains)
  └── NNNN:NNNN       = Neuron ID  (32 bits → 4B neurons per crease)

Total addressable: ~1.2 × 10^24 neurons within the /32 allocation.
Each /48 (region) supports ~281 trillion individually addressable neurons.

Standard networking tools work natively: ping, traceroute, firewalls, Wireshark.

Region IDs (from global deployment docs):
  0x0001 = ME-GULF      2620:be1a:0001::/48
  0x0002 = NA-EAST      2620:be1a:0002::/48
  0x0003 = APAC         2620:be1a:0003::/48
  0x0004 = EU-WEST      2620:be1a:0004::/48
  0x0005 = NA-WEST      2620:be1a:0005::/48
  0x0006 = LATAM        2620:be1a:0006::/48
  0x0007 = AFRICA       2620:be1a:0007::/48

Patent-covered: IPv6 neuron addressing, provider/region/crease/neuron encoding.
"""

from __future__ import annotations

import ipaddress
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Optional, Tuple, Union


PREFIX_NETWORK = ipaddress.IPv6Network("2620:be1a::/32")
VELA_PREFIX_HIGH = 0x2620_BE1A  # 2620:be1a — "vela" mapped: v→b, e→e, l→1, a→a


class NRSIPRegion(IntEnum):
    ME_GULF = 0x0001
    NA_EAST = 0x0002
    APAC = 0x0003
    EU_WEST = 0x0004
    NA_WEST = 0x0005
    LATAM = 0x0006
    AFRICA = 0x0007


REGION_NAMES: Dict[int, str] = {
    NRSIPRegion.ME_GULF: "me-gulf",
    NRSIPRegion.NA_EAST: "na-east",
    NRSIPRegion.APAC: "apac",
    NRSIPRegion.EU_WEST: "eu-west",
    NRSIPRegion.NA_WEST: "na-west",
    NRSIPRegion.LATAM: "latam",
    NRSIPRegion.AFRICA: "africa",
}

REGION_BY_NAME: Dict[str, int] = {v: k for k, v in REGION_NAMES.items()}


@dataclass(frozen=True)
class NeuronAddress:
    """Parsed NRSIP IPv6 neuron address."""
    provider_id: int   # 16-bit
    region_id: int     # 16-bit
    crease_id: int     # 32-bit
    neuron_id: int     # 32-bit

    @property
    def ipv6(self) -> ipaddress.IPv6Address:
        high = (VELA_PREFIX_HIGH << 96) | (self.provider_id << 80) | (self.region_id << 64)
        low = (self.crease_id << 32) | self.neuron_id
        return ipaddress.IPv6Address(high | low)

    @property
    def ipv6_str(self) -> str:
        return str(self.ipv6)

    @property
    def region_name(self) -> str:
        return REGION_NAMES.get(self.region_id, f"region-{self.region_id:#06x}")

    @property
    def prefix_48(self) -> str:
        """The /48 regional prefix for this address."""
        return f"2620:be1a:{self.provider_id:04x}:{self.region_id:04x}::/48"

    def in_allocation(self) -> bool:
        addr_int = int(self.ipv6)
        return (addr_int >> 96) == VELA_PREFIX_HIGH


def encode_neuron_address(
    provider_id: int,
    region_id: int,
    crease_id: int,
    neuron_id: int,
) -> NeuronAddress:
    if not (0 <= provider_id <= 0xFFFF):
        raise ValueError(f"provider_id must be 16-bit, got {provider_id}")
    if not (0 <= region_id <= 0xFFFF):
        raise ValueError(f"region_id must be 16-bit, got {region_id}")
    if not (0 <= crease_id <= 0xFFFFFFFF):
        raise ValueError(f"crease_id must be 32-bit, got {crease_id}")
    if not (0 <= neuron_id <= 0xFFFFFFFF):
        raise ValueError(f"neuron_id must be 32-bit, got {neuron_id}")
    return NeuronAddress(provider_id, region_id, crease_id, neuron_id)


def decode_neuron_address(addr: ipaddress.IPv6Address) -> NeuronAddress:
    """Decode an IPv6 address back into its NRSIP components."""
    n = int(addr)
    prefix = (n >> 96) & 0xFFFFFFFF
    if prefix != VELA_PREFIX_HIGH:
        raise ValueError(f"Address {addr} is not in the NRSIP allocation (expected 2620:be1a::/32)")
    provider_id = (n >> 80) & 0xFFFF
    region_id = (n >> 64) & 0xFFFF
    crease_id = (n >> 32) & 0xFFFFFFFF
    neuron_id = n & 0xFFFFFFFF
    return NeuronAddress(provider_id, region_id, crease_id, neuron_id)


def decode_from_string(addr_str: str) -> NeuronAddress:
    return decode_neuron_address(ipaddress.IPv6Address(addr_str))


# ─── Entity-Level Addressing ────────────────────────────────────────

@dataclass(frozen=True)
class EntityAddress:
    """NRSIP entity address — not neuron-level, but instance/user/service level.

    Uses the same /32 prefix but with crease=0 and neuron=entity_id.
    """
    provider_id: int
    region_id: int
    entity_id: int

    @property
    def ipv6(self) -> ipaddress.IPv6Address:
        return encode_neuron_address(self.provider_id, self.region_id, 0, self.entity_id).ipv6

    @property
    def ipv6_str(self) -> str:
        return str(self.ipv6)


def allocate_entity_address(provider_id: int, region_id: int, entity_id: int) -> EntityAddress:
    return EntityAddress(provider_id, region_id, entity_id)


# ─── VLTIP Memory Addressing ────────────────────────────────────────

@dataclass(frozen=True)
class VLTIPAddress:
    """VLT memory cell address for cross-instance citations.

    Format: A:L{layer}:{domain}:0x{cell_id}
    Example: A:L4:med:0x1A3F
    """
    layer: int       # 1-4
    domain: str
    cell_id: int

    @property
    def canonical(self) -> str:
        return f"A:L{self.layer}:{self.domain}:0x{self.cell_id:04X}"

    @classmethod
    def parse(cls, addr_str: str) -> "VLTIPAddress":
        parts = addr_str.split(":")
        if len(parts) != 4 or parts[0] != "A":
            raise ValueError(f"Invalid VLTIP address: {addr_str}")
        layer = int(parts[1][1:])
        domain = parts[2]
        cell_id = int(parts[3], 16)
        return cls(layer=layer, domain=domain, cell_id=cell_id)


# ─── Address Space Statistics ────────────────────────────────────────

def address_space_stats() -> Dict[str, int]:
    """Return statistics about the NRSIP address space."""
    return {
        "total_providers": 2**16,
        "total_regions": 2**16,
        "creases_per_region": 2**32,
        "neurons_per_crease": 2**32,
        "neurons_per_region": 2**64,  # 281 trillion
        "total_addressable": 2**96,   # ~1.2 × 10^24 within /32
    }


# ─── IPv4 Legacy Compatibility Mapping ──────────────────────────────

def ipv4_overlay_from_ipv6(ipv6_addr: Union[str, ipaddress.IPv6Address]) -> str:
    """Derive a deterministic legacy IPv4 overlay from an NRSIP IPv6 address.

    Maps into the ``10.200.x.x`` private range using a SHA-256 hash of the
    full IPv6 address.  This is metadata-only — no L3 routing is performed
    over the IPv4 overlay.
    """
    import hashlib
    digest = hashlib.sha256(str(ipv6_addr).encode()).digest()
    return f"10.200.{digest[0]}.{digest[1]}"
