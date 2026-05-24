"""NRSIP Three-Layer Signal Compression.

Neuromorphic locality: raw neuron activations NEVER leave the local GPU.
Only compact routing packets cross the network.

Layer 0: Raw Activations (GPU-local)
  active_k neuron IDs + similarity scores.
  Default: 100 active (800B). Production: 111K active (~888KB).
  Lives in GPU memory, dies after T0 routing.

Layer 1: Activation Digest (~2 KB, instance-local)
  Domain distribution + top-k compressed + signature hash.
  Shared between T0 and lobes within ONE instance.
  440x compression from L0 at production scale.

Layer 2: Routing Packet (~128 bytes, NETWORK)
  Tier + domain + confidence + query_hash + h_score + processing_mode.
  The ONLY thing that crosses NRSIP.
  6,937x compression from L0 at production scale.

Traffic at 6,433 RPS × 3 instances (production 111K active):
  Without locality: ~16 GB/sec  (network dies)
  With L1 only:     ~37 MB/sec  (manageable)
  With L2 only:     ~2.4 MB/sec (trivial — less than 1080p video)

Patent-covered: Three-layer signal compression, neuromorphic locality principle.
"""

from __future__ import annotations

import hashlib
import struct
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple


PRODUCTION_TOTAL_NEURONS = 20_000_000_000   # 20B — production spec
PRODUCTION_ACTIVE_K = 20_000_000            # 0.1% sparsity — production spec

TOTAL_NEURONS = 10_000_000               # Runtime default (full spec via PRODUCTION_*)
ACTIVE_K = 10_000                        # Runtime default (full spec via PRODUCTION_*)
L0_SIZE_BYTES = ACTIVE_K * 8             # Scales with active_k
L1_SIZE_BYTES = 2_048                    # ~2 KB (fixed digest format)
L2_SIZE_BYTES = 128                      # ~128 bytes (fixed routing packet)

COMPRESSION_L0_TO_L1 = PRODUCTION_ACTIVE_K * 8 / L1_SIZE_BYTES   # ~440x at production scale
COMPRESSION_L0_TO_L2 = PRODUCTION_ACTIVE_K * 8 / L2_SIZE_BYTES   # ~6,937x at production scale


class SignalLayer(IntEnum):
    RAW = 0
    DIGEST = 1
    PACKET = 2


# ─── Layer 0: Raw Activations (GPU-local) ───────────────────────────

@dataclass
class RawActivation:
    """Layer 0 — raw neuron firing pattern. NEVER leaves the instance."""
    active_neuron_ids: List[int]
    similarities: Dict[int, float]
    domain_signals: Dict[str, int]
    total_neurons: int = TOTAL_NEURONS  # Defaults to scaled-down; override for production
    query_hash: str = ""
    created_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    @property
    def active_count(self) -> int:
        return len(self.active_neuron_ids)

    @property
    def sparsity(self) -> float:
        return self.active_count / self.total_neurons if self.total_neurons > 0 else 0.0

    @property
    def estimated_bytes(self) -> int:
        return self.active_count * 8

    @property
    def activation_signature(self) -> str:
        id_bytes = b"".join(struct.pack(">I", nid) for nid in sorted(self.active_neuron_ids))
        return hashlib.sha256(id_bytes).hexdigest()

    def compress_to_digest(self) -> "ActivationDigest":
        """L0 → L1: 440x compression. Discard individual neuron IDs."""
        total = sum(self.domain_signals.values()) or 1
        domain_dist = {d: c / total for d, c in self.domain_signals.items()}

        top_signals = sorted(self.similarities.items(), key=lambda x: x[1], reverse=True)[:10]

        mean_sim = sum(self.similarities.values()) / max(len(self.similarities), 1)
        max_sim = max(self.similarities.values()) if self.similarities else 0.0

        return ActivationDigest(
            signature=self.activation_signature,
            query_hash=self.query_hash,
            active_count=self.active_count,
            total_neurons=self.total_neurons,
            sparsity=self.sparsity,
            domain_distribution=domain_dist,
            top_signals=top_signals,
            mean_similarity=mean_sim,
            max_similarity=max_sim,
            created_at_ms=self.created_at_ms,
        )


# ─── Layer 1: Activation Digest (instance-local) ────────────────────

@dataclass
class ActivationDigest:
    """Layer 1 — compressed digest shared between T0 and lobes. ~2 KB."""
    signature: str
    query_hash: str
    active_count: int
    total_neurons: int
    sparsity: float
    domain_distribution: Dict[str, float]
    top_signals: List[Tuple[int, float]]
    mean_similarity: float
    max_similarity: float
    created_at_ms: int = 0

    @property
    def estimated_bytes(self) -> int:
        return L1_SIZE_BYTES

    @property
    def primary_domain(self) -> Optional[str]:
        if not self.domain_distribution:
            return None
        return max(self.domain_distribution, key=self.domain_distribution.get)

    def to_routing_packet(
        self,
        tier: str = "T1",
        processing_mode: str = "DETERMINISTIC",
        confidence: float = 0.0,
        h_score: float = 0.0,
        h_verdict: str = "pending",
        instance_id: str = "",
    ) -> "RoutingPacket":
        """L1 → L2: total 6,937x compression from raw. ~128 bytes."""
        return RoutingPacket(
            version=1,
            query_hash=self.query_hash,
            activation_signature=self.signature[:16],
            tier=tier,
            processing_mode=processing_mode,
            domain=self.primary_domain or "general",
            confidence=confidence,
            h_score=h_score,
            h_verdict=h_verdict,
            lobes_mask=self._domain_to_lobes_mask(),
            instance_id=instance_id,
            timestamp_ms=self.created_at_ms or int(time.time() * 1000),
            sequence=0,
            flags=0,
        )

    def _domain_to_lobes_mask(self) -> int:
        """Map domain distribution to a bitmask of active lobes."""
        mask = 0
        for domain in self.domain_distribution:
            if domain in ("language", "text", "general"):
                mask |= 0x01  # Linguistic
            if domain in ("logic", "reasoning", "legal"):
                mask |= 0x02  # Logical
            if domain in ("math", "numerical", "financial"):
                mask |= 0x04  # Mathematical
            if domain in ("spatial", "geometric", "engineering"):
                mask |= 0x08  # Spatial
            if domain in ("temporal", "sequence", "causal"):
                mask |= 0x10  # Temporal
            if domain in ("creative", "art", "brainstorm"):
                mask |= 0x20  # Creative
        return mask or 0x01  # Default: Linguistic


# ─── Layer 2: Routing Packet (NETWORK) ──────────────────────────────

@dataclass
class RoutingPacket:
    """Layer 2 — the ONLY thing that crosses NRSIP. ~128 bytes.

    Packet structure (128 bytes):
      version          : uint8   (1 byte)
      query_hash       : 32 bytes (SHA-256)
      activation_sig   : 16 bytes (truncated signature)
      tier             : uint8   (1 byte: T1=1, T2=2, T3=3, T4=4)
      processing_mode  : uint8   (1 byte: DET=0, PROB=1, HYB=2)
      domain           : 2 bytes (domain code)
      confidence       : uint16  (2 bytes, fixed-point)
      h_score          : uint16  (2 bytes, fixed-point)
      h_verdict        : uint8   (1 byte)
      lobes_mask       : uint8   (1 byte, bitmask of active lobes)
      instance_id      : 16 bytes
      timestamp_ms     : uint64  (8 bytes)
      sequence         : uint32  (4 bytes)
      flags            : uint32  (4 bytes)
      reserved         : padding to 128 bytes
    """
    version: int
    query_hash: str
    activation_signature: str
    tier: str
    processing_mode: str
    domain: str
    confidence: float
    h_score: float
    h_verdict: str
    lobes_mask: int
    instance_id: str
    timestamp_ms: int
    sequence: int
    flags: int

    @property
    def estimated_bytes(self) -> int:
        return L2_SIZE_BYTES

    @property
    def tier_rank(self) -> int:
        return {"T1": 1, "T2": 2, "T3": 3, "T4": 4}.get(self.tier, 0)

    def serialize(self) -> bytes:
        """Serialize to wire format (~128 bytes)."""
        mode_map = {"DETERMINISTIC": 0, "PROBABILISTIC": 1, "HYBRID": 2}
        verdict_map = {"validated": 0, "acceptable": 1, "suspicious": 2, "hallucination": 3, "pending": 4}

        qhash = bytes.fromhex(self.query_hash[:64]) if len(self.query_hash) >= 64 else hashlib.sha256(self.query_hash.encode()).digest()
        asig = bytes.fromhex(self.activation_signature[:32]) if len(self.activation_signature) >= 32 else hashlib.sha256(self.activation_signature.encode()).digest()[:16]
        iid = self.instance_id.encode("utf-8")[:16].ljust(16, b"\x00")

        return struct.pack(
            ">B 32s 16s B B 2s H H B B 16s Q I I",
            self.version,
            qhash,
            asig,
            self.tier_rank,
            mode_map.get(self.processing_mode, 2),
            self.domain[:2].encode("utf-8").ljust(2, b"\x00"),
            int(self.confidence * 65535),
            int(self.h_score * 65535),
            verdict_map.get(self.h_verdict, 4),
            self.lobes_mask,
            iid,
            self.timestamp_ms,
            self.sequence,
            self.flags,
        )

    @classmethod
    def deserialize(cls, data: bytes) -> "RoutingPacket":
        """Deserialize from wire format."""
        mode_names = {0: "DETERMINISTIC", 1: "PROBABILISTIC", 2: "HYBRID"}
        verdict_names = {0: "validated", 1: "acceptable", 2: "suspicious", 3: "hallucination", 4: "pending"}
        tier_names = {1: "T1", 2: "T2", 3: "T3", 4: "T4"}

        parts = struct.unpack(">B 32s 16s B B 2s H H B B 16s Q I I", data[:96])
        return cls(
            version=parts[0],
            query_hash=parts[1].hex(),
            activation_signature=parts[2].hex(),
            tier=tier_names.get(parts[3], "T1"),
            processing_mode=mode_names.get(parts[4], "HYBRID"),
            domain=parts[5].decode("utf-8").rstrip("\x00"),
            confidence=parts[6] / 65535,
            h_score=parts[7] / 65535,
            h_verdict=verdict_names.get(parts[8], "pending"),
            lobes_mask=parts[9],
            instance_id=parts[10].decode("utf-8").rstrip("\x00"),
            timestamp_ms=parts[11],
            sequence=parts[12],
            flags=parts[13],
        )


# ─── Media Variant ───────────────────────────────────────────────────

@dataclass
class MediaRoutingPacket(RoutingPacket):
    """160-byte variant for media routing. Extra 32 bytes for content metadata."""
    content_hash: str = ""
    modality: str = "text"
    content_size_bytes: int = 0

    @property
    def estimated_bytes(self) -> int:
        return 160


# ─── Compression Statistics ──────────────────────────────────────────

def compression_stats(rps: int = 6433, instances: int = 3) -> Dict[str, Any]:
    """Calculate network traffic at given RPS and instance count."""
    total_rps = rps * instances
    return {
        "rps_per_instance": rps,
        "instances": instances,
        "total_rps": total_rps,
        "without_locality_mbps": round(total_rps * L0_SIZE_BYTES / 1_000_000, 1),
        "with_l1_only_mbps": round(total_rps * L1_SIZE_BYTES / 1_000_000, 1),
        "with_l2_only_mbps": round(total_rps * L2_SIZE_BYTES / 1_000_000, 1),
        "compression_l0_to_l1": f"{COMPRESSION_L0_TO_L1:.0f}x",
        "compression_l0_to_l2": f"{COMPRESSION_L0_TO_L2:.0f}x",
    }
