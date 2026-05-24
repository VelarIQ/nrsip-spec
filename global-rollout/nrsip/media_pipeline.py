"""NRSIP Media & Streaming Pipeline.

Seven modalities: text, image, video, audio, document, 3D mesh, sensor.

Media Processing
────────────────
Raw media arrives at an NRS instance and is processed LOCAL-ONLY:

  Raw media → MediaProcessor (GPU) → MediaDigest (~4KB)
           → BinaryNeuronBank.activate() (same as text)
           → RoutingPacket (128B) + ContentRef (32B) = 160B on NRSIP

The raw media (5 MB image, 150 MB video, etc.) never crosses NRSIP.
Only the 160-byte MediaRoutingPacket is transmitted.

Three-Plane Architecture
────────────────────────
  CONTROL PLANE (NRSIP):  128–160 byte routing packets
  DATA PLANE (storage):   bulk media at rest (S3/GCS/Azure Blob)
  STREAM PLANE (live):    SRT/RTMP ingest → ABR → HLS/DASH → CDN

Streaming
─────────
  Live stream → Segmenter (2–6 sec)
       ├──→ Stream Plane: transcode + CDN  (raw bytes, high BW)
       └──→ NRS Tap: keyframe → MediaProcessor → validate
            └── RoutingPacket (160B) → NRSIP

  Up to 8K@60fps; 1 keyframe per segment validated.
  0.25 RPS per stream (4-second segments).
  100 streams use < 1% of NRS capacity (6,433 RPS).

Traffic Math (media-heavy workload, per instance)
─────────────────────────────────────────────────
  50% text (3,217 × 128B) + 50% media (3,216 × 160B) = 904 KB/s
  3 instances = 2.7 MB/s.  A 1 Gbps link handles 125 MB/s.

  Data plane with 92.4% PVS cache: 244 fetches/s × 5 MB = 1.2 GB/s
  Single NVMe SSD handles 3.5 GB/s.  Covered.

Resolution Ladder
─────────────────
  480p   640×480     1.5 Mbps (H.265)    0.8 Mbps (H.266)
  720p   1280×720    3 Mbps               1.5 Mbps
  1080p  1920×1080   8 Mbps               4 Mbps
  1440p  2560×1440   16 Mbps              8 Mbps
  2160p  3840×2160   35 Mbps              18 Mbps
  4320p  7680×4320   80 Mbps              40 Mbps
  8640p  15360×8640  200 Mbps             100 Mbps

Patent-covered: Media pipeline, 7 modalities, stream plane, MediaDigest.
"""

from __future__ import annotations

import hashlib
import logging
import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("nrsip.media_pipeline")


# ═══════════════════════════════════════════════════════════════════════════════
#  Modality Types
# ═══════════════════════════════════════════════════════════════════════════════

class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    DOCUMENT = "document"
    MESH_3D = "3d_mesh"
    SENSOR = "sensor"


class MediaBackendMode(Enum):
    """Feature extraction backend: real adapter or deterministic simulation."""
    SIMULATED = "simulated"
    ADAPTER = "adapter"


MODALITY_SPECS: Dict[Modality, Dict[str, Any]] = {
    Modality.TEXT: {
        "max_size_mb": 10,
        "compression": "utf-8",
        "validation_rps": 6433,
        "raw_size_avg": 200,
        "feature_dim": 768,
        "extraction_method": "tokenizer + embedding",
        "gpu_ms": 2,
        "entities": ["tokens", "intent", "entities"],
    },
    Modality.IMAGE: {
        "max_size_mb": 100,
        "compression": "webp/avif",
        "validation_rps": 500,
        "raw_size_avg": 5_000_000,
        "feature_dim": 768,
        "extraction_method": "CNN/ViT → 2048-d → 768-d projection",
        "gpu_ms": 15,
        "entities": ["objects", "text_ocr", "scene", "faces_count"],
    },
    Modality.VIDEO: {
        "max_size_mb": 10_000,
        "compression": "h265/av1",
        "validation_rps": 0.25,
        "raw_size_avg": 150_000_000,
        "feature_dim": 768,
        "extraction_method": "keyframes (1/sec) → ViT → temporal pool → 768-d",
        "gpu_ms": 200,
        "entities": ["keyframes", "scenes", "actions", "objects", "speech"],
    },
    Modality.AUDIO: {
        "max_size_mb": 500,
        "compression": "opus/flac",
        "validation_rps": 10,
        "raw_size_avg": 1_500_000,
        "feature_dim": 768,
        "extraction_method": "mel spectrogram → audio encoder → 768-d",
        "gpu_ms": 50,
        "entities": ["transcription", "speaker_count", "events", "language"],
    },
    Modality.DOCUMENT: {
        "max_size_mb": 200,
        "compression": "zstd",
        "validation_rps": 100,
        "raw_size_avg": 10_000_000,
        "feature_dim": 768,
        "extraction_method": "layout analysis + OCR + structure → 768-d",
        "gpu_ms": 100,
        "entities": ["pages", "tables", "figures", "headings", "text_blocks"],
    },
    Modality.MESH_3D: {
        "max_size_mb": 1000,
        "compression": "draco",
        "validation_rps": 50,
        "raw_size_avg": 50_000_000,
        "feature_dim": 768,
        "extraction_method": "point cloud → 3D encoder → 768-d",
        "gpu_ms": 300,
        "entities": ["vertices", "topology", "bounding_box", "volume"],
    },
    Modality.SENSOR: {
        "max_size_mb": 50,
        "compression": "protobuf",
        "validation_rps": 1000,
        "raw_size_avg": 500_000,
        "feature_dim": 768,
        "extraction_method": "windowed FFT → frequency features → 768-d",
        "gpu_ms": 10,
        "entities": ["channels", "anomalies", "frequency_peaks", "baseline_deviation"],
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Content Reference (Data-Plane Pointer)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ContentRef:
    """Pointer to raw media on the DATA PLANE.

    32 bytes on the wire (SHA-256 content hash).  The actual media
    lives in S3/GCS/Azure Blob/NVMe cache — never in a routing packet.
    """
    content_hash: str
    modality: Modality
    size_bytes: int
    storage_uri: str = ""
    cached_locally: bool = True

    @property
    def wire_size(self) -> int:
        return 32

    def to_bytes(self) -> bytes:
        """Compact binary for NRSIP frame extension."""
        return self.content_hash[:32].encode("utf-8").ljust(32, b"\x00")

    @classmethod
    def from_raw(cls, raw_bytes: bytes, modality: Modality) -> ContentRef:
        """Create a content reference from raw media bytes."""
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        return cls(
            content_hash=content_hash,
            modality=modality,
            size_bytes=len(raw_bytes),
            cached_locally=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Media Digest (~4 KB, instance-local)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class MediaEntity:
    """An entity detected in media content."""
    entity_type: str
    label: str
    confidence: float
    bounding_box: Optional[Dict[str, float]] = None
    timestamp_ms: Optional[int] = None


@dataclass
class MediaFeature:
    """A feature extracted from media content."""
    feature_type: str
    value: Any
    confidence: float


@dataclass
class MediaDigest:
    """Compressed representation of processed media.  LOCAL only, ~4 KB.

    Feature embedding (768-d × 4 B = 3 KB) + entities (~500 B) +
    text (~500 B).  Feeds into BinaryNeuronBank identically to a
    text query embedding — the neuron bank sees a 768-d vector and
    fires the same deterministic activation regardless of modality.
    """
    # Core fields (from media.py)
    modality: Modality
    content_ref: ContentRef
    feature_embedding: List[float]
    entities: Dict[str, Any]
    extracted_text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    extraction_time_ms: float = 0.0
    created_at: float = field(default_factory=time.time)

    # Compatibility fields carried from global-rollout schema
    digest_id: str = ""
    content_size_bytes: int = 0
    duration_ms: Optional[int] = None
    resolution: Optional[str] = None
    frame_rate: Optional[float] = None
    structured_entities: List[MediaEntity] = field(default_factory=list)
    features: List[MediaFeature] = field(default_factory=list)
    domain: str = "general"
    language: str = "en"
    instance_id: str = ""

    def __post_init__(self) -> None:
        if not self.content_size_bytes and self.content_ref:
            self.content_size_bytes = self.content_ref.size_bytes

    @property
    def content_hash(self) -> str:
        return self.content_ref.content_hash

    @property
    def estimated_bytes(self) -> int:
        """~4 KB: 3 KB embedding + 500 B entities + 500 B text."""
        return len(self.feature_embedding) * 4 + 1024

    @property
    def has_text_path(self) -> bool:
        """Whether this media also has extractable text (dual-path)."""
        return len(self.extracted_text) > 0

    def to_query_embedding(self) -> List[float]:
        """Return the feature vector that feeds into BinaryNeuronBank.

        Regardless of modality the neuron bank receives a 768-d float
        vector and runs the same cosine-sim → argmax → binary-mask
        pipeline.
        """
        return self.feature_embedding

    def to_routing_metadata(self) -> Dict[str, Any]:
        return {
            "modality": self.modality.value,
            "content_hash": self.content_ref.content_hash[:32],
            "content_size": self.content_ref.size_bytes,
            "entity_count": len(self.entities),
            "domain": self.domain,
        }

    def __repr__(self) -> str:
        entities_count = sum(
            len(v) if isinstance(v, list) else 1
            for v in self.entities.values()
        )
        return (
            f"MediaDigest({self.modality.value}, "
            f"{self.content_ref.size_bytes // 1024}KB raw → "
            f"~{self.estimated_bytes // 1024}KB digest, "
            f"{entities_count} entities, "
            f"text={'yes' if self.has_text_path else 'no'})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Media Processor (local GPU feature extraction)
# ═══════════════════════════════════════════════════════════════════════════════

class MediaProcessor:
    """Local media feature extraction engine.

    Production backends per modality:
      Image    — ViT-L/14 → 2048-d → projection → 768-d
      Video    — keyframes → per-frame ViT → temporal attention → 768-d
      Audio    — Whisper encoder → 768-d (speech also gets ASR text)
      Document — LayoutLMv3 → 768-d (also OCR text)
      3D Mesh  — point cloud → 3D encoder → 768-d
      Sensor   — windowed FFT → frequency features → 768-d

    Default: deterministic hash-based simulation that produces
    consistent 768-d embeddings for testing.

    Raw media NEVER leaves this class — only MediaDigest (4 KB) and
    ContentRef (32 B) come out.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        feature_extractor: Optional[Callable[[bytes, Modality], List[float]]] = None,
        entity_extractor: Optional[Callable[[bytes, Modality], Dict[str, Any]]] = None,
        text_extractor: Optional[Callable[[bytes, Modality], str]] = None,
    ):
        self.embedding_dim = embedding_dim
        self._feature_extractor = feature_extractor
        self._entity_extractor = entity_extractor
        self._text_extractor = text_extractor
        self._backend_mode = (
            MediaBackendMode.ADAPTER
            if any([feature_extractor, entity_extractor, text_extractor])
            else MediaBackendMode.SIMULATED
        )
        self._processed: int = 0
        self._bytes_processed: int = 0
        self._bytes_output: int = 0

    def process(
        self,
        raw_bytes: bytes,
        modality: Modality,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MediaDigest:
        """Process raw media → MediaDigest (LOCAL).

        Takes raw bytes in, returns a ~4 KB digest out.
        The raw bytes stay local (referenced by ContentRef).
        """
        t0 = time.time()

        content_ref = ContentRef.from_raw(raw_bytes, modality)
        embedding = self._extract_features(raw_bytes, modality)
        entities = self._detect_entities(raw_bytes, modality)
        extracted_text = self._extract_text(raw_bytes, modality)

        elapsed_ms = (time.time() - t0) * 1000

        self._processed += 1
        self._bytes_processed += len(raw_bytes)

        digest = MediaDigest(
            modality=modality,
            content_ref=content_ref,
            feature_embedding=embedding,
            entities=entities,
            extracted_text=extracted_text,
            metadata={**(metadata or {}), "backend_mode": self._backend_mode.value},
            extraction_time_ms=elapsed_ms,
        )
        self._bytes_output += digest.estimated_bytes
        return digest

    # ── Per-modality feature extraction ──────────────────────────────────

    def _extract_features(self, raw: bytes, modality: Modality) -> List[float]:
        """Deterministic feature extraction.

        Production: GPU model inference (ViT, Whisper, LayoutLM, …).
        Simulation: hash-based consistent embedding.
        """
        if self._feature_extractor is not None:
            extracted = self._feature_extractor(raw, modality)
            if len(extracted) != self.embedding_dim:
                raise ValueError(
                    f"feature_extractor must return {self.embedding_dim} floats; "
                    f"got {len(extracted)}"
                )
            return extracted

        h = hashlib.sha256(raw).digest()
        embedding: List[float] = []
        for i in range(self.embedding_dim):
            chunk = hashlib.sha256(h + struct.pack(">I", i)).digest()[:4]
            val = struct.unpack(">I", chunk)[0] / 0xFFFFFFFF
            embedding.append(val * 2.0 - 1.0)

        norm = sum(x * x for x in embedding) ** 0.5
        if norm > 0:
            embedding = [x / norm for x in embedding]
        return embedding

    def _detect_entities(self, raw: bytes, modality: Modality) -> Dict[str, Any]:
        """Per-modality entity detection (simulated).

        Production: object detection, scene classification, ASR, etc.
        """
        if self._entity_extractor is not None:
            return self._entity_extractor(raw, modality)

        h = hashlib.sha256(raw).hexdigest()

        if modality == Modality.IMAGE:
            return {
                "objects": self._sim_objects(h, count=3),
                "scene": self._sim_label(h, "scene", [
                    "indoor", "outdoor", "medical", "document",
                    "satellite", "microscopy", "portrait", "landscape",
                ]),
                "faces_count": int(h[0], 16) % 5,
                "has_text": int(h[1], 16) > 8,
            }
        elif modality == Modality.VIDEO:
            return {
                "keyframe_count": max(1, int(h[0:2], 16) % 60),
                "scenes": self._sim_objects(h, count=2),
                "actions": self._sim_objects(h, count=2),
                "has_speech": int(h[2], 16) > 4,
            }
        elif modality == Modality.AUDIO:
            return {
                "has_speech": int(h[0], 16) > 3,
                "speaker_count": int(h[1], 16) % 4 + 1,
                "language": self._sim_label(h, "lang", [
                    "en", "es", "fr", "de", "zh", "ar", "ja",
                ]),
                "duration_sec": int(h[2:4], 16) % 300 + 1,
            }
        elif modality == Modality.DOCUMENT:
            return {
                "pages": max(1, int(h[0:2], 16) % 50),
                "tables": int(h[2], 16) % 5,
                "figures": int(h[3], 16) % 8,
                "has_ocr_text": True,
                "doc_type": self._sim_label(h, "doctype", [
                    "report", "invoice", "contract", "letter",
                    "manual", "form", "research_paper", "spreadsheet",
                ]),
            }
        elif modality == Modality.MESH_3D:
            return {
                "vertices": int(h[0:4], 16) % 1_000_000 + 100,
                "faces": int(h[4:8], 16) % 500_000 + 50,
                "bounding_box": [1.0, 1.0, 1.0],
                "watertight": int(h[8], 16) > 8,
            }
        elif modality == Modality.SENSOR:
            return {
                "channels": int(h[0], 16) % 8 + 1,
                "sample_rate_hz": [100, 500, 1000, 5000][int(h[1], 16) % 4],
                "anomalies_detected": int(h[2], 16) % 3,
                "duration_sec": int(h[3:5], 16) % 3600 + 1,
            }
        return {}

    def _extract_text(self, raw: bytes, modality: Modality) -> str:
        """Text extraction (OCR for images/docs, ASR for audio/video).

        Enables dual-path processing: media embedding + text embedding.
        """
        if self._text_extractor is not None:
            return self._text_extractor(raw, modality)

        h = hashlib.sha256(raw).hexdigest()

        if modality == Modality.IMAGE:
            if int(h[1], 16) > 8:
                return f"[OCR: extracted text from image {h[:8]}]"
        elif modality == Modality.AUDIO:
            if int(h[0], 16) > 3:
                return f"[ASR: transcribed speech from audio {h[:8]}]"
        elif modality == Modality.VIDEO:
            if int(h[2], 16) > 4:
                return f"[ASR: transcribed speech from video {h[:8]}]"
        elif modality == Modality.DOCUMENT:
            return (
                f"[OCR: extracted {int(h[0:2], 16) % 5000 + 100} words "
                f"from document {h[:8]}]"
            )
        return ""

    # ── Simulation helpers ───────────────────────────────────────────────

    def _sim_label(self, h: str, prefix: str, options: List[str]) -> str:
        idx = int(hashlib.sha256(f"{h}:{prefix}".encode()).hexdigest()[:4], 16)
        return options[idx % len(options)]

    def _sim_objects(self, h: str, count: int = 3) -> List[Dict[str, Any]]:
        objects = [
            "person", "vehicle", "building", "text", "chart",
            "logo", "medical_scan", "circuit", "landscape", "food",
            "document", "screen", "equipment", "animal", "furniture",
        ]
        result: List[Dict[str, Any]] = []
        for i in range(count):
            sub_h = hashlib.sha256(f"{h}:obj:{i}".encode()).hexdigest()
            idx = int(sub_h[:4], 16) % len(objects)
            conf = 0.5 + (int(sub_h[4:8], 16) % 5000) / 10000
            result.append({"label": objects[idx], "confidence": round(conf, 3)})
        return result

    @property
    def compression_stats(self) -> Dict[str, Any]:
        """How much data was compressed by local processing."""
        ratio = self._bytes_processed / max(self._bytes_output, 1)
        return {
            "media_processed": self._processed,
            "raw_bytes_in": self._bytes_processed,
            "digest_bytes_out": self._bytes_output,
            "compression_ratio": f"{ratio:.0f}x",
            "bytes_kept_local": self._bytes_processed - self._bytes_output,
            "backend_mode": self._backend_mode.value,
        }


# ═══════════════════════════════════════════════════════════════════════════════
#  Media Routing Packet (160 bytes on NRSIP)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class MediaRoutingPacket:
    """Extended routing packet for media queries.

    128-byte base routing packet + 32-byte ContentRef hash = 160 bytes.
    6,433 RPS × 160 B = 1.0 MB/s per instance.
    3 instances = 3.0 MB/s.  A 1 Gbps link handles 125 MB/s.

    The raw media (5 MB, 150 MB, 500 MB) stays on the data plane.
    """
    query_hash: str
    tier: str
    domain: Optional[str]
    confidence: float

    content_ref: ContentRef
    modality: Modality
    has_text_path: bool
    entity_summary: Dict[str, Any]

    source_instance_id: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def estimated_bytes(self) -> int:
        """128 B base + 32 B content ref = 160 B on NRSIP."""
        return 160

    @property
    def raw_media_size(self) -> int:
        """Size of the actual media (stays on data plane)."""
        return self.content_ref.size_bytes

    @property
    def wire_compression(self) -> str:
        """How much smaller the packet is vs raw media."""
        ratio = self.content_ref.size_bytes / self.estimated_bytes
        return f"{ratio:,.0f}x"

    def __repr__(self) -> str:
        return (
            f"MediaRoutingPacket({self.modality.value}, "
            f"tier={self.tier}, domain={self.domain}, "
            f"{self.content_ref.size_bytes // 1024}KB raw → "
            f"{self.estimated_bytes}B on wire, "
            f"compression={self.wire_compression})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Media Coordinator (PVS cache + locality-first processing)
# ═══════════════════════════════════════════════════════════════════════════════

class MediaCoordinator:
    """Coordinates media processing across NRS instances.

    Locality-first: always process on the instance where media arrives.
    PVS cache: content_hash → skip re-processing (92.4% hit-rate target).
    Only MediaRoutingPacket (160 B) crosses NRSIP; other instances
    fetch raw from the data plane IF they need it.
    """

    def __init__(self) -> None:
        self._processor = MediaProcessor()
        self._cache: Dict[str, MediaDigest] = {}
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._cognitive_bridge = None

    def set_cognitive_bridge(self, bridge) -> None:
        """Wire ReasoningBridge for semantic context understanding of media."""
        self._cognitive_bridge = bridge
        logger.info("Media pipeline cognitive bridge wired")

    def ingest(
        self,
        raw_bytes: bytes,
        modality: Modality,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[MediaDigest, MediaRoutingPacket]:
        """Full media ingestion pipeline.

        1. PVS cache check (content_hash → skip reprocessing)
        2. If miss: local GPU extraction → MediaDigest
        3. Build MediaRoutingPacket (160 B, network-safe)
        4. Return both for local processing + NRSIP routing
        """
        content_hash = hashlib.sha256(raw_bytes).hexdigest()

        if content_hash in self._cache:
            self._cache_hits += 1
            digest = self._cache[content_hash]
        else:
            self._cache_misses += 1
            digest = self._processor.process(raw_bytes, modality, metadata)
            self._cache[content_hash] = digest

        domain_estimate = self._estimate_domain(digest)
        conf_estimate = digest.feature_embedding[0] if digest.feature_embedding else 0.0

        if self._cognitive_bridge and digest.has_text_path and digest.extracted_text:
            try:
                cog = self._cognitive_bridge.think(
                    str(digest.extracted_text)[:500], domain=domain_estimate)
                if cog.epistemic and hasattr(cog.epistemic, "strongest_domain"):
                    domain_estimate = cog.epistemic.strongest_domain or domain_estimate
                conf_estimate = max(conf_estimate, cog.confidence)
            except Exception as exc:
                logger.debug("Cognitive bridge enrichment failed: %s", exc)

        packet = MediaRoutingPacket(
            query_hash=content_hash[:32],
            tier=self._estimate_tier(digest),
            domain=domain_estimate,
            confidence=conf_estimate,
            content_ref=digest.content_ref,
            modality=modality,
            has_text_path=digest.has_text_path,
            entity_summary=self._compress_entities(digest.entities),
        )
        return digest, packet

    def _estimate_tier(self, digest: MediaDigest) -> str:
        gpu_ms = MODALITY_SPECS.get(digest.modality, {}).get("gpu_ms", 100)
        if gpu_ms <= 10:
            return "T1"
        elif gpu_ms <= 50:
            return "T2"
        elif gpu_ms <= 200:
            return "T3"
        return "T4"

    def _estimate_domain(self, digest: MediaDigest) -> str:
        entities = digest.entities
        if any("medical" in str(v).lower() for v in entities.values()):
            return "medical"
        if any("scan" in str(v).lower() for v in entities.values()):
            return "medical"
        if entities.get("doc_type") in ("invoice", "spreadsheet", "form"):
            return "financial"
        if digest.modality in (Modality.MESH_3D, Modality.SENSOR):
            return "engineering"
        return "general"

    def _compress_entities(self, entities: Dict[str, Any]) -> Dict[str, Any]:
        """Compress entities to fit in routing packet — labels + counts only."""
        compressed: Dict[str, Any] = {}
        for k, v in entities.items():
            if isinstance(v, list):
                compressed[k] = {
                    "count": len(v),
                    "top": (
                        v[0].get("label", str(v[0]))
                        if v and isinstance(v[0], dict)
                        else str(v[0]) if v else None
                    ),
                }
            elif isinstance(v, (int, float, bool, str)):
                compressed[k] = v
        return compressed

    @property
    def stats(self) -> Dict[str, Any]:
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0
        return {
            "total_ingested": total,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_hit_rate": f"{hit_rate:.1%}",
            "cached_digests": len(self._cache),
            "processor_stats": self._processor.compression_stats,
        }

    @property
    def traffic_projection(self) -> Dict[str, str]:
        """Projected NRSIP traffic with a media-heavy workload."""
        rps = 6_433
        text_pct, media_pct = 0.5, 0.5
        text_rps = rps * text_pct
        media_rps = rps * media_pct
        text_bps = text_rps * 128
        media_bps = media_rps * 160
        total_bps = text_bps + media_bps

        def fmt(bps: float) -> str:
            mb = bps / (1024 * 1024)
            return f"{bps / 1024:.0f} KB/s" if mb < 1 else f"{mb:.1f} MB/s"

        pvs_miss_rate = 0.076
        storage_fetches = media_rps * pvs_miss_rate
        avg_media_mb = 5
        storage_bps = storage_fetches * avg_media_mb * 1024 * 1024

        return {
            "scenario": "50% text + 50% media at 6,433 RPS",
            "text_queries_sec": int(text_rps),
            "media_queries_sec": int(media_rps),
            "nrsip_text_traffic": fmt(text_bps),
            "nrsip_media_traffic": fmt(media_bps),
            "nrsip_total_per_instance": fmt(total_bps),
            "nrsip_3_instances": fmt(total_bps * 3),
            "nrsip_link_utilization": (
                f"{(total_bps * 3) / (125 * 1024 * 1024) * 100:.1f}%"
            ),
            "data_plane_fetches_sec": f"{storage_fetches:.0f}",
            "data_plane_bandwidth": fmt(storage_bps),
            "data_plane_note": "Single NVMe SSD handles 3.5 GB/s",
            "raw_media_kept_local": "YES — never on NRSIP",
        }


# ═══════════════════════════════════════════════════════════════════════════════
#  Streaming: Resolution, Codec, Protocol Enums
# ═══════════════════════════════════════════════════════════════════════════════

class Resolution(Enum):
    RES_480P = "480p"
    RES_720P = "720p"
    RES_1080P = "1080p"
    RES_1440P = "1440p"       # 2K
    RES_2160P = "2160p"       # 4K UHD
    RES_4320P = "4320p"       # 8K UHD
    RES_8640P = "8640p"       # 16K (future)


class Codec(Enum):
    H264 = "h264"             # AVC — legacy, wide compat
    H265 = "h265"             # HEVC — current standard
    H266 = "h266"             # VVC — next gen, 50% better compression
    AV1 = "av1"               # Royalty-free, competitive with H.266
    VP9 = "vp9"               # Google/YouTube standard


class IngestProtocol(Enum):
    RTMP = "rtmp"             # Legacy, widely supported
    SRT = "srt"               # Secure Reliable Transport — low latency
    WEBRTC = "webrtc"         # Sub-second latency
    RTSP = "rtsp"             # IP cameras, surveillance
    NDI = "ndi"               # Professional broadcast
    RIST = "rist"             # Reliable Internet Stream Transport


class DeliveryProtocol(Enum):
    HLS = "hls"               # Apple — widest compatibility
    DASH = "dash"             # MPEG-DASH — adaptive bitrate
    CMAF = "cmaf"             # Common Media Application Format
    WEBRTC = "webrtc"         # Ultra-low latency delivery
    LL_HLS = "ll-hls"         # Low-Latency HLS


# Backward-compatible aliases from the original simplified enums
StreamProtocol = IngestProtocol
DeliveryFormat = DeliveryProtocol


# ── Resolution Specifications ────────────────────────────────────────────────

RESOLUTION_SPECS: Dict[Resolution, Dict[str, Any]] = {
    Resolution.RES_480P: {
        "width": 640, "height": 480, "pixels": 307_200,
        "h265_mbps": 1.5, "h266_mbps": 0.8, "av1_mbps": 0.9,
        "gpu_encode_fraction": 0.05,
    },
    Resolution.RES_720P: {
        "width": 1280, "height": 720, "pixels": 921_600,
        "h265_mbps": 3.0, "h266_mbps": 1.5, "av1_mbps": 1.8,
        "gpu_encode_fraction": 0.1,
    },
    Resolution.RES_1080P: {
        "width": 1920, "height": 1080, "pixels": 2_073_600,
        "h265_mbps": 8.0, "h266_mbps": 4.0, "av1_mbps": 5.0,
        "gpu_encode_fraction": 0.2,
    },
    Resolution.RES_1440P: {
        "width": 2560, "height": 1440, "pixels": 3_686_400,
        "h265_mbps": 16.0, "h266_mbps": 8.0, "av1_mbps": 10.0,
        "gpu_encode_fraction": 0.35,
    },
    Resolution.RES_2160P: {
        "width": 3840, "height": 2160, "pixels": 8_294_400,
        "h265_mbps": 35.0, "h266_mbps": 18.0, "av1_mbps": 22.0,
        "gpu_encode_fraction": 0.6,
    },
    Resolution.RES_4320P: {
        "width": 7680, "height": 4320, "pixels": 33_177_600,
        "h265_mbps": 80.0, "h266_mbps": 40.0, "av1_mbps": 50.0,
        "gpu_encode_fraction": 1.0,
    },
    Resolution.RES_8640P: {
        "width": 15360, "height": 8640, "pixels": 132_710_400,
        "h265_mbps": 200.0, "h266_mbps": 100.0, "av1_mbps": 120.0,
        "gpu_encode_fraction": 2.5,
    },
}


ABR_LADDERS: Dict[str, List[Resolution]] = {
    "8k_full": [
        Resolution.RES_4320P, Resolution.RES_2160P,
        Resolution.RES_1080P, Resolution.RES_720P, Resolution.RES_480P,
    ],
    "4k_standard": [
        Resolution.RES_2160P, Resolution.RES_1080P,
        Resolution.RES_720P, Resolution.RES_480P,
    ],
    "1080p_web": [
        Resolution.RES_1080P, Resolution.RES_720P, Resolution.RES_480P,
    ],
    "low_latency": [
        Resolution.RES_1080P, Resolution.RES_720P,
    ],
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Stream Segment
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class StreamSegment:
    """A 2–6 second chunk of a live or VOD stream.

    Lives on the STREAM PLANE.  Only its NRS validation result (160 B)
    crosses NRSIP.
    """
    segment_id: str
    stream_id: str
    sequence_number: int
    duration_sec: float
    resolution: Resolution
    codec: Codec
    size_bytes: int
    keyframe_bytes: Optional[bytes] = None
    pts_start: float = 0.0
    pts_end: float = 0.0
    created_at: float = field(default_factory=time.time)

    nrs_validated: bool = False
    nrs_domain: Optional[str] = None
    nrs_tier: Optional[str] = None
    nrs_h_score: Optional[float] = None
    nrs_entities: Dict[str, Any] = field(default_factory=dict)
    nrs_safety_pass: bool = True

    @property
    def bitrate_mbps(self) -> float:
        if self.duration_sec <= 0:
            return 0.0
        return (self.size_bytes * 8) / (self.duration_sec * 1_000_000)

    def __repr__(self) -> str:
        status = "validated" if self.nrs_validated else "pending"
        return (
            f"Segment({self.stream_id}:seq{self.sequence_number}, "
            f"{self.resolution.value}, {self.duration_sec}s, "
            f"{self.bitrate_mbps:.1f}Mbps, nrs={status})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Stream Configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class StreamConfig:
    """Full configuration for a live or VOD stream.

    Covers ingest source, transcoding ladder, delivery method, and
    NRS validation settings.
    """
    stream_id: str
    source_resolution: Resolution = Resolution.RES_4320P
    source_codec: Codec = Codec.H265
    source_fps: int = 60

    # Ingest
    ingest_protocol: IngestProtocol = IngestProtocol.SRT
    ingest_url: str = ""

    # Transcoding
    target_codec: Codec = Codec.H265
    abr_ladder: str = "8k_full"
    segment_duration_sec: float = 4.0
    keyframe_interval_sec: float = 2.0

    # Delivery
    delivery_protocol: DeliveryProtocol = DeliveryProtocol.HLS
    cdn_origin_url: str = ""
    max_latency_sec: float = 6.0

    # NRS integration
    nrs_validation_enabled: bool = True
    nrs_keyframes_per_segment: int = 1
    nrs_safety_check: bool = True
    nrs_content_tagging: bool = True

    # Legacy compat fields from the original simplified StreamConfig
    modality: Modality = Modality.VIDEO
    max_resolution: str = "3840x2160"
    max_fps: int = 60
    validation_rps: float = 0.25
    abr_enabled: bool = True
    cdn_enabled: bool = True

    @property
    def ladder_resolutions(self) -> List[Resolution]:
        return ABR_LADDERS.get(self.abr_ladder, ABR_LADDERS["4k_standard"])

    @property
    def source_bitrate_mbps(self) -> float:
        spec = RESOLUTION_SPECS.get(self.source_resolution, {})
        codec_key = f"{self.target_codec.value}_mbps"
        if codec_key not in spec:
            codec_key = "h265_mbps"
        return spec.get(codec_key, 50.0)

    @property
    def total_ladder_bitrate_mbps(self) -> float:
        """Total bitrate across all ABR rungs."""
        total = 0.0
        codec_key = f"{self.target_codec.value}_mbps"
        for res in self.ladder_resolutions:
            spec = RESOLUTION_SPECS.get(res, {})
            ck = codec_key if codec_key in spec else "h265_mbps"
            total += spec.get(ck, 5.0)
        return total

    @property
    def gpu_cost(self) -> float:
        """GPU units needed for full ABR transcoding."""
        total = 0.0
        for res in self.ladder_resolutions:
            spec = RESOLUTION_SPECS.get(res, {})
            total += spec.get("gpu_encode_fraction", 0.2)
        return total


# ═══════════════════════════════════════════════════════════════════════════════
#  Keyframe Validation (per-keyframe record)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class KeyframeValidation:
    """Validation result for a single keyframe in a stream."""
    frame_index: int
    timestamp_ms: int
    content_hash: str
    h_score: float
    h_verdict: str
    processing_time_ms: float
    entities: List[MediaEntity] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════════
#  Stream Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

class StreamPipeline:
    """Live & VOD streaming pipeline with NRS integration.

    Public API mirrors the four pipeline stages:
      ingest()            → receive raw segment bytes
      segment()           → chunk into StreamSegment with keyframe
      validate_keyframe() → NRS validation at keyframe boundary
      deliver()           → package for CDN delivery

    Scaling (8K streams, 4-second segments):
      1 stream:     80 Mbps stream plane,    40 B/s  NRSIP
      10 streams:   800 Mbps stream plane,   400 B/s NRSIP
      100 streams:  8 Gbps stream plane,     4 KB/s  NRSIP
      1000 streams: 80 Gbps stream plane,    40 KB/s NRSIP

    NRSIP traffic from streaming is always negligible.
    Stream plane scales independently (more GPUs, more CDN edge).
    """

    def __init__(
        self,
        config: Optional[StreamConfig] = None,
        media_processor: Optional[MediaProcessor] = None,
        keyframe_extractor: Optional[Callable[[bytes, StreamConfig], bytes]] = None,
        h_score_calculator: Optional[Callable[[MediaDigest], float]] = None,
        safety_checker: Optional[Callable[[MediaDigest], bool]] = None,
    ):
        self._streams: Dict[str, StreamConfig] = {}
        self._segments: Dict[str, List[StreamSegment]] = {}
        self._media_processor = media_processor or MediaProcessor()
        self._keyframe_extractor = keyframe_extractor
        self._h_score_calculator = h_score_calculator
        self._safety_checker = safety_checker

        # Counters
        self._segments_processed: int = 0
        self._segments_validated: int = 0
        self._segments_blocked: int = 0
        self._segments_delivered: int = 0
        self._total_stream_bytes: int = 0
        self._total_nrsip_bytes: int = 0

        # Legacy compat (start/stop lifecycle)
        self._legacy_config = config
        self._keyframes_validated_list: List[KeyframeValidation] = []
        self._stream_start_ms: Optional[int] = None
        self._is_live = False

        if config is not None:
            self.register_stream(config)

    # ── Stream lifecycle ─────────────────────────────────────────────────

    def register_stream(self, config: StreamConfig) -> Dict[str, Any]:
        """Register a new stream.  Returns resource projections."""
        self._streams[config.stream_id] = config
        self._segments[config.stream_id] = []
        return self._calculate_resources(config)

    def start(self) -> None:
        """Mark pipeline as live (legacy compat)."""
        self._stream_start_ms = int(time.time() * 1000)
        self._is_live = True

    def stop(self) -> Dict[str, Any]:
        """Stop pipeline and return summary (legacy compat)."""
        self._is_live = False
        elapsed_ms = int(time.time() * 1000) - (self._stream_start_ms or 0)
        return {
            "duration_ms": elapsed_ms,
            "segments_processed": self._segments_processed,
            "segments_validated": self._segments_validated,
            "segments_delivered": self._segments_delivered,
            "segments_blocked": self._segments_blocked,
            "avg_h_score": (
                sum(kf.h_score for kf in self._keyframes_validated_list)
                / max(len(self._keyframes_validated_list), 1)
            ),
        }

    # ── Stage 1: ingest ──────────────────────────────────────────────────

    def ingest(
        self,
        stream_id: str,
        raw_data: bytes,
        sequence_number: int,
        duration_sec: float = 4.0,
    ) -> StreamSegment:
        """Receive raw stream data and produce a StreamSegment.

        In production the RTMP/SRT demuxer delivers encoded chunks.
        This method delegates to segment() for chunking and automatic
        keyframe validation.
        """
        config = self._streams.get(stream_id)
        if not config:
            raise ValueError(f"Stream {stream_id} not registered")
        return self.segment(stream_id, raw_data, sequence_number, duration_sec)

    # ── Stage 2: segment ─────────────────────────────────────────────────

    def segment(
        self,
        stream_id: str,
        segment_data: bytes,
        sequence_number: int,
        duration_sec: float = 4.0,
    ) -> StreamSegment:
        """Chunk raw data into a StreamSegment with keyframe extraction.

        Automatically triggers validate_keyframe() if NRS validation
        is enabled on the stream config.
        """
        config = self._streams.get(stream_id)
        if not config:
            raise ValueError(f"Stream {stream_id} not registered")

        seg_id = hashlib.sha256(
            f"{stream_id}:{sequence_number}".encode()
        ).hexdigest()[:16]

        seg = StreamSegment(
            segment_id=seg_id,
            stream_id=stream_id,
            sequence_number=sequence_number,
            duration_sec=duration_sec,
            resolution=config.source_resolution,
            codec=config.target_codec,
            size_bytes=len(segment_data),
            keyframe_bytes=self._extract_keyframe(segment_data, config),
        )
        self._total_stream_bytes += len(segment_data)
        self._segments[stream_id].append(seg)
        self._segments_processed += 1

        if config.nrs_validation_enabled and seg.keyframe_bytes:
            self.validate_keyframe(seg, config)

        return seg

    # ── Stage 3: validate_keyframe ───────────────────────────────────────

    def validate_keyframe(
        self,
        segment_or_index: Any = None,
        config: Optional[StreamConfig] = None,
        *,
        frame_index: Optional[int] = None,
        content_hash: Optional[str] = None,
        h_score: Optional[float] = None,
        h_verdict: Optional[str] = None,
        processing_time_ms: Optional[float] = None,
        entities: Optional[List[MediaEntity]] = None,
    ) -> KeyframeValidation:
        """NRS validation of a segment's keyframe.

        Accepts either a StreamSegment (full automatic validation via
        MediaProcessor) or explicit values for legacy/manual use.
        """
        if isinstance(segment_or_index, StreamSegment):
            segment = segment_or_index
        elif isinstance(segment_or_index, int):
            # Legacy path: caller passes frame_index as positional arg
            segment = None
            frame_index = segment_or_index
        else:
            segment = None

        if segment is not None and segment.keyframe_bytes and h_score is None:
            if config is None:
                config = self._streams.get(segment.stream_id)

            digest = self._media_processor.process(
                segment.keyframe_bytes,
                Modality.IMAGE,
                metadata={
                    "source": "stream_keyframe",
                    "stream_id": segment.stream_id,
                    "sequence": segment.sequence_number,
                    "resolution": segment.resolution.value,
                },
            )

            computed_h = self._compute_h_score(digest)
            computed_hash = digest.content_ref.content_hash
            segment.nrs_validated = True
            segment.nrs_domain = self._detect_domain(digest)
            segment.nrs_tier = self._estimate_tier(digest)
            segment.nrs_h_score = computed_h
            segment.nrs_entities = digest.entities

            if config and config.nrs_safety_check:
                segment.nrs_safety_pass = self._safety_check(digest)
                if not segment.nrs_safety_pass:
                    self._segments_blocked += 1

            self._segments_validated += 1
            self._total_nrsip_bytes += 160
        else:
            computed_h = h_score or 0.0
            computed_hash = content_hash or ""

        verdict = h_verdict or ("PASS" if computed_h >= 0.7 else "FAIL")

        kf = KeyframeValidation(
            frame_index=(
                frame_index if frame_index is not None
                else (segment.sequence_number if segment else 0)
            ),
            timestamp_ms=int(time.time() * 1000),
            content_hash=computed_hash,
            h_score=computed_h,
            h_verdict=verdict,
            processing_time_ms=processing_time_ms or 0.0,
            entities=entities or [],
        )
        self._keyframes_validated_list.append(kf)
        return kf

    # ── Stage 4: deliver ─────────────────────────────────────────────────

    def deliver(self, segment: StreamSegment) -> Dict[str, Any]:
        """Package a validated segment for CDN delivery.

        In production: ABR transcode ladder → HLS/DASH manifest → CDN edge.
        Safety-blocked segments are rejected.
        """
        config = self._streams.get(segment.stream_id)
        if not config:
            raise ValueError(f"Stream {segment.stream_id} not registered")

        if not segment.nrs_safety_pass:
            return {
                "segment_id": segment.segment_id,
                "delivered": False,
                "reason": "blocked_by_safety_check",
            }

        ladder_segments: List[Dict[str, Any]] = []
        codec_key = f"{config.target_codec.value}_mbps"
        for res in config.ladder_resolutions:
            spec = RESOLUTION_SPECS.get(res, {})
            ck = codec_key if codec_key in spec else "h265_mbps"
            bitrate = spec.get(ck, 5.0)
            rung_bytes = int((bitrate * segment.duration_sec * 1_000_000) / 8)
            ladder_segments.append({
                "resolution": res.value,
                "bitrate_mbps": bitrate,
                "size_bytes": rung_bytes,
            })

        self._segments_delivered += 1
        return {
            "segment_id": segment.segment_id,
            "delivered": True,
            "protocol": config.delivery_protocol.value,
            "ladder": ladder_segments,
            "cdn_origin": config.cdn_origin_url or "(local)",
            "nrs_validated": segment.nrs_validated,
            "nrs_h_score": segment.nrs_h_score,
        }

    # ── Internal helpers ─────────────────────────────────────────────────

    def _extract_keyframe(self, segment_data: bytes, config: StreamConfig) -> bytes:
        if self._keyframe_extractor is not None:
            extracted = self._keyframe_extractor(segment_data, config)
            if not isinstance(extracted, (bytes, bytearray)):
                raise ValueError("keyframe_extractor must return bytes")
            return bytes(extracted)
        keyframe_size = min(50_000, len(segment_data))
        return segment_data[:keyframe_size]

    def _detect_domain(self, digest: MediaDigest) -> str:
        entities = digest.entities
        if any("medical" in str(v).lower() for v in entities.values()):
            return "medical"
        if any(
            "chart" in str(v).lower() or "document" in str(v).lower()
            for v in entities.values()
        ):
            return "financial"
        return "general"

    def _estimate_tier(self, digest: MediaDigest) -> str:
        entity_count = sum(
            len(v) if isinstance(v, list) else 1
            for v in digest.entities.values()
        )
        if entity_count <= 3:
            return "T1"
        elif entity_count <= 6:
            return "T2"
        elif entity_count <= 10:
            return "T3"
        return "T4"

    def _compute_h_score(self, digest: MediaDigest) -> float:
        if self._h_score_calculator is not None:
            return max(0.0, min(1.0, float(self._h_score_calculator(digest))))
        h = hashlib.sha256(digest.content_ref.content_hash.encode()).digest()
        return 0.7 + (struct.unpack(">H", h[:2])[0] / 65535) * 0.3

    def _safety_check(self, digest: MediaDigest) -> bool:
        if self._safety_checker is not None:
            return bool(self._safety_checker(digest))
        h = hashlib.sha256(
            digest.content_ref.content_hash.encode()
        ).hexdigest()
        return int(h[0], 16) > 0  # ~94% pass rate in simulation

    def _calculate_resources(self, config: StreamConfig) -> Dict[str, Any]:
        """Resource requirements for a stream across all three planes."""
        source_spec = RESOLUTION_SPECS.get(config.source_resolution, {})
        codec_key = f"{config.target_codec.value}_mbps"
        if codec_key not in source_spec:
            codec_key = "h265_mbps"

        per_viewer_mbps = source_spec.get(codec_key, 50.0)
        segment_mb = (per_viewer_mbps * config.segment_duration_sec) / 8
        segments_per_hour = 3600 / config.segment_duration_sec
        storage_gb_per_hour = (
            segment_mb * segments_per_hour * len(config.ladder_resolutions)
        ) / 1024
        nrs_qps = config.nrs_keyframes_per_segment / config.segment_duration_sec
        nrsip_bps = nrs_qps * 160

        ladder_detail: List[Dict[str, Any]] = []
        for res in config.ladder_resolutions:
            spec = RESOLUTION_SPECS.get(res, {})
            ck = codec_key if codec_key in spec else "h265_mbps"
            bitrate = spec.get(ck, 5.0)
            gpu_frac = spec.get("gpu_encode_fraction", 0.2)
            ladder_detail.append({
                "resolution": res.value,
                "bitrate_mbps": bitrate,
                "gpu_fraction": gpu_frac,
                "segment_size_mb": round(
                    (bitrate * config.segment_duration_sec) / 8, 2
                ),
            })

        return {
            "stream_id": config.stream_id,
            "source": f"{config.source_resolution.value} @ {config.source_fps}fps",
            "codec": config.target_codec.value,
            "segment_duration_sec": config.segment_duration_sec,
            "stream_plane": {
                "gpu_transcode_units": round(config.gpu_cost, 2),
                "source_bitrate_mbps": per_viewer_mbps,
                "total_ladder_bitrate_mbps": round(
                    config.total_ladder_bitrate_mbps, 1
                ),
                "abr_rungs": len(config.ladder_resolutions),
                "ladder": ladder_detail,
            },
            "data_plane": {
                "storage_gb_per_hour": round(storage_gb_per_hour, 1),
                "segment_count_per_hour": int(segments_per_hour),
            },
            "control_plane_nrs": {
                "nrs_queries_per_sec": round(nrs_qps, 2),
                "nrsip_bytes_per_sec": int(nrsip_bps),
                "nrsip_note": "Negligible — less than a single TCP keepalive",
                "nrs_capacity_used": f"{nrs_qps / 6433 * 100:.3f}%",
            },
        }

    def scale_projection(
        self,
        concurrent_streams: int = 100,
        resolution: Resolution = Resolution.RES_4320P,
        codec: Codec = Codec.H265,
        viewers_per_stream: int = 1000,
        segment_duration_sec: float = 4.0,
    ) -> Dict[str, Any]:
        """Project resource requirements at production scale.

        Shows the three planes independently and proves NRSIP stays
        negligible at any stream count.
        """
        spec = RESOLUTION_SPECS.get(resolution, {})
        codec_key = f"{codec.value}_mbps"
        if codec_key not in spec:
            codec_key = "h265_mbps"

        source_mbps = spec.get(codec_key, 50.0)
        gpu_per_stream = spec.get("gpu_encode_fraction", 1.0) * 2.0

        total_gpu = concurrent_streams * gpu_per_stream
        ingest_gbps = (concurrent_streams * source_mbps) / 1000
        cdn_gbps = (concurrent_streams * viewers_per_stream * source_mbps) / 1000

        segment_mb = (source_mbps * segment_duration_sec) / 8
        storage_tb_day = (
            concurrent_streams * segment_mb
            * (86400 / segment_duration_sec) * 5
        ) / (1024 * 1024)

        nrs_qps = concurrent_streams / segment_duration_sec
        nrsip_kbps = (nrs_qps * 160 * 8) / 1000
        nrs_pct = nrs_qps / 6433 * 100

        def fmt_gbps(gbps: float) -> str:
            if gbps < 1:
                return f"{gbps * 1000:.0f} Mbps"
            elif gbps >= 1000:
                return f"{gbps / 1000:.1f} Tbps"
            return f"{gbps:.1f} Gbps"

        return {
            "scenario": (
                f"{concurrent_streams} x {resolution.value} streams, "
                f"{viewers_per_stream} viewers each"
            ),
            "stream_plane_gpu": {
                "gpus_transcode": f"{total_gpu:.0f} GPUs",
                "gpu_type": "NVIDIA A100/H100 (NVENC)",
                "ingest_bandwidth": fmt_gbps(ingest_gbps),
                "cdn_egress": fmt_gbps(cdn_gbps),
                "cdn_note": "Standard CDN problem — Cloudflare/Akamai/Fastly",
            },
            "data_plane_storage": {
                "storage_per_day": f"{storage_tb_day:.1f} TB",
                "segment_size_avg": f"{segment_mb:.1f} MB",
                "segments_per_sec": (
                    f"{concurrent_streams / segment_duration_sec:.0f}"
                ),
            },
            "control_plane_nrsip": {
                "nrs_queries_per_sec": f"{nrs_qps:.1f}",
                "nrsip_bandwidth": f"{nrsip_kbps:.1f} Kbps",
                "nrs_capacity_used": f"{nrs_pct:.1f}%",
                "packet_size": "160 bytes",
                "verdict": (
                    "NEGLIGIBLE" if nrs_pct < 10
                    else "SIGNIFICANT" if nrs_pct < 50
                    else "HEAVY"
                ),
            },
            "independence": {
                "stream_plane_bottleneck": "GPU count + CDN edge capacity",
                "data_plane_bottleneck": "Storage IOPS + capacity",
                "nrs_bottleneck": "None — streaming is < 5% of NRS capacity",
                "scaling_method": (
                    "Add GPUs and CDN edge independently of NRS"
                ),
            },
        }

    # ── Properties ───────────────────────────────────────────────────────

    @property
    def keyframes_validated(self) -> int:
        return len(self._keyframes_validated_list)

    @property
    def is_live(self) -> bool:
        return self._is_live

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "active_streams": len(self._streams),
            "segments_processed": self._segments_processed,
            "segments_validated": self._segments_validated,
            "segments_delivered": self._segments_delivered,
            "segments_blocked": self._segments_blocked,
            "total_stream_bytes": self._total_stream_bytes,
            "total_nrsip_bytes": self._total_nrsip_bytes,
            "nrsip_vs_stream_ratio": (
                f"{self._total_nrsip_bytes / max(self._total_stream_bytes, 1) * 100:.6f}%"
            ),
            "processor_stats": self._media_processor.compression_stats,
            "backend_mode": {
                "keyframe_extractor": (
                    "adapter" if self._keyframe_extractor else "fallback"
                ),
                "h_score_calculator": (
                    "adapter" if self._h_score_calculator else "fallback"
                ),
                "safety_checker": (
                    "adapter" if self._safety_checker else "fallback"
                ),
            },
        }


# ═══════════════════════════════════════════════════════════════════════════════
#  Three-Plane Network Separation
# ═══════════════════════════════════════════════════════════════════════════════

class NetworkPlane(str, Enum):
    CONTROL = "CONTROL"    # NRSIP routing packets (128–160 bytes)
    DATA = "DATA"          # Bulk content (S3/GCS/Azure Blob)
    STREAM = "STREAM"      # Live video (SRT/RTMP → HLS/DASH)


@dataclass
class PlaneConfig:
    """Configuration for each network plane."""
    plane: NetworkPlane
    protocol: str
    bandwidth_class: str
    description: str


THREE_PLANE_CONFIG: Dict[NetworkPlane, PlaneConfig] = {
    NetworkPlane.CONTROL: PlaneConfig(
        plane=NetworkPlane.CONTROL,
        protocol="UDP 7470 / TCP 7470 / QUIC 7470 / HTTP/3 443",
        bandwidth_class="negligible (<3 MB/s at 20K RPS)",
        description=(
            "NRSIP routing packets only. Tier, domain, confidence, h_score."
        ),
    ),
    NetworkPlane.DATA: PlaneConfig(
        plane=NetworkPlane.DATA,
        protocol="S3/GCS/Azure Blob object storage APIs",
        bandwidth_class="scales with content volume, independent of NRSIP",
        description=(
            "Bulk content: raw media, documents, model weights, training data."
        ),
    ),
    NetworkPlane.STREAM: PlaneConfig(
        plane=NetworkPlane.STREAM,
        protocol="SRT/RTMP ingest → ABR → HLS/DASH delivery",
        bandwidth_class="scales with concurrent streams, independent of NRSIP",
        description=(
            "Live video transcoding and delivery. Raw video never on NRSIP."
        ),
    ),
}
