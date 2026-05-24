"""
NRSIP Message Definitions — global-rollout port.

Self-contained data structures for the NRSIP transport protocol.
No imports from the nrs/ root package.

Patent coverage:
  - NRS-5 Claims 1-7: SignedEnvelope (Message), HopRecord, canonical payload,
    digital signature over canonical form, hop-chain hash linkage, key-id
    based verification, system combining canonicalization + signature +
    hop-chain + transport.
  - Continuation A Claims 1-10: NRSIPHeader (fixed header) included in
    canonical payload, TTL with reject-when-<=0 and hop decrement, QoS
    priority scheduling field, deterministic sequence ordering, fixed
    scheduling window, source/destination validation-tier gating,
    HMAC-SHA256 header signing.
  - Continuation C Claims 1-8: PaymentHeader with amount/currency/payer/
    payee/proof, payment type enum, proof signing, proof verification,
    deterministic settlement, nonce-based replay protection, per-session
    nonce TTL, payment channel lifecycle.

All structures use deterministic serialization (sorted keys, compact
separators) so that sign(canonical(x)) is reproducible across nodes.
"""

from __future__ import annotations

import json
import time
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class QoSPriority(IntEnum):
    """Quality-of-service priority levels.

    Cont. A Claim 4: scheduling by QoS priority field.
    Higher numeric value == higher priority.
    """
    BULK = 0
    STANDARD = 1
    HIGH = 2
    CRITICAL = 3


class ValidationTier(IntEnum):
    """Hierarchical validation tiers (T0-T4).

    Cont. A Claims 7-9: destination/source validation-tier gating.
    """
    T0_SENSORY = 0
    T1_CORTICAL = 1
    T2_ASSOCIATION = 2
    T3_PREFRONTAL = 3
    T4_SYNTHESIS = 4


class PaymentType(IntEnum):
    """Payment header types.

    Cont. C Claim 1: payment header carried with AI network message.
    """
    PER_REQUEST = 0
    CHANNEL = 1
    SUBSCRIPTION = 2


# ---------------------------------------------------------------------------
# Fixed Header  (Continuation A)
# ---------------------------------------------------------------------------

@dataclass
class NRSIPHeader:
    """Fixed header included in the canonical signed payload.

    Cont. A Claim 1: canonical payload includes a fixed header.
    Cont. A Claims 2-3: TTL field with reject-when-<=0 and hop decrement.
    Cont. A Claims 4-6: QoS priority, sequence, scheduling window.
    Cont. A Claims 7-9: source/destination validation-tier fields.
    """
    version: int = 1
    flags: int = 0
    ttl: int = 64
    sequence: int = 0
    qos: QoSPriority = QoSPriority.STANDARD
    source_validation_tier: ValidationTier = ValidationTier.T1_CORTICAL
    destination_validation_tier: ValidationTier = ValidationTier.T1_CORTICAL

    def to_canonical_dict(self) -> Dict[str, Any]:
        """Deterministic dict for inclusion in canonical signed payload."""
        return {
            "destination_validation_tier": int(self.destination_validation_tier),
            "flags": self.flags,
            "qos": int(self.qos),
            "sequence": self.sequence,
            "source_validation_tier": int(self.source_validation_tier),
            "ttl": self.ttl,
            "version": self.version,
        }


# ---------------------------------------------------------------------------
# Payment Header  (Continuation C)
# ---------------------------------------------------------------------------

@dataclass
class PaymentHeader:
    """Payment header embedded in a message.

    Cont. C Claim 1: payment header with amount/currency/payer/payee/proof.
    Cont. C Claims 5-6: nonce for channel replay prevention.
    """
    payment_type: PaymentType = PaymentType.PER_REQUEST
    amount: float = 0.0
    currency: str = "USD"
    payer_address: str = ""
    payee_address: str = ""
    proof_key_id: str = ""
    proof_signature: str = ""
    nonce: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_canonical_dict(self) -> Dict[str, Any]:
        """Deterministic dict for signing the payment proof.

        Cont. C Claim 2: signature over canonical representation of
        payment header.
        """
        return {
            "amount": self.amount,
            "currency": self.currency,
            "nonce": self.nonce,
            "payee_address": self.payee_address,
            "payer_address": self.payer_address,
            "payment_type": int(self.payment_type),
            "proof_key_id": self.proof_key_id,
        }


# ---------------------------------------------------------------------------
# Hop Record  (NRS-5)
# ---------------------------------------------------------------------------

@dataclass
class HopRecord:
    """Single hop in the cryptographic hop-chain.

    NRS-5 Claim 2: hop record with hash linking to preceding record
                    and digital signature from the processing node.
    """
    hop_index: int
    node_id: str
    key_id: str
    prev_hop_hash: str
    message_id: str
    decision: str = "recv"
    confidence: Optional[float] = None
    latency_ms: Optional[float] = None
    hop_hash: str = ""
    signature: str = ""

    def to_canonical_dict(self) -> Dict[str, Any]:
        """Fields that feed into hop_hash computation.

        Excludes hop_hash and signature themselves to avoid circularity.
        """
        return {
            "confidence": self.confidence,
            "decision": self.decision,
            "hop_index": self.hop_index,
            "key_id": self.key_id,
            "latency_ms": self.latency_ms,
            "message_id": self.message_id,
            "node_id": self.node_id,
            "prev_hop_hash": self.prev_hop_hash,
        }

    def to_signable_dict(self) -> Dict[str, Any]:
        """Fields that feed into the hop signature (includes hop_hash)."""
        d = self.to_canonical_dict()
        d["hop_hash"] = self.hop_hash
        return d


# ---------------------------------------------------------------------------
# Message / Signed Envelope  (NRS-5 + Cont. A + Cont. C)
# ---------------------------------------------------------------------------

@dataclass
class Message:
    """Top-level NRSIP message (signed envelope).

    NRS-5 Claim 1: canonical message, signer_id, key_id, digital signature.
    NRS-5 Claim 7: system with canonicalization + signature + hop-chain
                    + transport.
    Cont. A Claim 1: canonical payload includes fixed header.
    Cont. C Claim 1: optional payment header.
    """
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    message_type: str = "request"
    payload: Dict[str, Any] = field(default_factory=dict)
    signer_id: str = ""
    key_id: str = ""
    signature: str = ""
    # Envelope protocol version for compatibility negotiation. We keep this
    # out of the canonical signed payload in Phase 0 to avoid wire/signature
    # breakage during the deprecation window.
    nrsip_version: str = "1.0.0"
    # Optional proto-canonical envelope evidence carried out-of-band from the
    # signed payload so it never changes signature validity.
    proto_canonical_sha256: Optional[str] = None
    proto_canonical_wire_base64: Optional[str] = None
    header: NRSIPHeader = field(default_factory=NRSIPHeader)
    payment: Optional[PaymentHeader] = None
    hops: List[HopRecord] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    # ------------------------------------------------------------------
    # Canonical form generation
    # ------------------------------------------------------------------

    def canonical_signed_payload(self) -> str:
        """Produce the canonical JSON string that is signed.

        NRS-5 Claim 1: signed payload = {message, signer_id, key_id}.
        Cont. A Claim 1: fixed header is part of the canonical payload.

        Deterministic: sorted keys, compact separators, no whitespace.
        """
        obj: Dict[str, Any] = {
            "header": self.header.to_canonical_dict(),
            "key_id": self.key_id,
            "message_id": self.message_id,
            "message_type": self.message_type,
            "payload": _deep_sort(self.payload),
            "signer_id": self.signer_id,
        }
        if self.payment is not None:
            obj["payment"] = self.payment.to_canonical_dict()
        return json.dumps(obj, sort_keys=True, separators=(",", ":"))

    def to_signable_proto(self):
        """Compatibility shim to generated Phase-1 signable envelope."""
        warnings.warn(
            "Message dataclass transport is compatibility-only; prefer generated proto envelopes",
            DeprecationWarning,
            stacklevel=2,
        )
        from nrsip.nrsip_signing import build_signable_proto_envelope

        return build_signable_proto_envelope(self)

    def canonical_signable_proto_bytes(self) -> bytes:
        """Compatibility shim returning canonical proto bytes for signing."""
        warnings.warn(
            "JSON canonical signing is deprecated for new code; prefer proto canonical bytes",
            DeprecationWarning,
            stacklevel=2,
        )
        from nrsip.nrsip_signing import canonical_proto_bytes

        return canonical_proto_bytes(self)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Full serialization for wire transport or audit logging."""
        out = {
            "message_id": self.message_id,
            "message_type": self.message_type,
            "payload": self.payload,
            "signer_id": self.signer_id,
            "key_id": self.key_id,
            "nrsip_version": self.nrsip_version,
            "signature": self.signature,
            "header": self.header.to_canonical_dict(),
            "payment": self.payment.to_canonical_dict() if self.payment else None,
            "hops": [asdict(h) for h in self.hops],
            "created_at": self.created_at,
        }
        if self.proto_canonical_sha256:
            out["_proto_canonical_sha256"] = self.proto_canonical_sha256
        if self.proto_canonical_wire_base64:
            out["_proto_canonical_wire_base64"] = self.proto_canonical_wire_base64
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Message":
        """Reconstruct a Message from its dict representation."""
        hdr_d = d.get("header", {})
        header = NRSIPHeader(
            version=hdr_d.get("version", 1),
            flags=hdr_d.get("flags", 0),
            ttl=hdr_d.get("ttl", 64),
            sequence=hdr_d.get("sequence", 0),
            qos=QoSPriority(hdr_d.get("qos", QoSPriority.STANDARD)),
            source_validation_tier=ValidationTier(
                hdr_d.get("source_validation_tier", ValidationTier.T1_CORTICAL)
            ),
            destination_validation_tier=ValidationTier(
                hdr_d.get(
                    "destination_validation_tier", ValidationTier.T1_CORTICAL
                )
            ),
        )

        pay_d = d.get("payment")
        payment: Optional[PaymentHeader] = None
        if pay_d is not None:
            payment = PaymentHeader(
                payment_type=PaymentType(pay_d.get("payment_type", 0)),
                amount=pay_d.get("amount", 0.0),
                currency=pay_d.get("currency", "USD"),
                payer_address=pay_d.get("payer_address", ""),
                payee_address=pay_d.get("payee_address", ""),
                proof_key_id=pay_d.get("proof_key_id", ""),
                proof_signature=pay_d.get("proof_signature", ""),
                nonce=pay_d.get("nonce", uuid.uuid4().hex),
            )

        hops: List[HopRecord] = []
        for h in d.get("hops", []):
            hops.append(HopRecord(
                hop_index=h["hop_index"],
                node_id=h["node_id"],
                key_id=h["key_id"],
                prev_hop_hash=h["prev_hop_hash"],
                message_id=h["message_id"],
                decision=h.get("decision", "recv"),
                confidence=h.get("confidence"),
                latency_ms=h.get("latency_ms"),
                hop_hash=h.get("hop_hash", ""),
                signature=h.get("signature", ""),
            ))

        return cls(
            message_id=d.get("message_id", uuid.uuid4().hex),
            message_type=d.get("message_type", "request"),
            payload=d.get("payload", {}),
            signer_id=d.get("signer_id", ""),
            key_id=d.get("key_id", ""),
            signature=d.get("signature", ""),
            nrsip_version=d.get("nrsip_version", "1.0.0"),
            proto_canonical_sha256=d.get("_proto_canonical_sha256"),
            proto_canonical_wire_base64=d.get("_proto_canonical_wire_base64"),
            header=header,
            payment=payment,
            hops=hops,
            created_at=d.get("created_at", time.time()),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _deep_sort(obj: Any) -> Any:
    """Recursively sort dict keys for deterministic JSON output."""
    if isinstance(obj, dict):
        return {k: _deep_sort(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_deep_sort(item) for item in obj]
    return obj
