"""POVI message types and envelope helpers.

POVI (Proof of Validated Inference) rides the existing NRSIP signed
envelope (``nrsip.nrsip_messages.Message``) — it does not invent its own
transport.  Instead, this module defines:

  * Three message-type tags carried in the envelope's ``message_type``
    field: ``POVI_REQUEST`` / ``POVI_RESULT`` / ``POVI_PROOF``.
  * Typed payload dataclasses for each: :class:`PoviRequestPayload`,
    :class:`PoviResultPayload`, :class:`PoviProofPayload`.
  * ``build_*`` helpers that construct a fully-formed signed
    :class:`~nrsip.nrsip_messages.Message` ready to put on the wire.
  * ``parse_*`` helpers that reverse the build operation, validating the
    envelope signature and message_type tag in the process.

Every POVI message is signed using ``nrsip.nrsip_signing.sign_envelope``
so the canonical-payload + key_id rules patented under NRS-5 Claim 1
apply unchanged.

Patent coverage:
    NRS-5 Claims 1-7 (signed envelope, canonical payload).
    PoVI consensus (independent claim set): determinism-based multi-
    validator agreement carried over a signed transport.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from nrsip.nrsip_messages import Message, NRSIPHeader, QoSPriority, ValidationTier
from nrsip.nrsip_signing import (
    PROTO_CANONICAL_SHA256_FIELD,
    PROTO_CANONICAL_WIRE_BASE64_FIELD,
    attach_proto_envelope_evidence,
    sign_envelope,
    verify_envelope,
    verify_proto_envelope_evidence,
)


# ---------------------------------------------------------------------------
# Message type tags
# ---------------------------------------------------------------------------

POVI_REQUEST = "povi_request"
POVI_RESULT = "povi_result"
POVI_PROOF = "povi_proof"

POVI_MESSAGE_TYPES = frozenset({POVI_REQUEST, POVI_RESULT, POVI_PROOF})


# ---------------------------------------------------------------------------
# Typed payloads
# ---------------------------------------------------------------------------


@dataclass
class PoviRequestPayload:
    """Payload sent from coordinator → validator.

    Carries everything a validator needs to deterministically reproduce the
    inference and return a comparable :class:`PoviResultPayload`.

    Fields
    ------
    round_id:
        Globally-unique round identifier (16 hex chars). Coordinator
        generates this; validators echo it in their result payloads so
        the coordinator can correlate fan-out responses.
    query_hash:
        SHA-256 hex of the canonical query that is being validated.  Two
        coordinators issuing the same query MUST produce the same
        ``query_hash`` so cross-coordinator caching/dedup is possible.
    domain:
        Logical domain tag (e.g. ``"medical"``, ``"general"``).  Some
        validators may decline domains they are not attested for.
    processing_mode:
        One of ``"DETERMINISTIC"`` / ``"HYBRID"`` / ``"CREATIVE"``.
        Validators MUST honour this — running a different mode than
        requested is itself a disagreement.
    tier:
        Validation tier the coordinator wants the validator to use
        (``"T0"``..``"T4"``).  ``T4_SYNTHESIS`` is required for L4
        immutable-fact archival.
    deadline_ms:
        Soft deadline (epoch ms) by which the validator should respond.
        Late results are still accepted but are flagged as ``LATE`` in
        the consensus engine's evidence.
    metadata:
        Free-form JSON-safe metadata (e.g. caller hints).  Validators
        SHOULD ignore unknown keys.
    """

    round_id: str
    query_hash: str
    domain: str = "general"
    processing_mode: str = "DETERMINISTIC"
    tier: str = "T1"
    deadline_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_id": self.round_id,
            "query_hash": self.query_hash,
            "domain": self.domain,
            "processing_mode": self.processing_mode,
            "tier": self.tier,
            "deadline_ms": self.deadline_ms,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PoviRequestPayload":
        return cls(
            round_id=d["round_id"],
            query_hash=d["query_hash"],
            domain=d.get("domain", "general"),
            processing_mode=d.get("processing_mode", "DETERMINISTIC"),
            tier=d.get("tier", "T1"),
            deadline_ms=int(d.get("deadline_ms", 0)),
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass
class PoviResultPayload:
    """Payload sent from validator → coordinator.

    Fields mirror :class:`nrsip.povi.ValidatorResult` but include the
    ``round_id`` so the coordinator can correlate fan-out responses, and
    the ``query_hash`` so the result can be independently bound back to
    the request that produced it.
    """

    round_id: str
    query_hash: str
    validator_id: str
    provider: str
    region: str
    activation_hash: str
    h_score: float
    validation_result: str
    processing_mode: str
    tier: str
    processing_time_ms: float
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PoviResultPayload":
        return cls(
            round_id=d["round_id"],
            query_hash=d["query_hash"],
            validator_id=d["validator_id"],
            provider=d["provider"],
            region=d["region"],
            activation_hash=d["activation_hash"],
            h_score=float(d["h_score"]),
            validation_result=d["validation_result"],
            processing_mode=d["processing_mode"],
            tier=d["tier"],
            processing_time_ms=float(d["processing_time_ms"]),
            timestamp_ms=int(d.get("timestamp_ms", time.time() * 1000)),
        )


@dataclass
class PoviProofPayload:
    """Payload sent from coordinator → callers / archives.

    Mirrors :class:`nrsip.povi.PoVIProof` plus the ``verdict`` enum value
    and ``proof_hash`` so the proof is fully self-describing.  Callers can
    independently recompute ``proof_hash`` from the other fields and
    compare to detect tampering.
    """

    round_id: str
    query_hash: str
    consensus_hash: str
    verdict: str
    validators: List[str]
    regions: List[str]
    providers: List[str]
    h_score: float
    timestamp_ms: int
    proof_hash: str
    validators_count: int = 0
    agreeing_count: int = 0
    disagreeing_validators: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PoviProofPayload":
        return cls(
            round_id=d["round_id"],
            query_hash=d["query_hash"],
            consensus_hash=d["consensus_hash"],
            verdict=d["verdict"],
            validators=list(d.get("validators", [])),
            regions=list(d.get("regions", [])),
            providers=list(d.get("providers", [])),
            h_score=float(d.get("h_score", 0.0)),
            timestamp_ms=int(d.get("timestamp_ms", time.time() * 1000)),
            proof_hash=d["proof_hash"],
            validators_count=int(d.get("validators_count", 0)),
            agreeing_count=int(d.get("agreeing_count", 0)),
            disagreeing_validators=list(d.get("disagreeing_validators", [])),
        )


# ---------------------------------------------------------------------------
# Envelope builders / parsers
# ---------------------------------------------------------------------------


def _default_header(tier: str) -> NRSIPHeader:
    """Default NRSIP header for POVI traffic.

    POVI rides at QoS=HIGH so consensus rounds aren't starved by bulk
    traffic, with TTL=8 (POVI flows are short-haul: coordinator →
    validator → coordinator).
    """
    tier_map = {
        "T0": ValidationTier.T0_SENSORY,
        "T1": ValidationTier.T1_CORTICAL,
        "T2": ValidationTier.T2_ASSOCIATION,
        "T3": ValidationTier.T3_PREFRONTAL,
        "T4": ValidationTier.T4_SYNTHESIS,
    }
    vt = tier_map.get(tier, ValidationTier.T1_CORTICAL)
    return NRSIPHeader(
        version=1,
        flags=0,
        ttl=8,
        sequence=0,
        qos=QoSPriority.HIGH,
        source_validation_tier=vt,
        destination_validation_tier=vt,
    )


def build_povi_request(
    payload: PoviRequestPayload,
    *,
    signer_id: str,
    key_id: str,
    signing_key: str,
    message_id: Optional[str] = None,
) -> Message:
    """Build a signed POVI_REQUEST envelope ready for transport."""
    msg = Message(
        message_id=message_id or uuid.uuid4().hex,
        message_type=POVI_REQUEST,
        payload=payload.to_dict(),
        signer_id=signer_id,
        key_id=key_id,
        header=_default_header(payload.tier),
    )
    msg.signature = sign_envelope(msg, signing_key)
    attach_proto_envelope_evidence(msg)
    return msg


def build_povi_result(
    payload: PoviResultPayload,
    *,
    signer_id: str,
    key_id: str,
    signing_key: str,
    message_id: Optional[str] = None,
) -> Message:
    """Build a signed POVI_RESULT envelope ready for transport."""
    msg = Message(
        message_id=message_id or uuid.uuid4().hex,
        message_type=POVI_RESULT,
        payload=payload.to_dict(),
        signer_id=signer_id,
        key_id=key_id,
        header=_default_header(payload.tier),
    )
    msg.signature = sign_envelope(msg, signing_key)
    attach_proto_envelope_evidence(msg)
    return msg


def build_povi_proof(
    payload: PoviProofPayload,
    *,
    signer_id: str,
    key_id: str,
    signing_key: str,
    message_id: Optional[str] = None,
) -> Message:
    """Build a signed POVI_PROOF envelope ready for transport / archival."""
    msg = Message(
        message_id=message_id or uuid.uuid4().hex,
        message_type=POVI_PROOF,
        payload=payload.to_dict(),
        signer_id=signer_id,
        key_id=key_id,
        header=_default_header("T2"),
    )
    msg.signature = sign_envelope(msg, signing_key)
    attach_proto_envelope_evidence(msg)
    return msg


def parse_povi_request(msg: Message, signing_key: str) -> PoviRequestPayload:
    """Verify signature + message_type tag, then return typed payload.

    Raises ``ValueError`` on signature failure or wrong message type.
    """
    if msg.message_type != POVI_REQUEST:
        raise ValueError(f"expected message_type={POVI_REQUEST!r}, got {msg.message_type!r}")
    if not verify_envelope(msg, signing_key):
        raise ValueError("POVI_REQUEST envelope signature failed verification")
    if not verify_proto_envelope_evidence(msg):
        raise ValueError("POVI_REQUEST proto-canonical envelope evidence mismatch")
    return PoviRequestPayload.from_dict(msg.payload)


def parse_povi_result(msg: Message, signing_key: str) -> PoviResultPayload:
    if msg.message_type != POVI_RESULT:
        raise ValueError(f"expected message_type={POVI_RESULT!r}, got {msg.message_type!r}")
    if not verify_envelope(msg, signing_key):
        raise ValueError("POVI_RESULT envelope signature failed verification")
    if not verify_proto_envelope_evidence(msg):
        raise ValueError("POVI_RESULT proto-canonical envelope evidence mismatch")
    return PoviResultPayload.from_dict(msg.payload)


def parse_povi_proof(msg: Message, signing_key: str) -> PoviProofPayload:
    if msg.message_type != POVI_PROOF:
        raise ValueError(f"expected message_type={POVI_PROOF!r}, got {msg.message_type!r}")
    if not verify_envelope(msg, signing_key):
        raise ValueError("POVI_PROOF envelope signature failed verification")
    if not verify_proto_envelope_evidence(msg):
        raise ValueError("POVI_PROOF proto-canonical envelope evidence mismatch")
    return PoviProofPayload.from_dict(msg.payload)


__all__ = [
    "POVI_REQUEST",
    "POVI_RESULT",
    "POVI_PROOF",
    "POVI_MESSAGE_TYPES",
    "PoviRequestPayload",
    "PoviResultPayload",
    "PoviProofPayload",
    "build_povi_request",
    "build_povi_result",
    "build_povi_proof",
    "parse_povi_request",
    "parse_povi_result",
    "parse_povi_proof",
]
