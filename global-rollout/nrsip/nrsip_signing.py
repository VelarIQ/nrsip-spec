"""
NRSIP Signing and Verification — global-rollout port.

Self-contained cryptographic signing primitives for the NRSIP transport.
No imports from the nrs/ root package.

Patent coverage:
  - NRS-5 Claim 1: digital signature over canonical signed payload.
  - NRS-5 Claim 2: per-hop signatures with hash linkage.
  - NRS-5 Claims 3-4: hop-chain linkage verification (empty chain
    rejection, hash-linkage between consecutive hops).
  - NRS-5 Claim 5: hop signature verification using key_id.
  - NRS-5 Claim 6: key resolution with revocation support.
  - NRS-5 Claim 7: message canonicalization module + digital signature
    module.
  - Cont. C Claim 2: signature over canonical payment header.

Uses HMAC-SHA256 with shared symmetric keys (stdlib only).  The API is
structured so that swapping to Ed25519 or a post-quantum scheme requires
changing only ``_raw_sign`` / ``_raw_verify``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from nrsip.nrsip_messages import HopRecord, Message, PaymentHeader
try:
    from nrsip._generated.nrsip import v1 as nrsip_pb
except Exception:  # pragma: no cover - generated bindings are optional until Phase 1 lands.
    nrsip_pb = None

try:
    from nrsip.pqc_keyexchange import DilithiumProvider
    _dilithium = DilithiumProvider()
    _pq_signing_available = True
except (ImportError, Exception):
    _dilithium = None
    _pq_signing_available = False


PROTO_CANONICAL_SHA256_FIELD = "_proto_canonical_sha256"
PROTO_CANONICAL_WIRE_BASE64_FIELD = "_proto_canonical_wire_base64"


# ---------------------------------------------------------------------------
# Canonical form helpers
# ---------------------------------------------------------------------------

def canonical_json(obj: Any) -> str:
    """Produce a deterministic JSON string (sorted keys, compact separators).

    NRS-5 Claim 1 / Claim 7: canonical representation of a message.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def canonical_bytes(obj: Any) -> bytes:
    """UTF-8 encoding of the canonical JSON form."""
    return canonical_json(obj).encode("utf-8")


# ---------------------------------------------------------------------------
# Low-level HMAC-SHA256 primitives
# ---------------------------------------------------------------------------

def _raw_sign(key: bytes, data: bytes) -> bytes:
    """Compute HMAC-SHA256(key, data).

    Deterministic: same key + data always yields the same tag.
    """
    return hmac.new(key, data, hashlib.sha256).digest()


def _raw_verify(key: bytes, data: bytes, tag: bytes) -> bool:
    """Constant-time comparison of HMAC-SHA256 tag."""
    expected = _raw_sign(key, data)
    return hmac.compare_digest(expected, tag)


_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def _parse_semver(value: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.fullmatch((value or "").strip())
    if not match:
        return (1, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _proto_fallback_header_dict(msg: Message) -> Dict[str, Any]:
    major, minor, patch = _parse_semver(getattr(msg, "nrsip_version", "1.0.0"))
    return {
        "nrsip_version": {"major": major, "minor": minor, "patch": patch},
        "message_id": msg.message_id,
        "message_type": msg.message_type,
        "ttl": max(0, int(msg.header.ttl)),
        "sequence": max(0, int(msg.header.sequence)),
        "qos": max(0, int(msg.header.qos)),
        "source_id": msg.signer_id,
        "destination_id": "",
        "issued_at_unix_ms": max(0, int(msg.created_at * 1000)),
        "expires_at_unix_ms": 0,
        "nonce": "",
        "attributes": {},
    }


def _proto_fallback_payment_dict(msg: Message) -> Dict[str, Any]:
    if msg.payment is None:
        return {}
    amount_minor = int(round(float(msg.payment.amount) * 100))
    return {
        "rail": str(int(msg.payment.payment_type)),
        "currency": msg.payment.currency,
        "payer_id": msg.payment.payer_address,
        "payee_id": msg.payment.payee_address,
        "reference": msg.payment.nonce,
        "amount_minor": max(0, amount_minor),
        "payment_commitment": "",
    }


def _proto_fallback_hops_dict(msg: Message) -> List[Dict[str, Any]]:
    return [
        {
            "hop_index": max(0, int(h.hop_index)),
            "node_id": h.node_id,
            "previous_hop_hash": h.prev_hop_hash,
            "hop_hash": h.hop_hash,
            "observed_at_unix_ms": 0,
            "decision": h.decision,
        }
        for h in msg.hops
    ]


def _proto_fallback_signable_wire(msg: Message) -> bytes:
    # Deterministic stand-in when generated protobuf bindings are unavailable.
    # Keeps proto-canonical signing/evidence codepaths active in local/dev envs.
    obj = {
        "__proto_fallback__": "nrsip.v1.SignableEnvelope",
        "header": _proto_fallback_header_dict(msg),
        "payload": msg.payload,
        "hops": _proto_fallback_hops_dict(msg),
        "payment": _proto_fallback_payment_dict(msg),
    }
    return canonical_bytes(obj)


def _proto_fallback_message_wire(msg: Message) -> bytes:
    obj = {
        "__proto_fallback__": "nrsip.v1.MessageEnvelope",
        "header": _proto_fallback_header_dict(msg),
        "payload": msg.payload,
        "hops": _proto_fallback_hops_dict(msg),
        "payment": _proto_fallback_payment_dict(msg),
        "signatures": [
            {
                "signer_id": msg.signer_id,
                "key_id": msg.key_id,
                "algorithm": "hmac-sha256",
                "signature_bytes_b64": msg.signature,
            }
        ]
        if msg.signature
        else [],
    }
    return canonical_bytes(obj)


def build_signable_proto_envelope(msg: Message):
    """Build generated SignableEnvelope from compatibility Message.

    This is Phase-1 compatibility glue while transport handlers still pass
    the hand-written dataclass model.
    """
    if nrsip_pb is None:
        raise RuntimeError("Generated NRSIP bindings are unavailable")
    major, minor, patch = _parse_semver(getattr(msg, "nrsip_version", "1.0.0"))
    header = nrsip_pb.Header(
        nrsip_version=nrsip_pb.Semver(major=major, minor=minor, patch=patch),
        message_id=msg.message_id,
        message_type=msg.message_type,
        ttl=max(0, int(msg.header.ttl)),
        sequence=max(0, int(msg.header.sequence)),
        qos=max(0, int(msg.header.qos)),
        source_id=msg.signer_id,
        destination_id="",
        issued_at_unix_ms=max(0, int(msg.created_at * 1000)),
        expires_at_unix_ms=0,
        nonce=b"",
        attributes={},
    )
    hops = [
        nrsip_pb.Hop(
            hop_index=max(0, int(h.hop_index)),
            node_id=h.node_id,
            previous_hop_hash=bytes.fromhex(h.prev_hop_hash) if h.prev_hop_hash else b"",
            hop_hash=bytes.fromhex(h.hop_hash) if h.hop_hash else b"",
            observed_at_unix_ms=0,
            decision=h.decision,
        )
        for h in msg.hops
    ]
    payment = nrsip_pb.Payment()
    if msg.payment is not None:
        amount_minor = int(round(float(msg.payment.amount) * 100))
        payment = nrsip_pb.Payment(
            rail=str(int(msg.payment.payment_type)),
            currency=msg.payment.currency,
            payer_id=msg.payment.payer_address,
            payee_id=msg.payment.payee_address,
            reference=msg.payment.nonce,
            amount_minor=max(0, amount_minor),
            payment_commitment=b"",
        )
    return nrsip_pb.SignableEnvelope(
        header=header,
        payload=canonical_bytes(msg.payload),
        hops=hops,
        payment=payment,
    )


def canonical_proto_bytes(msg: Message) -> bytes:
    """Canonical proto bytes for the SignableEnvelope view."""
    if nrsip_pb is None:
        return _proto_fallback_signable_wire(msg)
    return bytes(build_signable_proto_envelope(msg))


def build_message_proto_envelope(msg: Message):
    """Build generated MessageEnvelope from compatibility Message."""
    if nrsip_pb is None:
        raise RuntimeError("Generated NRSIP bindings are unavailable")

    signable = build_signable_proto_envelope(msg)
    signatures = []
    if msg.signature:
        signature_bytes = b""
        try:
            signature_bytes = base64.b64decode(msg.signature)
        except Exception:
            # Preserve deterministic envelope bytes even for legacy/non-base64 inputs.
            signature_bytes = msg.signature.encode("utf-8")
        signatures.append(
            nrsip_pb.Signature(
                signer_id=msg.signer_id,
                key_id=msg.key_id,
                algorithm="hmac-sha256",
                signature_bytes=signature_bytes,
            )
        )

    return nrsip_pb.MessageEnvelope(
        header=signable.header,
        payload=signable.payload,
        hops=signable.hops,
        payment=signable.payment,
        signatures=signatures,
    )


def canonical_message_proto_bytes(msg: Message) -> bytes:
    """Canonical proto bytes for the full MessageEnvelope view."""
    if nrsip_pb is None:
        return _proto_fallback_message_wire(msg)
    return bytes(build_message_proto_envelope(msg))


def attach_proto_envelope_evidence(msg: Message, *, include_wire_base64: bool = True) -> Message:
    """Attach proto-canonical evidence onto the compatibility message model."""
    wire = canonical_message_proto_bytes(msg)
    msg.proto_canonical_sha256 = hashlib.sha256(wire).hexdigest()
    if include_wire_base64:
        msg.proto_canonical_wire_base64 = base64.b64encode(wire).decode("ascii")
    return msg


def verify_proto_envelope_evidence(msg: Message) -> bool:
    """Validate proto-canonical envelope evidence when present.

    Returns True when no evidence is attached (non-enforcing).
    """
    expected_sha = getattr(msg, "proto_canonical_sha256", None)
    if not expected_sha:
        # Compatibility fallback for historical payload-carried evidence.
        payload = getattr(msg, "payload", None)
        if isinstance(payload, dict):
            expected_sha = payload.get(PROTO_CANONICAL_SHA256_FIELD)
    if not expected_sha:
        return True
    try:
        actual_sha = hashlib.sha256(canonical_message_proto_bytes(msg)).hexdigest()
    except Exception:
        return False
    return actual_sha == expected_sha


# ---------------------------------------------------------------------------
# Envelope signing  (NRS-5 Claim 1)
# ---------------------------------------------------------------------------

def _force_hmac_signing() -> bool:
    return os.environ.get("NRSIP_FORCE_HMAC_SIGNING", "").lower() in ("1", "true", "yes")


def _use_proto_canonical_signing() -> bool:
    explicit_proto = os.environ.get("NRSIP_PROTO_CANONICAL_SIGNING", "").strip().lower()
    if explicit_proto:
        return explicit_proto in ("1", "true", "yes", "on")

    # Legacy escape hatch during migration windows.
    explicit_json = os.environ.get("NRSIP_JSON_CANONICAL_SIGNING", "").strip().lower()
    if explicit_json:
        return not (explicit_json in ("1", "true", "yes", "on"))

    # Phase-1 default: prefer generated proto canonical bytes.
    return True


def _envelope_signing_bytes(msg: Message) -> bytes:
    if _use_proto_canonical_signing():
        return canonical_proto_bytes(msg)
    return msg.canonical_signed_payload().encode("utf-8")


def sign_envelope(msg: Message, signing_key: str) -> str:
    """Sign the canonical payload of *msg* and return a base64 signature.

    NRS-5 Claim 1: digitally signing the signed payload comprising
    the message, signer identifier, and key identifier.

    When OQS/Dilithium is available and the key is long enough to be a
    Dilithium secret key (>32 bytes), the PQ path is used.  Otherwise
    falls back to HMAC-SHA256.  The ``pq_signed`` metadata field on the
    message (if the message object supports it) records which path ran.

    Args:
        msg: The message whose ``canonical_signed_payload()`` will be signed.
        signing_key: Shared secret (or private key material) as a string.

    Returns:
        Base64-encoded signature.
    """
    payload_bytes = _envelope_signing_bytes(msg)
    key_bytes = signing_key.encode("utf-8")

    if not _force_hmac_signing() and _pq_signing_available and len(key_bytes) > 32:
        tag = _dilithium.sign(key_bytes, payload_bytes)
        if hasattr(msg, "meta") and isinstance(msg.meta, dict):
            msg.meta["pq_signed"] = True
        return base64.b64encode(tag).decode("ascii")

    tag = _raw_sign(key_bytes, payload_bytes)
    if hasattr(msg, "meta") and isinstance(msg.meta, dict):
        msg.meta["pq_signed"] = False
    return base64.b64encode(tag).decode("ascii")


def verify_envelope(msg: Message, signing_key: str) -> bool:
    """Verify the envelope signature.

    NRS-5 Claim 1: rejecting receipt when the digital signature fails
    verification.

    Tries Dilithium verification first when the tag is longer than an
    HMAC-SHA256 digest (32 bytes), then falls back to HMAC.

    Args:
        msg: Message with ``signature`` already populated.
        signing_key: The key that should have produced the signature.

    Returns:
        True if the signature is valid, False otherwise.
    """
    if not msg.signature:
        return False
    try:
        tag = base64.b64decode(msg.signature)
    except Exception:
        return False
    payload_bytes = _envelope_signing_bytes(msg)
    key_bytes = signing_key.encode("utf-8")

    if not _force_hmac_signing() and _pq_signing_available and len(tag) > 32:
        try:
            if _dilithium.verify(key_bytes, payload_bytes, tag):
                return verify_proto_envelope_evidence(msg)
            return False
        except Exception as exc:
            import logging as _lg
            _lg.getLogger("nrs.signing").warning(
                "PQ Dilithium verify raised %s — rejecting (not falling through to HMAC)", exc
            )
            return False

    if _raw_verify(key_bytes, payload_bytes, tag):
        return verify_proto_envelope_evidence(msg)

    # Compatibility fallback: if proto canonical signing is enabled, still
    # accept legacy JSON canonical signatures during migration windows.
    if _use_proto_canonical_signing():
        legacy_payload = msg.canonical_signed_payload().encode("utf-8")
        if _raw_verify(key_bytes, legacy_payload, tag):
            return verify_proto_envelope_evidence(msg)
        return False
    return False


# ---------------------------------------------------------------------------
# Hop-chain signing  (NRS-5 Claims 2, 5)
# ---------------------------------------------------------------------------

def compute_hop_hash(hop: HopRecord) -> str:
    """SHA-256 hash of the canonical hop fields.

    NRS-5 Claim 2: hash linking to a preceding hop record.
    """
    data = canonical_bytes(hop.to_canonical_dict())
    return hashlib.sha256(data).hexdigest()


def sign_hop(hop: HopRecord, signing_key: str) -> HopRecord:
    """Compute hop_hash and sign the hop record in place.

    NRS-5 Claim 2: digital signature from a node processing the hop.

    The hop_hash is computed first from the canonical fields, then the
    signature covers canonical_fields + hop_hash to bind them together.
    Uses Dilithium when available and the key is long enough; otherwise
    falls back to HMAC-SHA256.

    Args:
        hop: HopRecord to sign (modified in place and returned).
        signing_key: Node's signing key.

    Returns:
        The same HopRecord with ``hop_hash``, ``signature``, and
        ``pq_signed`` populated.
    """
    hop.hop_hash = compute_hop_hash(hop)
    signable = canonical_bytes(hop.to_signable_dict())
    key_bytes = signing_key.encode("utf-8")

    if not _force_hmac_signing() and _pq_signing_available and len(key_bytes) > 32:
        tag = _dilithium.sign(key_bytes, signable)
        hop.signature = base64.b64encode(tag).decode("ascii")
        if hasattr(hop, "pq_signed"):
            hop.pq_signed = True
        return hop

    tag = _raw_sign(key_bytes, signable)
    hop.signature = base64.b64encode(tag).decode("ascii")
    if hasattr(hop, "pq_signed"):
        hop.pq_signed = False
    return hop


def verify_hop(hop: HopRecord, signing_key: str) -> bool:
    """Verify a single hop record's hash and signature.

    NRS-5 Claim 5: rejecting when hop record signature fails verification
    using a key corresponding to the key identifier.

    Tries Dilithium verification when the signature is longer than a
    standard HMAC-SHA256 digest, then falls back to HMAC.

    Returns:
        True if both the hop_hash and the signature are valid.
    """
    expected_hash = compute_hop_hash(hop)
    if hop.hop_hash != expected_hash:
        return False
    if not hop.signature:
        return False
    try:
        tag = base64.b64decode(hop.signature)
    except Exception:
        return False
    signable = canonical_bytes(hop.to_signable_dict())
    key_bytes = signing_key.encode("utf-8")

    if not _force_hmac_signing() and _pq_signing_available and len(tag) > 32:
        try:
            if _dilithium.verify(key_bytes, signable, tag):
                return True
            return False
        except Exception as exc:
            import logging as _lg
            _lg.getLogger("nrs.signing").warning(
                "PQ Dilithium verify_hop raised %s — rejecting (not falling through to HMAC)", exc
            )
            return False

    return _raw_verify(key_bytes, signable, tag)


# ---------------------------------------------------------------------------
# Hop-chain linkage verification  (NRS-5 Claims 3, 4)
# ---------------------------------------------------------------------------

def verify_hop_chain_linkage(hops: List[HopRecord]) -> Tuple[bool, str]:
    """Verify that prev_hop_hash fields form a valid chain.

    NRS-5 Claim 3: rejecting when hop-chain is missing or empty.
    NRS-5 Claim 4: rejecting when hash-linkage fails.

    Returns:
        (valid, reason) tuple.
    """
    if not hops:
        return False, "hop-chain is empty"

    if hops[0].prev_hop_hash != "":
        return False, "first hop must have empty prev_hop_hash"

    for i in range(1, len(hops)):
        expected_prev = hops[i - 1].hop_hash
        if hops[i].prev_hop_hash != expected_prev:
            return (
                False,
                f"hop {i} prev_hop_hash mismatch: "
                f"expected {expected_prev!r}, got {hops[i].prev_hop_hash!r}",
            )
    return True, "hop-chain linkage valid"


def verify_hop_chain(
    hops: List[HopRecord],
    key_resolver: "KeyResolver",
    expected_message_id: str,
) -> Tuple[bool, str]:
    """Full hop-chain verification: linkage + per-hop signatures + message_id binding.

    NRS-5 Claims 2-5 combined.

    Args:
        hops: The hop list from the message.
        key_resolver: Object that maps (node_id, key_id) -> signing_key.
        expected_message_id: The message_id that every hop must reference.

    Returns:
        (valid, reason) tuple.
    """
    ok, reason = verify_hop_chain_linkage(hops)
    if not ok:
        return False, reason

    for i, hop in enumerate(hops):
        if hop.message_id != expected_message_id:
            return False, f"hop {i} message_id mismatch"

        key = key_resolver.resolve(hop.node_id, hop.key_id)
        if key is None:
            return False, f"hop {i} key unknown or revoked: {hop.key_id}"

        if not verify_hop(hop, key):
            return False, f"hop {i} signature verification failed"

    return True, "hop-chain fully verified"


# ---------------------------------------------------------------------------
# Payment proof signing  (Continuation C Claim 2)
# ---------------------------------------------------------------------------

def sign_payment_proof(payment: PaymentHeader, signing_key: str) -> str:
    """Sign the canonical payment header and return base64 signature.

    Cont. C Claim 2: verifying a digital signature over a canonical
    representation of the payment header.
    """
    data = canonical_bytes(payment.to_canonical_dict())
    tag = _raw_sign(signing_key.encode("utf-8"), data)
    return base64.b64encode(tag).decode("ascii")


def verify_payment_proof(payment: PaymentHeader, signing_key: str) -> bool:
    """Verify the payment proof signature.

    Cont. C Claim 2.
    """
    if not payment.proof_signature:
        return False
    try:
        tag = base64.b64decode(payment.proof_signature)
    except Exception:
        return False
    data = canonical_bytes(payment.to_canonical_dict())
    return _raw_verify(signing_key.encode("utf-8"), data, tag)


# ---------------------------------------------------------------------------
# Key resolver protocol
# ---------------------------------------------------------------------------

class KeyResolver:
    """Maps (node_id, key_id) pairs to signing keys.

    NRS-5 Claim 5 / Claim 6: verification using key corresponding to
    key identifier; rejecting unknown/revoked keys.

    Subclass or replace with any object that implements ``resolve``.
    """

    def __init__(
        self,
        keys: Optional[Dict[str, str]] = None,
        revoked: Optional[set] = None,
    ) -> None:
        self._keys: Dict[str, str] = keys or {}
        self._revoked: set = revoked or set()

    def register(self, key_id: str, signing_key: str) -> None:
        """Register a key_id -> signing_key mapping."""
        self._keys[key_id] = signing_key

    def revoke(self, key_id: str) -> None:
        """Mark a key_id as revoked."""
        self._revoked.add(key_id)

    def resolve(self, node_id: str, key_id: str) -> Optional[str]:
        """Return the signing key for *key_id*, or None if unknown/revoked.

        NRS-5 Claim 5: key corresponding to key identifier.
        """
        if key_id in self._revoked:
            return None
        return self._keys.get(key_id)
