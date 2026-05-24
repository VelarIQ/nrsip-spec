from __future__ import annotations

import base64
import hmac
import hashlib

import pytest

from nrsip.nrsip_messages import Message
from nrsip.nrsip_signing import canonical_proto_bytes, nrsip_pb


pytestmark = pytest.mark.skipif(
    nrsip_pb is None,
    reason="Generated proto bindings are unavailable in this environment",
)


def test_signable_proto_roundtrip_is_byte_identical() -> None:
    msg = Message(
        signer_id="urn:nrsip:mobile_client:demo",
        key_id="k1",
        payload={"a": 1, "b": {"x": True}},
        nrsip_version="1.0.0",
    )
    first = canonical_proto_bytes(msg)
    decoded = nrsip_pb.SignableEnvelope().parse(first)
    second = bytes(decoded)
    assert first == second


def test_single_bit_flip_invalidates_signature_check() -> None:
    msg = Message(
        signer_id="urn:nrsip:validator:demo",
        key_id="k1",
        payload={"value": "ok"},
        nrsip_version="1.0.0",
    )
    key = b"phase1-shared-secret"
    payload = canonical_proto_bytes(msg)
    signature = hmac.new(key, payload, hashlib.sha256).digest()

    tampered = bytearray(payload)
    tampered[0] ^= 0x01
    tampered_sig = hmac.new(key, bytes(tampered), hashlib.sha256).digest()

    assert hmac.compare_digest(signature, signature)
    assert not hmac.compare_digest(signature, tampered_sig)

    # Keep a wire-friendly form around to ensure deterministic bytes can be
    # carried over transport envelopes.
    encoded = base64.b64encode(signature).decode("ascii")
    assert isinstance(encoded, str)
