from __future__ import annotations

import hashlib
import json
import os

from nrsip.nrsip_messages import Message
from nrsip.nrsip_signing import canonical_message_proto_bytes, sign_envelope
from nrsip.transaction_ledger import envelope_hash

_HMAC_KEY = "k" * 32


def test_envelope_hash_defaults_to_proto_canonical_bytes() -> None:
    msg = Message(signer_id="alice", key_id="k1", payload={"amount": 42})
    msg.signature = sign_envelope(msg, _HMAC_KEY)
    envelope = msg.to_dict()

    os.environ.pop("NRSIP_ENVELOPE_HASH_MODE", None)
    actual = envelope_hash(envelope)
    expected = hashlib.sha256(canonical_message_proto_bytes(msg)).hexdigest()

    assert actual == expected


def test_envelope_hash_legacy_json_mode_override() -> None:
    msg = Message(signer_id="alice", key_id="k1", payload={"amount": 42})
    msg.signature = sign_envelope(msg, _HMAC_KEY)
    envelope = msg.to_dict()

    proto_hash = hashlib.sha256(canonical_message_proto_bytes(msg)).hexdigest()
    expected_json_hash = hashlib.sha256(
        json.dumps(envelope, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()

    os.environ["NRSIP_ENVELOPE_HASH_MODE"] = "json"
    try:
        actual = envelope_hash(envelope)
    finally:
        os.environ.pop("NRSIP_ENVELOPE_HASH_MODE", None)

    assert actual == expected_json_hash
    assert actual != proto_hash
