from __future__ import annotations

import pytest

from nrsip.povi_messages import (
    PoviProofPayload,
    PoviRequestPayload,
    PoviResultPayload,
    build_povi_proof,
    build_povi_request,
    build_povi_result,
    parse_povi_proof,
    parse_povi_request,
    parse_povi_result,
)

_HMAC_KEY = "k" * 32


def test_build_and_parse_povi_request_with_proto_evidence() -> None:
    payload = PoviRequestPayload(round_id="r1", query_hash="q1", tier="T1")
    msg = build_povi_request(
        payload,
        signer_id="validator-a",
        key_id="k1",
        signing_key=_HMAC_KEY,
    )
    assert msg.proto_canonical_sha256
    parsed = parse_povi_request(msg, _HMAC_KEY)
    assert parsed.round_id == "r1"


def test_build_and_parse_povi_result_with_proto_evidence() -> None:
    payload = PoviResultPayload(
        round_id="r1",
        query_hash="q1",
        validator_id="v1",
        provider="p",
        region="r",
        activation_hash="a",
        h_score=0.9,
        validation_result="accept",
        processing_mode="DETERMINISTIC",
        tier="T1",
        processing_time_ms=1.0,
    )
    msg = build_povi_result(
        payload,
        signer_id="validator-a",
        key_id="k1",
        signing_key=_HMAC_KEY,
    )
    assert msg.proto_canonical_sha256
    parsed = parse_povi_result(msg, _HMAC_KEY)
    assert parsed.validator_id == "v1"


def test_build_and_parse_povi_proof_with_proto_evidence() -> None:
    payload = PoviProofPayload(
        round_id="r1",
        query_hash="q1",
        consensus_hash="c",
        verdict="agree",
        validators=["v1"],
        regions=["us"],
        providers=["p"],
        h_score=0.8,
        timestamp_ms=1,
        proof_hash="proof",
    )
    msg = build_povi_proof(
        payload,
        signer_id="coordinator",
        key_id="k1",
        signing_key=_HMAC_KEY,
    )
    assert msg.proto_canonical_sha256
    parsed = parse_povi_proof(msg, _HMAC_KEY)
    assert parsed.proof_hash == "proof"


def test_parse_rejects_tampered_proto_envelope_evidence() -> None:
    payload = PoviRequestPayload(round_id="r1", query_hash="q1", tier="T1")
    msg = build_povi_request(
        payload,
        signer_id="validator-a",
        key_id="k1",
        signing_key=_HMAC_KEY,
    )
    msg.proto_canonical_sha256 = "0" * 64

    with pytest.raises(ValueError, match="failed verification"):
        parse_povi_request(msg, _HMAC_KEY)
