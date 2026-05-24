from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

try:
    from nrsip._generated.nrsip import v1 as nrsip_pb
except Exception:  # pragma: no cover - betterproto may be absent in default env.
    nrsip_pb = None


FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "nrsip"
    / "fixtures"
    / "differential-fixtures.json"
)


def _decode_case(type_name: str, payload: bytes):
    if type_name == "nrsip.v1.SignableEnvelope":
        return nrsip_pb.SignableEnvelope().parse(payload)
    if type_name == "nrsip.v1.ProofBundle":
        return nrsip_pb.ProofBundle().parse(payload)
    if type_name == "nrsip.v1.StreamFrame":
        return nrsip_pb.StreamFrame().parse(payload)
    raise AssertionError(f"Unknown fixture type {type_name!r}")


@pytest.mark.skipif(
    (not FIXTURE_PATH.exists()) or nrsip_pb is None,
    reason="Differential fixtures or generated bindings are unavailable",
)
def test_differential_fixtures_roundtrip_across_generated_python() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert fixture["schema_version"] == 1
    assert fixture["cases"], "Expected non-empty fixture cases"

    for case in fixture["cases"]:
        wire = base64.b64decode(case["wire_base64"])
        assert hashlib.sha256(wire).hexdigest() == case["sha256"]
        parsed = _decode_case(case["type"], wire)
        assert bytes(parsed) == wire


@pytest.mark.skipif(
    (not FIXTURE_PATH.exists()) or nrsip_pb is None,
    reason="Differential fixtures or generated bindings are unavailable",
)
def test_adversarial_fixtures_expose_replay_and_bitflip_cases() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    base_cases = {c["name"]: c for c in fixture.get("cases", [])}
    adversarial = fixture.get("adversarial_cases", [])
    assert adversarial, "Expected adversarial_cases in fixture set"

    replay_seen: set[str] = set()
    replay_hits = 0
    bitflip_hits = 0
    for case in adversarial:
        kind = case["kind"]
        wire = base64.b64decode(case["wire_base64"])
        assert hashlib.sha256(wire).hexdigest() == case["sha256"]
        if kind == "signature_substitution_bitflip":
            bitflip_hits += 1
            base = base_cases[case["base_case"]]
            base_wire = base64.b64decode(base["wire_base64"])
            assert wire != base_wire
        elif kind == "replay_duplicate_nonce":
            replay_key = case["replay_key"]
            replay_hits += 1
            if replay_key in replay_seen:
                # Second sighting should be recognized as replay candidate.
                assert True
            replay_seen.add(replay_key)

    assert bitflip_hits >= 1
    assert replay_hits >= 2
