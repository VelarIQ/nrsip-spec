"""Unit tests for NRSIP transport, messages, signing, and hop-chain (pure protocol, no I/O)."""

from __future__ import annotations

import importlib
import json
import pathlib
from typing import Iterable

import pytest

from nrsip.nrsip_messages import (
    HopRecord,
    Message,
    NRSIPHeader,
    PaymentHeader,
    PaymentType,
    QoSPriority,
    ValidationTier,
)
from nrsip.nrsip_signing import (
    KeyResolver,
    attach_proto_envelope_evidence,
    canonical_json,
    compute_hop_hash,
    sign_envelope,
    sign_hop,
    sign_payment_proof,
    verify_envelope,
    verify_hop,
    verify_hop_chain,
    verify_hop_chain_linkage,
    verify_payment_proof,
)
from nrsip.nrsip_transport import (
    AccessPolicy,
    QoSScheduler,
    TransportPipeline,
    Verdict,
    build_signed_message,
)
from nrsip.version import CompatibilityMatrix


# HMAC path in nrsip_signing uses keys with len <= 32 bytes (PQ when > 32).
_HMAC_KEY = "k" * 32


def _nrsip_py_modules() -> Iterable[str]:
    """Top-level nrsip package modules (one file per submodule)."""
    here = pathlib.Path(__file__).resolve().parent.parent
    for p in sorted(here.glob("*.py")):
        stem = p.stem
        if stem.startswith("test_"):
            continue
        yield f"nrsip.{stem}"


class TestImportSmoke:
    def test_core_protocol_modules_import(self) -> None:
        import nrsip.nrsip_messages  # noqa: F401
        import nrsip.nrsip_signing  # noqa: F401
        import nrsip.nrsip_transport  # noqa: F401
        import nrsip.integrity_gates  # noqa: F401

    @pytest.mark.parametrize("modname", list(_nrsip_py_modules()))
    def test_all_nrsip_submodules_import(self, modname: str) -> None:
        importlib.import_module(modname)


class TestMessageConstruction:
    def test_message_defaults_and_header(self) -> None:
        msg = Message(
            message_type="request",
            payload={"q": "hello"},
            signer_id="signer-1",
            key_id="key-a",
            header=NRSIPHeader(
                ttl=32,
                sequence=7,
                qos=QoSPriority.HIGH,
                source_validation_tier=ValidationTier.T2_ASSOCIATION,
                destination_validation_tier=ValidationTier.T1_CORTICAL,
            ),
        )
        assert msg.message_id
        assert msg.header.ttl == 32
        assert msg.header.qos == QoSPriority.HIGH
        assert "signer-1" in msg.canonical_signed_payload()

    def test_payment_header_canonical_stable(self) -> None:
        pay = PaymentHeader(
            payment_type=PaymentType.PER_REQUEST,
            amount=1.5,
            currency="USD",
            payer_address="p1",
            payee_address="p2",
            proof_key_id="pk",
            nonce="fixed-nonce-1",
        )
        d1 = pay.to_canonical_dict()
        d2 = pay.to_canonical_dict()
        assert d1 == d2
        assert json.loads(canonical_json(d1))["nonce"] == "fixed-nonce-1"

    def test_hop_record_canonical_excludes_sig_material(self) -> None:
        hop = HopRecord(
            hop_index=0,
            node_id="n1",
            key_id="k1",
            prev_hop_hash="",
            message_id="mid",
            decision="recv",
        )
        c = hop.to_canonical_dict()
        assert "hop_hash" not in c
        assert "signature" not in c

    def test_build_signed_message_attaches_proto_evidence(self) -> None:
        msg = build_signed_message(
            signer_id="alice",
            key_id="k1",
            signing_key=_HMAC_KEY,
            dest_tier=ValidationTier.T1_CORTICAL,
        )
        assert msg.proto_canonical_sha256


class TestSigningRoundTrip:
    def test_envelope_sign_verify_hmac(self) -> None:
        msg = Message(
            message_type="request",
            payload={"x": 1},
            signer_id="alice",
            key_id="k1",
            header=NRSIPHeader(ttl=10),
        )
        msg.signature = sign_envelope(msg, _HMAC_KEY)
        assert msg.signature
        assert verify_envelope(msg, _HMAC_KEY)
        assert not verify_envelope(msg, "wrong-key" * 4)

    def test_verify_envelope_rejects_proto_evidence_mismatch(self) -> None:
        msg = Message(
            message_type="request",
            payload={"x": 1},
            signer_id="alice",
            key_id="k1",
            header=NRSIPHeader(ttl=10),
        )
        msg.signature = sign_envelope(msg, _HMAC_KEY)
        msg.proto_canonical_sha256 = "0" * 64
        assert not verify_envelope(msg, _HMAC_KEY)

    def test_hop_sign_verify_round_trip(self) -> None:
        hop = HopRecord(
            hop_index=0,
            node_id="node-a",
            key_id="k1",
            prev_hop_hash="",
            message_id="msg-123",
        )
        sign_hop(hop, _HMAC_KEY)
        assert hop.hop_hash
        assert hop.signature
        assert verify_hop(hop, _HMAC_KEY)
        hop.signature = hop.signature[:-1] + ("a" if hop.signature[-1] != "a" else "b")
        assert not verify_hop(hop, _HMAC_KEY)

    def test_payment_proof_sign_verify(self) -> None:
        pay = PaymentHeader(
            nonce="n1",
            payer_address="alice",
            proof_key_id="k1",
        )
        pay.proof_signature = sign_payment_proof(pay, _HMAC_KEY)
        assert verify_payment_proof(pay, _HMAC_KEY)
        pay.amount = 99.0
        assert not verify_payment_proof(pay, _HMAC_KEY)


class TestSerialization:
    def test_message_to_dict_from_dict_roundtrip(self) -> None:
        hop = HopRecord(
            hop_index=0,
            node_id="n1",
            key_id="k1",
            prev_hop_hash="",
            message_id="mid-1",
        )
        sign_hop(hop, _HMAC_KEY)

        original = Message(
            message_id="fixed-id-001",
            message_type="request",
            payload={"nested": {"a": 1}},
            signer_id="s1",
            key_id="k1",
            signature="sig",
            header=NRSIPHeader(ttl=5, sequence=3, qos=QoSPriority.STANDARD),
            payment=PaymentHeader(amount=0.0, nonce="nonce-x"),
            hops=[hop],
            created_at=12345.0,
        )
        blob = original.to_dict()
        restored = Message.from_dict(blob)
        assert restored.message_id == original.message_id
        assert restored.payload == original.payload
        assert restored.header.ttl == 5
        assert restored.payment is not None
        assert restored.payment.nonce == "nonce-x"
        assert len(restored.hops) == 1
        assert restored.hops[0].hop_hash == hop.hop_hash
        assert restored.hops[0].signature == hop.signature

    def test_json_serializable_dict(self) -> None:
        msg = Message(signer_id="a", key_id="k")
        msg.signature = sign_envelope(msg, _HMAC_KEY)
        d = msg.to_dict()
        s = json.dumps(d)
        back = json.loads(s)
        again = Message.from_dict(back)
        assert verify_envelope(again, _HMAC_KEY)

    def test_proto_canonical_signing_default_and_legacy_fallback(self) -> None:
        import os

        try:
            # Force legacy JSON canonical signing for a migration-compat signature.
            os.environ["NRSIP_JSON_CANONICAL_SIGNING"] = "1"
            os.environ.pop("NRSIP_PROTO_CANONICAL_SIGNING", None)
            msg = Message(signer_id="a", key_id="k", payload={"k": "v"})
            msg.signature = sign_envelope(msg, _HMAC_KEY)
            legacy_sig = msg.signature

            # Default mode now prefers proto canonical signing.
            os.environ.pop("NRSIP_JSON_CANONICAL_SIGNING", None)
            os.environ.pop("NRSIP_PROTO_CANONICAL_SIGNING", None)
            assert verify_envelope(msg, _HMAC_KEY)

            msg.signature = sign_envelope(msg, _HMAC_KEY)
            assert msg.signature != legacy_sig
            assert verify_envelope(msg, _HMAC_KEY)
        finally:
            os.environ.pop("NRSIP_JSON_CANONICAL_SIGNING", None)
            os.environ.pop("NRSIP_PROTO_CANONICAL_SIGNING", None)

    def test_message_default_nrsip_version_present(self) -> None:
        msg = Message(signer_id="a", key_id="k")
        blob = msg.to_dict()
        assert blob["nrsip_version"] == "1.0.0"
        restored = Message.from_dict(blob)
        assert restored.nrsip_version == "1.0.0"

    def test_message_roundtrip_preserves_proto_evidence_fields(self) -> None:
        msg = Message(
            signer_id="a",
            key_id="k",
            proto_canonical_sha256="1" * 64,
            proto_canonical_wire_base64="Zm9v",
        )
        blob = msg.to_dict()
        assert blob["_proto_canonical_sha256"] == "1" * 64
        assert blob["_proto_canonical_wire_base64"] == "Zm9v"
        restored = Message.from_dict(blob)
        assert restored.proto_canonical_sha256 == "1" * 64
        assert restored.proto_canonical_wire_base64 == "Zm9v"

    def test_proto_signing_env_precedence_controls(self) -> None:
        import os
        from nrsip import nrsip_signing

        try:
            os.environ.pop("NRSIP_PROTO_CANONICAL_SIGNING", None)
            os.environ.pop("NRSIP_JSON_CANONICAL_SIGNING", None)
            assert nrsip_signing._use_proto_canonical_signing()

            os.environ["NRSIP_JSON_CANONICAL_SIGNING"] = "1"
            assert not nrsip_signing._use_proto_canonical_signing()

            # Explicit proto toggle takes precedence over legacy JSON escape hatch.
            os.environ["NRSIP_PROTO_CANONICAL_SIGNING"] = "1"
            assert nrsip_signing._use_proto_canonical_signing()
            os.environ["NRSIP_PROTO_CANONICAL_SIGNING"] = "0"
            assert not nrsip_signing._use_proto_canonical_signing()
        finally:
            os.environ.pop("NRSIP_PROTO_CANONICAL_SIGNING", None)
            os.environ.pop("NRSIP_JSON_CANONICAL_SIGNING", None)


class TestHopChain:
    def test_linkage_valid_chain(self) -> None:
        h0 = HopRecord(0, "a", "k", "", "m1")
        h0.hop_hash = "hash0"
        h1 = HopRecord(1, "b", "k", "hash0", "m1")
        h1.hop_hash = "hash1"
        ok, reason = verify_hop_chain_linkage([h0, h1])
        assert ok
        assert "valid" in reason

    def test_linkage_rejects_empty(self) -> None:
        ok, reason = verify_hop_chain_linkage([])
        assert not ok
        assert "empty" in reason.lower()

    def test_linkage_first_hop_must_have_empty_prev(self) -> None:
        h = HopRecord(0, "a", "k", "not-empty", "m1")
        h.hop_hash = "h0"
        ok, _ = verify_hop_chain_linkage([h])
        assert not ok

    def test_verify_hop_chain_full_with_resolver(self) -> None:
        mid = "message-xyz"
        resolver = KeyResolver(keys={"k1": _HMAC_KEY})
        h0 = HopRecord(
            hop_index=0,
            node_id="n0",
            key_id="k1",
            prev_hop_hash="",
            message_id=mid,
        )
        sign_hop(h0, _HMAC_KEY)
        h1 = HopRecord(
            hop_index=1,
            node_id="n1",
            key_id="k1",
            prev_hop_hash=h0.hop_hash,
            message_id=mid,
        )
        sign_hop(h1, _HMAC_KEY)

        ok, reason = verify_hop_chain([h0, h1], resolver, mid)
        assert ok, reason

        ok_bad, _ = verify_hop_chain([h0, h1], resolver, "other-id")
        assert not ok_bad

    def test_append_hop_via_transport_pipeline(self) -> None:
        resolver = KeyResolver(keys={"k1": _HMAC_KEY, "k_node": _HMAC_KEY})
        tiers = {ValidationTier.T1_CORTICAL}
        pipe = TransportPipeline(
            node_id="hop-node",
            node_key_id="k_node",
            signing_key=_HMAC_KEY,
            key_resolver=resolver,
            supported_tiers=tiers,
        )
        msg = build_signed_message(
            signer_id="alice",
            key_id="k1",
            signing_key=_HMAC_KEY,
            payload={"ping": True},
            ttl=4,
            dest_tier=ValidationTier.T1_CORTICAL,
        )
        assert not msg.hops
        res = pipe.receive(msg, source_ip="127.0.0.1")
        assert res.accepted
        assert len(msg.hops) == 1
        hop = msg.hops[0]
        assert hop.node_id == "hop-node"
        assert hop.prev_hop_hash == ""
        assert verify_hop(hop, _HMAC_KEY)


class TestTransportPipelineIntegration:
    def test_receive_accepts_valid_signed_message(self) -> None:
        resolver = KeyResolver(keys={"k1": _HMAC_KEY, "k_node": _HMAC_KEY})
        pipe = TransportPipeline(
            node_id="node-1",
            node_key_id="k_node",
            signing_key=_HMAC_KEY,
            key_resolver=resolver,
            supported_tiers=set(ValidationTier),
            access_policy=AccessPolicy(),
        )
        msg = build_signed_message(
            signer_id="user-1",
            key_id="k1",
            signing_key=_HMAC_KEY,
            ttl=10,
            dest_tier=ValidationTier.T3_PREFRONTAL,
        )
        before_ttl = msg.header.ttl
        out = pipe.receive(msg)
        assert out.verdict == Verdict.ACCEPT
        assert out.message is not None
        assert out.message.header.ttl == before_ttl - 1

    def test_receive_rejects_bad_signature(self) -> None:
        resolver = KeyResolver(keys={"k1": _HMAC_KEY})
        pipe = TransportPipeline(
            node_id="n",
            node_key_id="k_node",
            signing_key=_HMAC_KEY,
            key_resolver=resolver,
            supported_tiers={ValidationTier.T1_CORTICAL},
        )
        msg = build_signed_message(
            signer_id="u",
            key_id="k1",
            signing_key=_HMAC_KEY,
        )
        msg.signature = "AAAA"
        out = pipe.receive(msg)
        assert out.verdict == Verdict.REJECT

    def test_receive_rejects_proto_evidence_mismatch(self) -> None:
        resolver = KeyResolver(keys={"k1": _HMAC_KEY})
        pipe = TransportPipeline(
            node_id="n",
            node_key_id="k_node",
            signing_key=_HMAC_KEY,
            key_resolver=resolver,
            supported_tiers={ValidationTier.T1_CORTICAL},
        )
        msg = build_signed_message(
            signer_id="u",
            key_id="k1",
            signing_key=_HMAC_KEY,
            dest_tier=ValidationTier.T1_CORTICAL,
        )
        attach_proto_envelope_evidence(msg)
        msg.proto_canonical_sha256 = "0" * 64
        out = pipe.receive(msg)
        assert out.verdict == Verdict.REJECT
        assert "envelope signature verification failed" == out.reason

    def test_qos_scheduler_ordering(self) -> None:
        q = QoSScheduler(window_seconds=0.0)
        m_low = Message(
            signer_id="s",
            key_id="k",
            header=NRSIPHeader(qos=QoSPriority.BULK, sequence=1),
        )
        m_high = Message(
            signer_id="s",
            key_id="k",
            header=NRSIPHeader(qos=QoSPriority.CRITICAL, sequence=0),
        )
        q.enqueue(m_low)
        q.enqueue(m_high)
        first = q.dequeue(now=0.0)
        assert first is not None
        assert first.header.qos == QoSPriority.CRITICAL


class TestVersionCompatibility:
    def test_default_matrix_accepts_v1_for_known_roles(self) -> None:
        matrix = CompatibilityMatrix()
        assert matrix.is_supported("mobile_client", "1.0.0")
        assert matrix.is_supported("validator", "1.0.5")
        assert matrix.is_supported("coordinator", "1.0.42")
        assert matrix.is_supported("gateway", "1.0.999")

    def test_default_matrix_rejects_out_of_range_or_unknown_role(self) -> None:
        matrix = CompatibilityMatrix()
        assert not matrix.is_supported("mobile_client", "1.1.0")
        assert not matrix.is_supported("unknown_role", "1.0.0")


class TestHopHashDeterminism:
    def test_compute_hop_hash_stable(self) -> None:
        hop = HopRecord(
            hop_index=0,
            node_id="n",
            key_id="k",
            prev_hop_hash="",
            message_id="m",
        )
        a = compute_hop_hash(hop)
        b = compute_hop_hash(hop)
        assert a == b
        assert len(a) == 64
