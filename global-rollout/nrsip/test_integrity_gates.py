"""Tests for NRSIP integrity gate chain: replay, sequence, TTL, hop-chain, tier, freshness, security profile."""

from __future__ import annotations

import hashlib
import time
import unittest

try:
    from nrsip.integrity_gates import (
        ChainResult,
        FreshnessGate,
        GateVerdict,
        HopChainGate,
        IntegrityGateChain,
        PacketContext,
        ReplayGate,
        SecurityProfileGate,
        SequenceGate,
        TierGate,
        TTLGate,
        build_production_gate_chain,
    )
except ImportError:
    from integrity_gates import (
        ChainResult,
        FreshnessGate,
        GateVerdict,
        HopChainGate,
        IntegrityGateChain,
        PacketContext,
        ReplayGate,
        SecurityProfileGate,
        SequenceGate,
        TierGate,
        TTLGate,
        build_production_gate_chain,
    )


def _make_ctx(**overrides) -> PacketContext:
    defaults = dict(
        source="node-a",
        destination="node-b",
        sequence=1,
        nonce="aabbccdd" * 4,
        issued_at_ms=int(time.time() * 1000),
        ttl_hops=6,
        validation_tier="T2",
        packet_type="query",
        session_id="sess-1",
        key_id="key-1",
        hop_chain=[],
        security_profile={
            "algorithm_bundle": "MLKEM768_X25519_DILITHIUM2",
            "kem_provider": "oqs-mlkem-v1",
            "signature_provider": "oqs-dilithium-v1",
            "transcript_hash": "abc123",
        },
    )
    defaults.update(overrides)
    return PacketContext(**defaults)


class TestReplayGate(unittest.TestCase):
    def test_first_nonce_passes(self):
        gate = ReplayGate()
        result = gate.check(_make_ctx(nonce="unique-1"))
        self.assertEqual(result.verdict, GateVerdict.PASS)

    def test_duplicate_nonce_rejected(self):
        gate = ReplayGate()
        gate.check(_make_ctx(nonce="dup-1"))
        result = gate.check(_make_ctx(nonce="dup-1"))
        self.assertEqual(result.verdict, GateVerdict.REJECT)
        self.assertIn("replay", result.reason)

    def test_missing_nonce_rejected(self):
        gate = ReplayGate()
        result = gate.check(_make_ctx(nonce=""))
        self.assertEqual(result.verdict, GateVerdict.REJECT)


class TestSequenceGate(unittest.TestCase):
    def test_ascending_passes(self):
        gate = SequenceGate()
        for seq in range(1, 5):
            result = gate.check(_make_ctx(sequence=seq))
            self.assertEqual(result.verdict, GateVerdict.PASS)

    def test_duplicate_rejected(self):
        gate = SequenceGate()
        gate.check(_make_ctx(sequence=1))
        result = gate.check(_make_ctx(sequence=1))
        self.assertEqual(result.verdict, GateVerdict.REJECT)

    def test_rollback_beyond_window_rejected(self):
        gate = SequenceGate(window=10)
        gate.check(_make_ctx(sequence=100))
        result = gate.check(_make_ctx(sequence=1))
        self.assertEqual(result.verdict, GateVerdict.REJECT)


class TestTTLGate(unittest.TestCase):
    def test_valid_ttl_passes(self):
        gate = TTLGate(min_ttl=1)
        result = gate.check(_make_ctx(ttl_hops=5))
        self.assertEqual(result.verdict, GateVerdict.PASS)

    def test_zero_ttl_rejected(self):
        gate = TTLGate(min_ttl=1)
        result = gate.check(_make_ctx(ttl_hops=0))
        self.assertEqual(result.verdict, GateVerdict.REJECT)


class TestHopChainGate(unittest.TestCase):
    def _build_chain(self, hops, sequence=1, destination="node-b",
                      packet_type="query", validation_tier="T2"):
        chain = []
        prev_hash = "root"
        for hop_addr, ttl in hops:
            payload = (
                f"{prev_hash}:{hop_addr}:{sequence}:{ttl}:"
                f"{destination}:{packet_type}:{validation_tier}"
            )
            hop_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            chain.append({
                "hop": hop_addr,
                "signer": hop_addr,
                "prev_hash": prev_hash,
                "hash": hop_hash,
                "ttl_hops": str(ttl),
            })
            prev_hash = hop_hash
        return chain

    def test_valid_chain_passes(self):
        gate = HopChainGate()
        chain = self._build_chain([("relay-1", 5), ("relay-2", 4)])
        result = gate.check(_make_ctx(hop_chain=chain))
        self.assertEqual(result.verdict, GateVerdict.PASS)

    def test_tampered_hash_rejected(self):
        gate = HopChainGate()
        chain = self._build_chain([("relay-1", 5)])
        chain[0]["hash"] = "tampered"
        result = gate.check(_make_ctx(hop_chain=chain))
        self.assertEqual(result.verdict, GateVerdict.REJECT)

    def test_empty_chain_passes(self):
        gate = HopChainGate()
        result = gate.check(_make_ctx(hop_chain=[]))
        self.assertEqual(result.verdict, GateVerdict.PASS)


class TestTierGate(unittest.TestCase):
    def test_higher_tier_passes(self):
        gate = TierGate(required_tier="T1")
        result = gate.check(_make_ctx(validation_tier="T3"))
        self.assertEqual(result.verdict, GateVerdict.PASS)

    def test_equal_tier_passes(self):
        gate = TierGate(required_tier="T2")
        result = gate.check(_make_ctx(validation_tier="T2"))
        self.assertEqual(result.verdict, GateVerdict.PASS)

    def test_lower_tier_rejected(self):
        gate = TierGate(required_tier="T3")
        result = gate.check(_make_ctx(validation_tier="T1"))
        self.assertEqual(result.verdict, GateVerdict.REJECT)


class TestFreshnessGate(unittest.TestCase):
    def test_fresh_packet_passes(self):
        gate = FreshnessGate(max_age_ms=60_000)
        result = gate.check(_make_ctx())
        self.assertEqual(result.verdict, GateVerdict.PASS)

    def test_stale_packet_rejected(self):
        gate = FreshnessGate(max_age_ms=1000)
        old_ms = int(time.time() * 1000) - 5000
        result = gate.check(_make_ctx(issued_at_ms=old_ms))
        self.assertEqual(result.verdict, GateVerdict.REJECT)


class TestSecurityProfileGate(unittest.TestCase):
    def test_valid_oqs_profile_passes(self):
        gate = SecurityProfileGate(require_oqs=True)
        result = gate.check(_make_ctx())
        self.assertEqual(result.verdict, GateVerdict.PASS)

    def test_missing_field_rejected(self):
        gate = SecurityProfileGate(require_oqs=True)
        profile = {"algorithm_bundle": "MLKEM768_X25519_DILITHIUM2"}
        result = gate.check(_make_ctx(security_profile=profile))
        self.assertEqual(result.verdict, GateVerdict.REJECT)

    def test_non_oqs_bundle_rejected_in_strict(self):
        gate = SecurityProfileGate(require_oqs=True)
        profile = {
            "algorithm_bundle": "X25519_ED25519",
            "kem_provider": "x",
            "signature_provider": "y",
            "transcript_hash": "z",
        }
        result = gate.check(_make_ctx(security_profile=profile))
        self.assertEqual(result.verdict, GateVerdict.REJECT)

    def test_no_session_skips_check(self):
        gate = SecurityProfileGate(require_oqs=True)
        result = gate.check(_make_ctx(session_id="", security_profile={}))
        self.assertEqual(result.verdict, GateVerdict.PASS)


class TestIntegrityGateChain(unittest.TestCase):
    def test_full_chain_passes(self):
        chain = build_production_gate_chain(require_oqs=True)
        result = chain.enforce(_make_ctx(nonce="chain-test-1"))
        self.assertTrue(result.passed)
        self.assertIsNone(result.rejected_by)
        self.assertEqual(len(result.results), 7)

    def test_chain_short_circuits_on_replay(self):
        chain = build_production_gate_chain()
        chain.enforce(_make_ctx(nonce="chain-dup"))
        result = chain.enforce(_make_ctx(nonce="chain-dup"))
        self.assertFalse(result.passed)
        self.assertEqual(result.rejected_by, "replay")

    def test_audit_dict_structure(self):
        chain = build_production_gate_chain()
        result = chain.enforce(_make_ctx(nonce="audit-test"))
        audit = result.to_audit_dict()
        self.assertIn("passed", audit)
        self.assertIn("gates", audit)
        self.assertTrue(all("gate" in g for g in audit["gates"]))


if __name__ == "__main__":
    unittest.main()
