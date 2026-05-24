"""NRSIP Behavioral Attestation — Identity Beyond Cryptography.

Cryptographic keys can be stolen. Activation patterns cannot.

Each NRS instance produces a UNIQUE activation fingerprint based on its
binary neuron weights. A challenge-response protocol verifies identity
by sending queries with known correct activation hashes.

Stolen keys are useless: an attacker cannot pass behavioral attestation
without the actual NRS instance and its neuron weights.

Forgery probability scales with neuron count:
  - At production scale (111M neurons): P < 2^(-100M)
  - Default runtime uses scaled-down counts (100K/100) for dev/test
  - Attacker must reproduce exact activation pattern
  - No statistical shortcut: neurons are deterministic, not probabilistic

Protocol:
  1. Challenger selects N queries with pre-computed activation hashes.
  2. Sends challenges to the entity being attested.
  3. Entity processes each query through its neuron bank.
  4. Returns: activation_hash, h_score, processing_mode per challenge.
  5. Challenger compares against known-correct answers.
  6. ALL must match for attestation to pass.

Trust level upgrade:
  ANONYMOUS → AUTHENTICATED: cryptographic verification only
  AUTHENTICATED → ATTESTED: crypto + behavioral verification

Required for: NRS-to-NRS communication, PoVI validation, high-stakes operations.

Patent-covered: Behavioral attestation, activation fingerprint, challenge-response.
"""

from __future__ import annotations

import hashlib
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


class AttestationVerdict(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    PARTIAL = "PARTIAL"    # Some challenges passed, some failed
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"


@dataclass
class AttestationChallenge:
    """A single challenge in the attestation protocol."""
    challenge_id: str
    query: str
    expected_activation_hash: str
    expected_h_score_range: Tuple[float, float]  # (min, max)
    expected_processing_mode: str
    domain: str = "general"
    tier: str = "T2"


@dataclass
class AttestationResponse:
    """Response to a single attestation challenge."""
    challenge_id: str
    activation_hash: str
    h_score: float
    processing_mode: str
    processing_time_ms: float
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))


@dataclass
class AttestationResult:
    """Result of a full attestation round."""
    entity_id: str
    verdict: AttestationVerdict
    challenges_total: int
    challenges_passed: int
    challenges_failed: int
    failed_details: List[Dict[str, Any]]
    round_id: str
    timestamp_ms: int
    processing_time_ms: float

    @property
    def pass_rate(self) -> float:
        if self.challenges_total == 0:
            return 0.0
        return self.challenges_passed / self.challenges_total


# ─── Challenge Bank ──────────────────────────────────────────────────

class AttestationChallengeBank:
    """Maintains a bank of known-good challenge-response pairs.

    Each NRS instance must be characterized first: run a set of
    canonical queries and record the activation hashes. These become
    the challenge bank for future attestation rounds.
    """

    def __init__(self):
        self._challenges: Dict[str, List[AttestationChallenge]] = {}

    def characterize_instance(
        self,
        instance_id: str,
        queries: List[str],
        activation_fn: Callable[[str], Tuple[str, float, str]],
    ) -> int:
        """Run canonical queries against an instance and record responses.

        activation_fn(query) -> (activation_hash, h_score, processing_mode)
        """
        challenges = []
        for query in queries:
            act_hash, h_score, mode = activation_fn(query)
            challenge = AttestationChallenge(
                challenge_id=hashlib.sha256(f"{instance_id}:{query}".encode()).hexdigest()[:16],
                query=query,
                expected_activation_hash=act_hash,
                expected_h_score_range=(h_score - 0.01, h_score + 0.01),
                expected_processing_mode=mode,
            )
            challenges.append(challenge)
        self._challenges[instance_id] = challenges
        return len(challenges)

    def select_challenges(self, instance_id: str, count: int = 5) -> List[AttestationChallenge]:
        """Select random challenges for an attestation round."""
        bank = self._challenges.get(instance_id, [])
        if not bank:
            raise ValueError(f"No challenge bank for instance {instance_id}")
        if len(bank) <= count:
            return list(bank)
        indices = set()
        rng = secrets.SystemRandom()
        while len(indices) < count:
            indices.add(rng.randrange(len(bank)))
        return [bank[i] for i in sorted(indices)]

    def instance_count(self) -> int:
        return len(self._challenges)


# ─── Attestation Verifier ────────────────────────────────────────────

class BehavioralAttestationVerifier:
    """Verifies behavioral attestation responses against known-good challenges.

    All challenges must pass for ATTESTED trust level.
    """

    H_SCORE_TOLERANCE = 0.02

    def verify_response(
        self,
        challenge: AttestationChallenge,
        response: AttestationResponse,
    ) -> Tuple[bool, str]:
        """Verify a single challenge response. Returns (passed, reason)."""
        if response.challenge_id != challenge.challenge_id:
            return False, "challenge_id mismatch"

        if response.activation_hash != challenge.expected_activation_hash:
            return False, (
                f"activation_hash mismatch: got {response.activation_hash[:16]}..., "
                f"expected {challenge.expected_activation_hash[:16]}..."
            )

        low, high = challenge.expected_h_score_range
        low -= self.H_SCORE_TOLERANCE
        high += self.H_SCORE_TOLERANCE
        if not (low <= response.h_score <= high):
            return False, (
                f"h_score out of range: {response.h_score:.4f} not in [{low:.4f}, {high:.4f}]"
            )

        if response.processing_mode != challenge.expected_processing_mode:
            return False, (
                f"processing_mode mismatch: {response.processing_mode} != {challenge.expected_processing_mode}"
            )

        return True, "all checks passed"

    def attest(
        self,
        entity_id: str,
        challenges: List[AttestationChallenge],
        responses: List[AttestationResponse],
    ) -> AttestationResult:
        """Run a full attestation round."""
        start_ms = time.monotonic() * 1000
        round_id = hashlib.sha256(
            f"attest:{entity_id}:{time.time()}".encode()
        ).hexdigest()[:16]

        resp_map = {r.challenge_id: r for r in responses}
        passed = 0
        failed = 0
        failed_details = []

        for challenge in challenges:
            response = resp_map.get(challenge.challenge_id)
            if response is None:
                failed += 1
                failed_details.append({
                    "challenge_id": challenge.challenge_id,
                    "reason": "no response received",
                })
                continue

            ok, reason = self.verify_response(challenge, response)
            if ok:
                passed += 1
            else:
                failed += 1
                failed_details.append({
                    "challenge_id": challenge.challenge_id,
                    "reason": reason,
                })

        if failed == 0 and passed == len(challenges):
            verdict = AttestationVerdict.PASSED
        elif passed > 0 and failed > 0:
            verdict = AttestationVerdict.PARTIAL
        else:
            verdict = AttestationVerdict.FAILED

        elapsed = time.monotonic() * 1000 - start_ms

        return AttestationResult(
            entity_id=entity_id,
            verdict=verdict,
            challenges_total=len(challenges),
            challenges_passed=passed,
            challenges_failed=failed,
            failed_details=failed_details,
            round_id=round_id,
            timestamp_ms=int(time.time() * 1000),
            processing_time_ms=round(elapsed, 2),
        )
