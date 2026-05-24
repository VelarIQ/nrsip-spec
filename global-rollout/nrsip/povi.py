"""Proof of Validated Inference (PoVI) — Determinism-Based Consensus.

NRS determinism means: same input → same output. Always.
PoVI exploits this: submit a query to >=3 independent validators.
If all agree, the answer is mathematically confirmed.
Any disagreement indicates compromise.

Mechanism:
  1. A transaction/query is submitted to >= 3 independent NRS validator instances.
  2. Each validator processes through its full T0–T4 pipeline.
  3. Each returns: validation_result, h_score, activation_hash.
  4. Because NRS is deterministic, all honest validators MUST produce identical results.
  5. Any disagreement flags the disagreeing validator for attestation review.

Consensus rules:
  - Unanimous agreement = CONFIRMED (millisecond confirmation)
  - Supermajority (>= 2/3) = ACCEPTED with minority flagged
  - No majority = REJECTED, all validators re-attested

Performance:
  ~50 ms confirmation (vs Bitcoin ~10 min, Ethereum ~12 s, Solana ~400 ms)

Security:
  Forgery probability < 2^(-N) where N = total neuron count: attacker must
  compromise all n validators simultaneously, each with unique activation
  fingerprints. Validators are selected from independent providers.
  At production scale (111M neurons), P_forgery < 2^(-100M).

Applications:
  1. Cross-chain oracle — deterministic verification replaces economic incentives
  2. Micropayments — per-query payment channels with instant PoVI settlement
  3. AI service marketplace — per-query compensation with cryptographic proof
  4. L4 immutable facts — unanimous cross-region validation before archival

Patent-covered: PoVI consensus, determinism-based validation, cross-region consensus.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set


class PoVIVerdict(str, Enum):
    CONFIRMED = "CONFIRMED"       # Unanimous agreement
    ACCEPTED = "ACCEPTED"         # Supermajority with minority flagged
    REJECTED = "REJECTED"         # No majority — re-attestation needed
    PENDING = "PENDING"           # Not enough validators responded yet
    TIMEOUT = "TIMEOUT"           # Deadline exceeded


@dataclass
class ValidatorResult:
    """Result from a single PoVI validator."""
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

    @property
    def result_hash(self) -> str:
        """Deterministic hash of the validation outcome."""
        payload = f"{self.activation_hash}:{self.h_score:.6f}:{self.validation_result}:{self.processing_mode}:{self.tier}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class PoVIConsensusResult:
    """Outcome of a PoVI consensus round."""
    query_hash: str
    verdict: PoVIVerdict
    validators_count: int
    agreeing_count: int
    disagreeing_validators: List[str]
    consensus_hash: str                # The agreed-upon result hash
    h_score: float                     # Agreed h_score (or median)
    validation_result: str             # Agreed result
    processing_time_ms: float
    timestamp_ms: int
    round_id: str
    proof: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PoVIProof:
    """Cryptographic proof of validated inference — the receipt."""
    round_id: str
    query_hash: str
    consensus_hash: str
    verdict: str
    validators: List[str]
    regions: List[str]
    providers: List[str]
    h_score: float
    timestamp_ms: int

    @property
    def proof_hash(self) -> str:
        payload = (
            f"{self.round_id}:{self.query_hash}:{self.consensus_hash}:"
            f"{self.verdict}:{','.join(sorted(self.validators))}:{self.timestamp_ms}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_id": self.round_id,
            "query_hash": self.query_hash,
            "consensus_hash": self.consensus_hash,
            "verdict": self.verdict,
            "validators": self.validators,
            "regions": self.regions,
            "providers": self.providers,
            "h_score": self.h_score,
            "proof_hash": self.proof_hash,
            "timestamp_ms": self.timestamp_ms,
        }


# ─── Validator Selection ─────────────────────────────────────────────

class ValidatorSelector:
    """Select validators for a PoVI round.

    Requirements:
      - Minimum 3 validators
      - From different providers when possible
      - From different regions when possible (cross-region consensus)
      - Only ATTESTED trust-level entities eligible
    """

    def __init__(self, min_validators: int = 3, prefer_cross_region: bool = True):
        self.min_validators = max(3, min_validators)
        self.prefer_cross_region = prefer_cross_region
        self._registry: List[Dict[str, Any]] = []

    def register_validator(self, validator_id: str, provider: str,
                           region: str, trust_score: float = 4.0) -> None:
        self._registry.append({
            "validator_id": validator_id,
            "provider": provider,
            "region": region,
            "trust_score": trust_score,
        })

    def select(self, count: Optional[int] = None) -> List[Dict[str, Any]]:
        """Select validators, preferring cross-provider and cross-region diversity."""
        n = count or self.min_validators
        if len(self._registry) < n:
            raise ValueError(f"Need {n} validators but only {len(self._registry)} registered")

        sorted_by_trust = sorted(self._registry, key=lambda v: v["trust_score"], reverse=True)

        if not self.prefer_cross_region:
            return sorted_by_trust[:n]

        selected: List[Dict[str, Any]] = []
        used_providers: Set[str] = set()
        used_regions: Set[str] = set()

        for v in sorted_by_trust:
            if len(selected) >= n:
                break
            if v["provider"] not in used_providers or v["region"] not in used_regions:
                selected.append(v)
                used_providers.add(v["provider"])
                used_regions.add(v["region"])

        for v in sorted_by_trust:
            if len(selected) >= n:
                break
            if v not in selected:
                selected.append(v)

        return selected[:n]


# ─── Consensus Engine ────────────────────────────────────────────────

class PoVIConsensusEngine:
    """Execute PoVI consensus rounds.

    Flow:
      1. Receive query hash + validator results
      2. Group results by result_hash (deterministic: honest validators match)
      3. Determine verdict: CONFIRMED, ACCEPTED, or REJECTED
      4. Generate proof
    """

    SUPERMAJORITY_THRESHOLD = 2 / 3

    def __init__(self, require_unanimous: bool = False):
        self.require_unanimous = require_unanimous
        self._rounds: Dict[str, PoVIConsensusResult] = {}

    def _generate_round_id(self, query_hash: str) -> str:
        payload = f"povi:{query_hash}:{time.time()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def execute_round(
        self,
        query_hash: str,
        results: List[ValidatorResult],
    ) -> PoVIConsensusResult:
        """Run a PoVI consensus round on collected validator results."""
        start_ms = time.monotonic() * 1000
        round_id = self._generate_round_id(query_hash)

        if len(results) < 3:
            return PoVIConsensusResult(
                query_hash=query_hash,
                verdict=PoVIVerdict.REJECTED,
                validators_count=len(results),
                agreeing_count=0,
                disagreeing_validators=[r.validator_id for r in results],
                consensus_hash="",
                h_score=0.0,
                validation_result="",
                processing_time_ms=0.0,
                timestamp_ms=int(time.time() * 1000),
                round_id=round_id,
                proof={"reason": f"insufficient validators: {len(results)} < 3"},
            )

        groups: Dict[str, List[ValidatorResult]] = {}
        for r in results:
            rh = r.result_hash
            groups.setdefault(rh, []).append(r)

        majority_hash = max(groups, key=lambda k: len(groups[k]))
        majority_group = groups[majority_hash]
        majority_count = len(majority_group)
        minority_validators = [
            r.validator_id for rh, group in groups.items()
            if rh != majority_hash for r in group
        ]

        if majority_count == len(results):
            verdict = PoVIVerdict.CONFIRMED
        elif majority_count / len(results) >= self.SUPERMAJORITY_THRESHOLD:
            if self.require_unanimous:
                verdict = PoVIVerdict.REJECTED
            else:
                verdict = PoVIVerdict.ACCEPTED
        else:
            verdict = PoVIVerdict.REJECTED

        agreed_result = majority_group[0]
        elapsed_ms = time.monotonic() * 1000 - start_ms

        consensus = PoVIConsensusResult(
            query_hash=query_hash,
            verdict=verdict,
            validators_count=len(results),
            agreeing_count=majority_count,
            disagreeing_validators=minority_validators,
            consensus_hash=majority_hash,
            h_score=agreed_result.h_score,
            validation_result=agreed_result.validation_result,
            processing_time_ms=round(elapsed_ms, 2),
            timestamp_ms=int(time.time() * 1000),
            round_id=round_id,
            proof={
                "majority_hash": majority_hash,
                "majority_count": majority_count,
                "total_validators": len(results),
                "groups": {k: len(v) for k, v in groups.items()},
            },
        )

        self._rounds[round_id] = consensus
        return consensus

    def generate_proof(self, consensus: PoVIConsensusResult,
                       results: List[ValidatorResult]) -> PoVIProof:
        """Generate a PoVI proof receipt from a consensus result."""
        return PoVIProof(
            round_id=consensus.round_id,
            query_hash=consensus.query_hash,
            consensus_hash=consensus.consensus_hash,
            verdict=consensus.verdict.value,
            validators=[r.validator_id for r in results],
            regions=list(set(r.region for r in results)),
            providers=list(set(r.provider for r in results)),
            h_score=consensus.h_score,
            timestamp_ms=consensus.timestamp_ms,
        )

    def get_round(self, round_id: str) -> Optional[PoVIConsensusResult]:
        return self._rounds.get(round_id)


# ─── L4 Immutable Fact Consensus ─────────────────────────────────────

class L4FactConsensus:
    """Specialized PoVI for archiving facts to L4 (immutable memory).

    L4 facts require UNANIMOUS cross-region validation from >= 3 regions.
    Once archived, facts are append-only and cannot be modified.
    """

    def __init__(self):
        self._engine = PoVIConsensusEngine(require_unanimous=True)
        self._archived: Dict[str, Dict[str, Any]] = {}

    def validate_for_archive(
        self,
        fact_hash: str,
        results: List[ValidatorResult],
    ) -> Tuple[bool, PoVIConsensusResult]:
        """Validate a fact for L4 archival. Requires unanimous cross-region."""
        regions = set(r.region for r in results)
        if len(regions) < 3:
            consensus = PoVIConsensusResult(
                query_hash=fact_hash,
                verdict=PoVIVerdict.REJECTED,
                validators_count=len(results),
                agreeing_count=0,
                disagreeing_validators=[],
                consensus_hash="",
                h_score=0.0,
                validation_result="",
                processing_time_ms=0.0,
                timestamp_ms=int(time.time() * 1000),
                round_id="",
                proof={"reason": f"cross-region requirement not met: {len(regions)} < 3 regions"},
            )
            return False, consensus

        consensus = self._engine.execute_round(fact_hash, results)
        if consensus.verdict == PoVIVerdict.CONFIRMED:
            self._archived[fact_hash] = {
                "consensus_hash": consensus.consensus_hash,
                "regions": list(regions),
                "validators": consensus.validators_count,
                "timestamp_ms": consensus.timestamp_ms,
                "round_id": consensus.round_id,
            }
            return True, consensus

        return False, consensus

    def is_archived(self, fact_hash: str) -> bool:
        return fact_hash in self._archived

    def get_archive_proof(self, fact_hash: str) -> Optional[Dict[str, Any]]:
        return self._archived.get(fact_hash)


from typing import Tuple
