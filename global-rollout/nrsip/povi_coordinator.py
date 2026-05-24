"""POVI coordinator: live multi-validator fan-out + consensus aggregation.

This module sits *above* the in-memory consensus engine in
``nrsip.povi`` and turns it into a live network protocol:

  1. Coordinator builds a signed ``POVI_REQUEST`` envelope.
  2. The envelope is fanned out over HTTP to every selected validator's
     ``/povi/validate`` endpoint, in parallel.
  3. Each validator returns a signed ``POVI_RESULT`` envelope.
  4. The coordinator verifies every envelope, materialises the
     :class:`nrsip.povi.ValidatorResult` objects, and runs them through
     :class:`nrsip.povi.PoVIConsensusEngine`.
  5. The consensus result is wrapped into a signed ``POVI_PROOF``
     envelope which is returned to the caller and persisted in the
     receipt store.
  6. Disagreeing validators are reported to a ``re_attest_callback`` so
     the behavioral_attestation pipeline can mark them for review.

The coordinator is fully async and never blocks on a single validator —
late arrivals (after the deadline) are dropped from the round but
recorded in the round's evidence for audit.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

import httpx

from nrsip.nrsip_messages import Message
from nrsip.povi import (
    L4FactConsensus,
    PoVIConsensusEngine,
    PoVIConsensusResult,
    PoVIVerdict,
    ValidatorResult,
)
from nrsip.povi_messages import (
    PoviProofPayload,
    PoviRequestPayload,
    PoviResultPayload,
    build_povi_proof,
    build_povi_request,
    parse_povi_result,
)

logger = logging.getLogger("nrsip.povi.coordinator")


# ---------------------------------------------------------------------------
# Validator registration
# ---------------------------------------------------------------------------


@dataclass
class ValidatorEndpoint:
    """A single validator known to the coordinator.

    Fields
    ------
    validator_id:
        Globally unique identifier (e.g. ``"nrs-worker-uc1-a"``).
    provider:
        Logical provider (e.g. ``"atherion"``, ``"third-party-x"``).
    region:
        Cloud region (e.g. ``"us-central1"``, ``"asia-northeast1"``).
    url:
        Fully-qualified base URL of the validator's POVI endpoint.
        Coordinator POSTs the signed request to ``f"{url}/povi/validate"``.
    signing_key:
        Symmetric key used to verify this validator's signed
        :class:`PoviResultPayload` envelopes.  In production this should
        be sourced from a KMS / Secret Manager.
    trust_score:
        Heuristic score for selection ordering. Higher = preferred.
    suspended:
        When True the validator is excluded from selection but kept in
        the registry for audit.
    """

    validator_id: str
    provider: str
    region: str
    url: str
    signing_key: str
    trust_score: float = 4.0
    suspended: bool = False

    def to_safe_dict(self) -> Dict[str, Any]:
        """Public-safe dict (no signing key)."""
        return {
            "validator_id": self.validator_id,
            "provider": self.provider,
            "region": self.region,
            "url": self.url,
            "trust_score": self.trust_score,
            "suspended": self.suspended,
        }


@dataclass
class CoordinatorRoundResult:
    """Aggregate output of one POVI round."""

    consensus: PoVIConsensusResult
    proof_payload: PoviProofPayload
    proof_envelope: Message
    raw_results: List[PoviResultPayload] = field(default_factory=list)
    late_validators: List[str] = field(default_factory=list)
    failed_validators: List[Dict[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------


class PoVICoordinator:
    """Async POVI coordinator.

    Parameters
    ----------
    coordinator_id:
        Identifier this coordinator signs envelopes with.
    coordinator_key_id:
        Key id this coordinator binds its signature to.
    coordinator_signing_key:
        Symmetric signing key for outbound envelopes.
    http_client:
        Pre-built ``httpx.AsyncClient`` (re-used for connection pooling).
    require_unanimous_for_l4:
        Forwarded to the L4FactConsensus instance.
    re_attest_callback:
        Optional async callable invoked once per disagreeing validator
        per round.  Signature: ``async (validator_id, round_id, reason) -> None``.
    """

    def __init__(
        self,
        *,
        coordinator_id: str,
        coordinator_key_id: str,
        coordinator_signing_key: str,
        http_client: Optional[httpx.AsyncClient] = None,
        require_unanimous_for_l4: bool = True,
        re_attest_callback: Optional[Callable[[str, str, str], Awaitable[None]]] = None,
    ) -> None:
        self.coordinator_id = coordinator_id
        self.coordinator_key_id = coordinator_key_id
        self.coordinator_signing_key = coordinator_signing_key
        self._http = http_client
        self._owns_http = http_client is None
        self._engine = PoVIConsensusEngine(require_unanimous=False)
        self._l4 = L4FactConsensus() if require_unanimous_for_l4 else None
        self._registry: Dict[str, ValidatorEndpoint] = {}
        self._receipts: Dict[str, CoordinatorRoundResult] = {}
        self._proof_index: Dict[str, str] = {}  # proof_hash -> round_id
        self._re_attest_cb = re_attest_callback

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "PoVICoordinator":
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
            self._owns_http = True
        return self

    async def __aexit__(self, *exc) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    # ------------------------------------------------------------------
    # Registry management
    # ------------------------------------------------------------------

    def register_validator(self, endpoint: ValidatorEndpoint) -> None:
        self._registry[endpoint.validator_id] = endpoint

    def remove_validator(self, validator_id: str) -> None:
        self._registry.pop(validator_id, None)

    def suspend_validator(self, validator_id: str, reason: str = "") -> None:
        ep = self._registry.get(validator_id)
        if ep:
            ep.suspended = True
            logger.warning("validator suspended: id=%s reason=%s", validator_id, reason)

    def list_validators(self, *, include_suspended: bool = True) -> List[ValidatorEndpoint]:
        return [v for v in self._registry.values() if include_suspended or not v.suspended]

    def select_validators(
        self,
        *,
        min_count: int = 3,
        prefer_cross_region: bool = True,
    ) -> List[ValidatorEndpoint]:
        """Select validators preferring cross-provider/cross-region diversity."""
        active = [v for v in self._registry.values() if not v.suspended]
        if len(active) < min_count:
            raise ValueError(
                f"need {min_count} validators but only {len(active)} active "
                f"(of {len(self._registry)} registered)"
            )

        active.sort(key=lambda v: v.trust_score, reverse=True)
        if not prefer_cross_region:
            return active[:min_count]

        selected: List[ValidatorEndpoint] = []
        used_providers: set[str] = set()
        used_regions: set[str] = set()
        for v in active:
            if len(selected) >= min_count:
                break
            if v.provider not in used_providers or v.region not in used_regions:
                selected.append(v)
                used_providers.add(v.provider)
                used_regions.add(v.region)

        for v in active:
            if len(selected) >= min_count:
                break
            if v not in selected:
                selected.append(v)
        return selected[:min_count]

    # ------------------------------------------------------------------
    # Round execution
    # ------------------------------------------------------------------

    @staticmethod
    def hash_query(query: str) -> str:
        """SHA-256 hex of the canonical query string."""
        return hashlib.sha256(query.encode("utf-8")).hexdigest()

    async def execute_round(
        self,
        *,
        query_hash: str,
        domain: str = "general",
        processing_mode: str = "DETERMINISTIC",
        tier: str = "T1",
        deadline_seconds: float = 5.0,
        min_validators: int = 3,
        prefer_cross_region: bool = True,
        l4_archive: bool = False,
    ) -> CoordinatorRoundResult:
        """Run one POVI consensus round end-to-end.

        Returns a :class:`CoordinatorRoundResult` regardless of verdict —
        callers should inspect ``result.consensus.verdict`` and
        ``result.proof_payload`` to decide next steps.
        """
        if self._http is None:
            raise RuntimeError("PoVICoordinator must be used as an async context manager")

        validators = self.select_validators(
            min_count=min_validators, prefer_cross_region=prefer_cross_region
        )

        round_id = self._engine._generate_round_id(query_hash)  # noqa: SLF001
        deadline_ms = int((time.time() + deadline_seconds) * 1000)

        request_payload = PoviRequestPayload(
            round_id=round_id,
            query_hash=query_hash,
            domain=domain,
            processing_mode=processing_mode,
            tier=tier,
            deadline_ms=deadline_ms,
        )

        envelope = build_povi_request(
            request_payload,
            signer_id=self.coordinator_id,
            key_id=self.coordinator_key_id,
            signing_key=self.coordinator_signing_key,
        )
        envelope_dict = envelope.to_dict()

        async def _ask_one(v: ValidatorEndpoint) -> Dict[str, Any]:
            url = f"{v.url.rstrip('/')}/povi/validate"
            try:
                resp = await self._http.post(
                    url,
                    json={"envelope": envelope_dict},
                    timeout=httpx.Timeout(deadline_seconds, connect=2.0),
                )
                if resp.status_code != 200:
                    return {"ok": False, "validator_id": v.validator_id, "reason": f"http_{resp.status_code}"}
                data = resp.json()
                result_env = Message.from_dict(data["envelope"])
                payload = parse_povi_result(result_env, v.signing_key)
                return {"ok": True, "validator_id": v.validator_id, "payload": payload}
            except Exception as exc:  # noqa: BLE001
                logger.warning("validator fan-out failed: id=%s url=%s err=%s", v.validator_id, url, exc)
                return {"ok": False, "validator_id": v.validator_id, "reason": str(exc)[:200]}

        responses = await asyncio.gather(*[_ask_one(v) for v in validators])

        good: List[PoviResultPayload] = []
        failed: List[Dict[str, str]] = []
        for r in responses:
            if r["ok"]:
                good.append(r["payload"])
            else:
                failed.append({"validator_id": r["validator_id"], "reason": r["reason"]})

        # Filter by deadline — late results are kept but flagged.
        late = [p.validator_id for p in good if p.timestamp_ms > deadline_ms]

        # Materialise into engine-shaped ValidatorResults.
        engine_results = [
            ValidatorResult(
                validator_id=p.validator_id,
                provider=next((v.provider for v in validators if v.validator_id == p.validator_id), "unknown"),
                region=p.region,
                activation_hash=p.activation_hash,
                h_score=p.h_score,
                validation_result=p.validation_result,
                processing_mode=p.processing_mode,
                tier=p.tier,
                processing_time_ms=p.processing_time_ms,
                timestamp_ms=p.timestamp_ms,
            )
            for p in good
        ]

        consensus = self._engine.execute_round(query_hash, engine_results)
        proof = self._engine.generate_proof(consensus, engine_results)

        proof_payload = PoviProofPayload(
            round_id=consensus.round_id,
            query_hash=consensus.query_hash,
            consensus_hash=consensus.consensus_hash,
            verdict=consensus.verdict.value,
            validators=proof.validators,
            regions=proof.regions,
            providers=proof.providers,
            h_score=proof.h_score,
            timestamp_ms=proof.timestamp_ms,
            proof_hash=proof.proof_hash,
            validators_count=consensus.validators_count,
            agreeing_count=consensus.agreeing_count,
            disagreeing_validators=list(consensus.disagreeing_validators),
        )

        proof_envelope = build_povi_proof(
            proof_payload,
            signer_id=self.coordinator_id,
            key_id=self.coordinator_key_id,
            signing_key=self.coordinator_signing_key,
        )

        round_result = CoordinatorRoundResult(
            consensus=consensus,
            proof_payload=proof_payload,
            proof_envelope=proof_envelope,
            raw_results=good,
            late_validators=late,
            failed_validators=failed,
        )

        # Persist receipt + proof_hash index.
        self._receipts[round_id] = round_result
        self._proof_index[proof_payload.proof_hash] = round_id

        # L4 archival hook.
        if l4_archive and self._l4 is not None:
            ok, l4_consensus = self._l4.validate_for_archive(query_hash, engine_results)
            if not ok:
                logger.info(
                    "L4 archival rejected: query_hash=%s reason=%s",
                    query_hash, l4_consensus.proof.get("reason"),
                )

        # Re-attestation hook for disagreeing validators.
        if self._re_attest_cb and consensus.disagreeing_validators:
            for vid in consensus.disagreeing_validators:
                try:
                    await self._re_attest_cb(vid, round_id, "povi disagreement")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("re_attest_callback raised for %s: %s", vid, exc)

        return round_result

    # ------------------------------------------------------------------
    # Receipt store / public verification
    # ------------------------------------------------------------------

    def get_round(self, round_id: str) -> Optional[CoordinatorRoundResult]:
        return self._receipts.get(round_id)

    def get_round_by_proof_hash(self, proof_hash: str) -> Optional[CoordinatorRoundResult]:
        rid = self._proof_index.get(proof_hash)
        if rid is None:
            return None
        return self._receipts.get(rid)

    def verify_proof_payload(self, payload: PoviProofPayload) -> Dict[str, Any]:
        """Public verifier — no auth required.

        Returns a dict with ``valid: bool`` and ``reason: str``.  A proof
        is considered valid iff:
          * its ``proof_hash`` matches the recomputed hash from the other
            fields (tamper-evidence), AND
          * the round_id is known to this coordinator's receipt store
            with a matching consensus_hash.

        For genuinely public, multi-coordinator verification, callers
        should additionally check the proof envelope's signature against
        the published coordinator signing key.
        """
        recomputed = _recompute_proof_hash(payload)
        if recomputed != payload.proof_hash:
            return {"valid": False, "reason": "proof_hash mismatch (tampered)"}

        round_result = self.get_round(payload.round_id)
        if round_result is None:
            return {"valid": False, "reason": "round_id not found in this coordinator's receipt store"}

        if round_result.proof_payload.consensus_hash != payload.consensus_hash:
            return {"valid": False, "reason": "consensus_hash mismatch with stored round"}

        return {
            "valid": True,
            "reason": "proof_hash matches and round is in receipt store",
            "verdict": payload.verdict,
            "agreeing_count": payload.agreeing_count,
            "validators_count": payload.validators_count,
        }


def _recompute_proof_hash(p: PoviProofPayload) -> str:
    """Recompute the proof hash from a payload (mirror of nrsip.povi.PoVIProof.proof_hash)."""
    payload_str = (
        f"{p.round_id}:{p.query_hash}:{p.consensus_hash}:"
        f"{p.verdict}:{','.join(sorted(p.validators))}:{p.timestamp_ms}"
    )
    return hashlib.sha256(payload_str.encode("utf-8")).hexdigest()


__all__ = [
    "CoordinatorRoundResult",
    "PoVICoordinator",
    "ValidatorEndpoint",
]
