"""Core NRSIP transport pipeline primitives."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from nrsip.nrsip_messages import (
    HopRecord,
    Message,
    NRSIPHeader,
    PaymentHeader,
    QoSPriority,
    ValidationTier as _ValidationTier,
)
from nrsip.nrsip_signing import (
    attach_proto_envelope_evidence,
    KeyResolver,
    sign_envelope,
    sign_hop,
    sign_payment_proof,
    verify_proto_envelope_evidence,
    verify_envelope,
    verify_hop_chain,
    verify_payment_proof,
)

ValidationTier = _ValidationTier
ValidationTier.T0 = ValidationTier.T0_SENSORY
ValidationTier.T1 = ValidationTier.T1_CORTICAL
ValidationTier.T2 = ValidationTier.T2_ASSOCIATION
ValidationTier.T3 = ValidationTier.T3_PREFRONTAL
ValidationTier.T4 = ValidationTier.T4_SYNTHESIS


class Verdict(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"


@dataclass
class TransportResult:
    verdict: Verdict
    reason: str
    message: Optional[Message] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.verdict == Verdict.ACCEPT


@dataclass
class AccessPolicy:
    blocked_signers: set[str] = field(default_factory=set)
    qos_degraded_signers: set[str] = field(default_factory=set)


def default_access_policy() -> AccessPolicy:
    return AccessPolicy()


def access_policy_check(policy: AccessPolicy, signer_id: str, source_ip: str | None = None) -> Tuple[bool, str]:
    if signer_id in policy.blocked_signers:
        return False, f"signer blocked: {signer_id}"
    return True, f"allowed from {source_ip or 'unknown'}"


def access_policy_should_degrade_qos(policy: AccessPolicy, signer_id: str) -> bool:
    return signer_id in policy.qos_degraded_signers


class QoSScheduler:
    """Priority-first scheduler with deterministic sequence ordering."""

    def __init__(self, window_seconds: float = 0.0):
        self.window_seconds = max(0.0, window_seconds)
        self._queue: list[tuple[float, int, int, Message]] = []
        self._counter = 0

    def enqueue(self, message: Message, now: float | None = None) -> None:
        # When the scheduler is configured with no window, messages are
        # immediately ready regardless of wall-clock time. This keeps the
        # API symmetric with `dequeue(now=...)` so callers passing
        # `now=0.0` (e.g. determinism tests) get the expected behavior.
        if self.window_seconds <= 0.0 and now is None:
            ready_at = 0.0
        else:
            now = time.time() if now is None else now
            ready_at = now + self.window_seconds
        priority = -int(message.header.qos)
        sequence = int(message.header.sequence)
        heapq.heappush(self._queue, (ready_at, priority, sequence, message))
        self._counter += 1

    def dequeue(self, now: float | None = None) -> Optional[Message]:
        now = time.time() if now is None else now
        if not self._queue:
            return None
        ready_at, _, _, message = self._queue[0]
        if ready_at > now:
            return None
        heapq.heappop(self._queue)
        return message

    def dequeue_batch(self, now: float | None = None) -> list[Message]:
        out: list[Message] = []
        while True:
            item = self.dequeue(now=now)
            if item is None:
                break
            out.append(item)
        return out


class NonceLedger:
    def __init__(self, ttl_seconds: float = 3600.0):
        self.ttl_seconds = ttl_seconds
        self._seen: dict[str, float] = {}

    def _prune(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        expired = [nonce for nonce, seen_at in self._seen.items() if (now - seen_at) > self.ttl_seconds]
        for nonce in expired:
            self._seen.pop(nonce, None)

    def is_replay(self, nonce: str) -> bool:
        self._prune()
        return nonce in self._seen

    def record(self, nonce: str) -> None:
        self._prune()
        self._seen[nonce] = time.time()

    def clear(self) -> None:
        self._seen.clear()


class TransportPipeline:
    def __init__(
        self,
        node_id: str,
        node_key_id: str,
        signing_key: str,
        key_resolver: KeyResolver,
        supported_tiers: set[ValidationTier],
        access_policy: Optional[AccessPolicy] = None,
        scheduler: Optional[QoSScheduler] = None,
        payment_hook: Optional[Callable[[Message], Tuple[bool, str]]] = None,
    ):
        self.node_id = node_id
        self.node_key_id = node_key_id
        self.signing_key = signing_key
        self.key_resolver = key_resolver
        self.supported_tiers = supported_tiers
        self.access_policy = access_policy or default_access_policy()
        self.scheduler = scheduler or QoSScheduler()
        self.payment_hook = payment_hook
        self.nonce_ledger = NonceLedger()
        self._audit_log: list[dict[str, Any]] = []

    def receive(self, msg: Message, source_ip: str | None = None) -> TransportResult:
        evidence: dict[str, Any] = {"message_id": msg.message_id, "node_id": self.node_id, "stages": []}

        def stage(name: str, ok: bool, detail: str) -> None:
            evidence["stages"].append({"stage": name, "ok": ok, "detail": detail})

        envelope_key = self._resolve_envelope_key(msg)
        envelope_ok = verify_envelope(msg, envelope_key)
        stage("envelope_signature", envelope_ok, "" if envelope_ok else "signature invalid")
        if not envelope_ok:
            return self._reject("envelope signature verification failed", msg, evidence)

        proto_evidence_ok = verify_proto_envelope_evidence(msg)
        stage(
            "envelope_proto_evidence",
            proto_evidence_ok,
            "" if proto_evidence_ok else "proto canonical evidence mismatch",
        )
        if not proto_evidence_ok:
            return self._reject("envelope proto evidence verification failed", msg, evidence)

        if msg.hops:
            chain_ok, chain_reason = verify_hop_chain(msg.hops, self.key_resolver, msg.message_id)
            stage("hop_chain", chain_ok, chain_reason)
            if not chain_ok:
                return self._reject(f"hop-chain: {chain_reason}", msg, evidence)
        else:
            stage("hop_chain", True, "no prior hops")

        policy_ok, policy_reason = access_policy_check(self.access_policy, msg.signer_id, source_ip)
        stage("access_policy", policy_ok, policy_reason)
        if not policy_ok:
            return self._reject(f"access policy: {policy_reason}", msg, evidence)
        if access_policy_should_degrade_qos(self.access_policy, msg.signer_id):
            msg.header.qos = QoSPriority.BULK

        ttl_ok, ttl_reason = self._enforce_ttl(msg)
        stage("ttl", ttl_ok, ttl_reason)
        if not ttl_ok:
            return self._reject(f"ttl: {ttl_reason}", msg, evidence)

        tier_ok, tier_reason = self._enforce_tier_gate(msg)
        stage("tier_gate", tier_ok, tier_reason)
        if not tier_ok:
            return self._reject(f"tier gate: {tier_reason}", msg, evidence)

        payment_ok, payment_reason = self._enforce_payment(msg)
        stage("payment", payment_ok, payment_reason)
        if not payment_ok:
            return self._reject(f"payment: {payment_reason}", msg, evidence)

        self._append_hop(msg)
        stage("hop_append", True, f"hop {len(msg.hops) - 1} appended")

        self.scheduler.enqueue(msg)
        stage("qos_enqueue", True, f"priority={int(msg.header.qos)}")

        result = TransportResult(
            verdict=Verdict.ACCEPT,
            reason="message accepted",
            message=msg,
            evidence=evidence,
        )
        self._record_audit(result)
        return result

    def next_scheduled(self, now: float | None = None) -> Optional[Message]:
        return self.scheduler.dequeue(now=now)

    def drain_scheduled(self, now: float | None = None) -> list[Message]:
        return self.scheduler.dequeue_batch(now=now)

    def audit_log(self) -> list[dict[str, Any]]:
        return list(self._audit_log)

    def _resolve_envelope_key(self, msg: Message) -> str:
        return self.key_resolver.resolve(msg.signer_id, msg.key_id) or self.signing_key

    def _enforce_ttl(self, msg: Message) -> Tuple[bool, str]:
        if msg.header.ttl <= 0:
            return False, "ttl exhausted"
        msg.header.ttl -= 1
        return True, f"ttl decremented to {msg.header.ttl}"

    def _enforce_tier_gate(self, msg: Message) -> Tuple[bool, str]:
        dest = msg.header.destination_validation_tier
        if dest not in self.supported_tiers:
            supported = ", ".join(t.name for t in sorted(self.supported_tiers, key=int))
            return False, f"destination tier {dest.name} unsupported ({supported})"
        return True, f"tier {dest.name} supported"

    def _enforce_payment(self, msg: Message) -> Tuple[bool, str]:
        if msg.payment is None:
            return True, "no payment required"
        payment = msg.payment
        proof_key = self.key_resolver.resolve(msg.signer_id, payment.proof_key_id) or self.signing_key
        if not verify_payment_proof(payment, proof_key):
            return False, "payment proof signature invalid"
        if payment.payer_address and payment.payer_address != msg.signer_id:
            return False, "payer_address does not match signer_id"
        if self.nonce_ledger.is_replay(payment.nonce):
            return False, "payment nonce replay detected"
        self.nonce_ledger.record(payment.nonce)
        if self.payment_hook is not None:
            ok, reason = self.payment_hook(msg)
            if not ok:
                return False, f"payment hook: {reason}"
        return True, "payment verified"

    def _append_hop(self, msg: Message) -> None:
        prev_hop_hash = msg.hops[-1].hop_hash if msg.hops else ""
        hop = HopRecord(
            hop_index=len(msg.hops),
            node_id=self.node_id,
            key_id=self.node_key_id,
            prev_hop_hash=prev_hop_hash,
            message_id=msg.message_id,
            decision="recv",
        )
        sign_hop(hop, self.signing_key)
        msg.hops.append(hop)

    def _reject(self, reason: str, msg: Message, evidence: Dict[str, Any]) -> TransportResult:
        result = TransportResult(verdict=Verdict.REJECT, reason=reason, message=msg, evidence=evidence)
        self._record_audit(result)
        return result

    def _record_audit(self, result: TransportResult) -> None:
        self._audit_log.append(
            {
                "timestamp": time.time(),
                "message_id": result.message.message_id if result.message else None,
                "verdict": result.verdict.value,
                "reason": result.reason,
                "evidence": result.evidence,
            }
        )


def build_signed_message(
    signer_id: str,
    key_id: str,
    signing_key: str,
    message_type: str = "request",
    payload: Optional[Dict[str, Any]] = None,
    qos: QoSPriority = QoSPriority.STANDARD,
    ttl: int = 64,
    sequence: int = 0,
    source_tier: ValidationTier = ValidationTier.T1_CORTICAL,
    dest_tier: ValidationTier = ValidationTier.T1_CORTICAL,
    payment: Optional[PaymentHeader] = None,
) -> Message:
    message = Message(
        message_type=message_type,
        payload=payload or {},
        signer_id=signer_id,
        key_id=key_id,
        header=NRSIPHeader(
            ttl=ttl,
            sequence=sequence,
            qos=qos,
            source_validation_tier=source_tier,
            destination_validation_tier=dest_tier,
        ),
        payment=payment,
    )
    if payment is not None and not payment.proof_signature:
        payment.proof_signature = sign_payment_proof(payment, signing_key)
    message.signature = sign_envelope(message, signing_key)
    attach_proto_envelope_evidence(message)
    return message
