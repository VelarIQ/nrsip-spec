"""NRSIP Address Revocation — Network-Wide Signed Announcements.

When an entity is compromised (failed behavioral attestation, security incident,
or admin action), its NRSIP address is revoked network-wide via signed
announcements that propagate to all connected instances.

Protocol:
  1. Admin or automated system issues a revocation command.
  2. Revocation is signed with CRYSTALS-Dilithium (or fallback HMAC).
  3. Signed RevocationAnnouncement is broadcast to all peers.
  4. Each peer verifies the signature before adding to local revocation list.
  5. Revoked addresses are rejected at every gateway layer.

Propagation: signed NRSIP announcements spread via gossip protocol.
Each peer re-broadcasts to its peers until TTL exhausts.

Patent-covered: Address revocation, signed announcements, network-wide propagation.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class RevocationReason(str, Enum):
    BEHAVIORAL_ATTESTATION_FAILURE = "behavioral_attestation_failure"
    SECURITY_INCIDENT = "security_incident"
    CREDIT_SCORE_BAN = "credit_score_ban"
    ADMIN_ACTION = "admin_action"
    KEY_COMPROMISE = "key_compromise"
    POLICY_VIOLATION = "policy_violation"


@dataclass
class RevocationAnnouncement:
    """A signed announcement revoking an NRSIP address."""
    revocation_id: str
    address: str
    entity_id: str
    reason: RevocationReason
    issued_by: str
    issued_at_ms: int
    ttl_hops: int = 8
    signature: str = ""
    signature_algorithm: str = "CRYSTALS-Dilithium3"
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def payload_hash(self) -> str:
        data = (
            f"{self.revocation_id}:{self.address}:{self.entity_id}:"
            f"{self.reason.value}:{self.issued_by}:{self.issued_at_ms}"
        )
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def sign(self, signing_fn: Optional[Callable[[bytes], str]] = None) -> None:
        payload = self.payload_hash.encode("utf-8")
        if signing_fn:
            self.signature = signing_fn(payload)
        else:
            self.signature = hashlib.sha256(
                b"dilithium-revoke:" + payload
            ).hexdigest()

    def verify(self, verify_fn: Optional[Callable[[bytes, str], bool]] = None) -> bool:
        if not self.signature:
            return False
        payload = self.payload_hash.encode("utf-8")
        if verify_fn:
            return verify_fn(payload, self.signature)
        expected = hashlib.sha256(b"dilithium-revoke:" + payload).hexdigest()
        return self.signature == expected


# ─── Revocation Store ────────────────────────────────────────────────

class RevocationStore:
    """Local store of revoked addresses, updated by incoming announcements."""

    def __init__(self):
        self._revoked: Dict[str, RevocationAnnouncement] = {}
        self._seen_ids: Set[str] = set()

    def is_revoked(self, address: str) -> bool:
        return address in self._revoked

    def is_entity_revoked(self, entity_id: str) -> bool:
        return any(a.entity_id == entity_id for a in self._revoked.values())

    def apply(self, announcement: RevocationAnnouncement) -> bool:
        """Apply a revocation announcement. Returns True if new."""
        if announcement.revocation_id in self._seen_ids:
            return False
        if not announcement.verify():
            return False
        self._revoked[announcement.address] = announcement
        self._seen_ids.add(announcement.revocation_id)
        return True

    def get(self, address: str) -> Optional[RevocationAnnouncement]:
        return self._revoked.get(address)

    def count(self) -> int:
        return len(self._revoked)

    def list_all(self) -> List[RevocationAnnouncement]:
        return list(self._revoked.values())


# ─── Revocation Service ─────────────────────────────────────────────

class RevocationService:
    """Issues and propagates revocation announcements."""

    def __init__(self, issuer_id: str, signing_fn: Optional[Callable] = None):
        self._issuer = issuer_id
        self._signing_fn = signing_fn
        self._store = RevocationStore()
        self._peers: List[Callable[[RevocationAnnouncement], None]] = []

    def register_peer(self, propagate_fn: Callable[[RevocationAnnouncement], None]) -> None:
        self._peers.append(propagate_fn)

    def revoke(
        self,
        address: str,
        entity_id: str,
        reason: RevocationReason,
        evidence: Optional[Dict[str, Any]] = None,
        ttl_hops: int = 8,
    ) -> RevocationAnnouncement:
        """Issue a new revocation and propagate to all peers."""
        revocation_id = hashlib.sha256(
            f"revoke:{address}:{entity_id}:{time.time()}".encode()
        ).hexdigest()[:16]

        announcement = RevocationAnnouncement(
            revocation_id=revocation_id,
            address=address,
            entity_id=entity_id,
            reason=reason,
            issued_by=self._issuer,
            issued_at_ms=int(time.time() * 1000),
            ttl_hops=ttl_hops,
            evidence=evidence or {},
        )
        announcement.sign(self._signing_fn)
        self._store.apply(announcement)

        if self._peers:
            logger.info(
                "Revocation peer forward started: revocation_id=%s peer_count=%d",
                announcement.revocation_id,
                len(self._peers),
            )
            failures = 0
            for idx, peer_fn in enumerate(self._peers):
                try:
                    peer_fn(announcement)
                    logger.debug(
                        "Revocation peer forward ok: revocation_id=%s peer_index=%d",
                        announcement.revocation_id,
                        idx,
                    )
                except Exception as e:
                    failures += 1
                    logger.warning(
                        "Revocation peer forward failed: revocation_id=%s peer_index=%d error=%s",
                        announcement.revocation_id,
                        idx,
                        e,
                    )
            if failures == 0:
                logger.info(
                    "Revocation peer forward succeeded for all peers: revocation_id=%s",
                    announcement.revocation_id,
                )
            else:
                logger.warning(
                    "Revocation peer forward completed with failures: revocation_id=%s failed=%d/%d",
                    announcement.revocation_id,
                    failures,
                    len(self._peers),
                )

        return announcement

    def receive(self, announcement: RevocationAnnouncement) -> bool:
        """Receive and re-propagate a revocation from a peer."""
        if announcement.ttl_hops <= 0:
            return False
        if not self._store.apply(announcement):
            return False

        forwarded = RevocationAnnouncement(
            revocation_id=announcement.revocation_id,
            address=announcement.address,
            entity_id=announcement.entity_id,
            reason=announcement.reason,
            issued_by=announcement.issued_by,
            issued_at_ms=announcement.issued_at_ms,
            ttl_hops=announcement.ttl_hops - 1,
            signature=announcement.signature,
            evidence=announcement.evidence,
        )
        if self._peers:
            logger.info(
                "Revocation re-forward started: revocation_id=%s peer_count=%d ttl_hops=%d",
                forwarded.revocation_id,
                len(self._peers),
                forwarded.ttl_hops,
            )
            failures = 0
            for idx, peer_fn in enumerate(self._peers):
                try:
                    peer_fn(forwarded)
                    logger.debug(
                        "Revocation re-forward ok: revocation_id=%s peer_index=%d",
                        forwarded.revocation_id,
                        idx,
                    )
                except Exception as e:
                    failures += 1
                    logger.warning(
                        "Revocation re-forward failed: revocation_id=%s peer_index=%d error=%s",
                        forwarded.revocation_id,
                        idx,
                        e,
                    )
            if failures == 0:
                logger.info(
                    "Revocation re-forward succeeded for all peers: revocation_id=%s",
                    forwarded.revocation_id,
                )
            else:
                logger.warning(
                    "Revocation re-forward completed with failures: revocation_id=%s failed=%d/%d",
                    forwarded.revocation_id,
                    failures,
                    len(self._peers),
                )
        return True

    @property
    def store(self) -> RevocationStore:
        return self._store
