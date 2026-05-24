"""NRSIP Payment Channels & AI Service Marketplace.

Per-query micropayment channels with instant PoVI settlement.

Payment Channels:
  - Pre-funded channels between payer and payee
  - Per-query deduction with PoVI proof of service
  - Instant settlement (no blockchain confirmation wait)
  - Hybrid fiat/crypto support

AI Service Marketplace:
  - Providers register services with capabilities and per-query pricing
  - Consumers discover services via registry
  - PoVI-validated compensation: providers paid per validated query
  - Trust score integration for quality assurance

Patent-covered: Payment channels, micropayments, PoVI settlement, marketplace.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ChannelState(str, Enum):
    OPEN = "OPEN"
    ACTIVE = "ACTIVE"
    SETTLING = "SETTLING"
    CLOSED = "CLOSED"
    DISPUTED = "DISPUTED"


class PaymentCurrency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    AED = "AED"
    CRYPTO = "CRYPTO"


@dataclass
class PaymentRecord:
    """Record of a single per-query payment."""
    payment_id: str
    amount: float
    currency: PaymentCurrency
    query_hash: str
    povi_proof_hash: str
    timestamp_ms: int
    validated: bool


@dataclass
class PaymentChannel:
    """Pre-funded payment channel for per-query micropayments."""
    channel_id: str
    payer: str
    payee: str
    prefunded_amount: float
    currency: PaymentCurrency = PaymentCurrency.USD
    state: ChannelState = ChannelState.OPEN
    balance: float = 0.0
    total_paid: float = 0.0
    total_queries: int = 0
    payments: List[PaymentRecord] = field(default_factory=list)
    opened_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    closed_at_ms: Optional[int] = None

    def __post_init__(self):
        if self.balance == 0.0:
            self.balance = self.prefunded_amount
        if self.state == ChannelState.OPEN:
            self.state = ChannelState.ACTIVE

    def pay_per_query(self, amount: float, query_hash: str,
                      povi_proof_hash: str = "") -> PaymentRecord:
        """Deduct per-query payment. Requires PoVI proof for validation."""
        if self.state != ChannelState.ACTIVE:
            raise ValueError(f"Channel {self.channel_id} not active (state={self.state})")
        if self.balance < amount:
            raise ValueError(f"Insufficient balance: {self.balance} < {amount}")

        payment_id = hashlib.sha256(
            f"{self.channel_id}:{query_hash}:{self.total_queries}".encode()
        ).hexdigest()[:16]

        validated = bool(povi_proof_hash)

        record = PaymentRecord(
            payment_id=payment_id,
            amount=amount,
            currency=self.currency,
            query_hash=query_hash,
            povi_proof_hash=povi_proof_hash,
            timestamp_ms=int(time.time() * 1000),
            validated=validated,
        )

        self.balance -= amount
        self.total_paid += amount
        self.total_queries += 1
        self.payments.append(record)

        if self.balance <= 0:
            self.state = ChannelState.SETTLING

        return record

    def top_up(self, amount: float) -> None:
        """Add funds to the channel."""
        self.prefunded_amount += amount
        self.balance += amount
        if self.state == ChannelState.SETTLING:
            self.state = ChannelState.ACTIVE

    def close(self) -> Dict[str, Any]:
        """Settle and close the channel."""
        self.state = ChannelState.CLOSED
        self.closed_at_ms = int(time.time() * 1000)
        return {
            "channel_id": self.channel_id,
            "total_paid": self.total_paid,
            "total_queries": self.total_queries,
            "remaining_balance": self.balance,
            "refund_to_payer": self.balance,
        }


# ─── Service Listing ─────────────────────────────────────────────────

@dataclass
class ServiceListing:
    """A registered service in the AI marketplace."""
    listing_id: str
    provider: str
    provider_nrsip_address: str
    capability: str
    description: str
    price_per_query: float
    currency: PaymentCurrency = PaymentCurrency.USD
    trust_score: float = 0.0
    domains: List[str] = field(default_factory=list)
    min_tier: str = "T1"
    processing_modes: List[str] = field(default_factory=lambda: ["DETERMINISTIC", "PROBABILISTIC", "HYBRID"])
    active: bool = True
    queries_served: int = 0
    avg_h_score: float = 0.0
    registered_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))


# ─── AI Service Marketplace ──────────────────────────────────────────

class ServiceMarketplace:
    """AI service marketplace — discover, price, and pay for NRS services.

    Providers register services with capabilities and pricing.
    Consumers discover via capabilities, domain, and trust score.
    Payment via PoVI-settled channels.
    """

    def __init__(self):
        self._listings: Dict[str, ServiceListing] = {}

    def register_service(
        self,
        provider: str,
        capability: str,
        price_per_query: float,
        trust_score: float = 0.0,
        nrsip_address: str = "",
        description: str = "",
        domains: Optional[List[str]] = None,
    ) -> ServiceListing:
        listing_id = hashlib.sha256(
            f"{provider}:{capability}:{time.time()}".encode()
        ).hexdigest()[:12]

        listing = ServiceListing(
            listing_id=listing_id,
            provider=provider,
            provider_nrsip_address=nrsip_address,
            capability=capability,
            description=description or f"{capability} by {provider}",
            price_per_query=price_per_query,
            trust_score=trust_score,
            domains=domains or [],
        )
        self._listings[listing_id] = listing
        return listing

    def discover(
        self,
        capability: Optional[str] = None,
        domain: Optional[str] = None,
        min_trust_score: float = 0.0,
        max_price: float = float("inf"),
        active_only: bool = True,
    ) -> List[ServiceListing]:
        results = []
        for listing in self._listings.values():
            if active_only and not listing.active:
                continue
            if capability and listing.capability != capability:
                continue
            if domain and domain not in listing.domains:
                continue
            if listing.trust_score < min_trust_score:
                continue
            if listing.price_per_query > max_price:
                continue
            results.append(listing)
        return sorted(results, key=lambda l: (-l.trust_score, l.price_per_query))

    def record_query(self, listing_id: str, h_score: float) -> None:
        listing = self._listings.get(listing_id)
        if listing:
            total = listing.avg_h_score * listing.queries_served + h_score
            listing.queries_served += 1
            listing.avg_h_score = total / listing.queries_served

    def deactivate(self, listing_id: str) -> None:
        listing = self._listings.get(listing_id)
        if listing:
            listing.active = False

    def count(self, active_only: bool = True) -> int:
        if active_only:
            return sum(1 for l in self._listings.values() if l.active)
        return len(self._listings)
