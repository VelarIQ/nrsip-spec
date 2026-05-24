"""Tiered platform-fee schedule keyed to the IP Credit Score.

The better the AI believes a user behaves, the cheaper their transactions.
This is the loyalty flywheel baked straight into NRSIP:

    tier        score      rate (bps)   min fee   vs Stripe (2.9% + 30¢)
    ─────────────────────────────────────────────────────────────────────
    UNTRUSTED   0.0–1.0     200 (2.00%)   $0.50    ~30% cheaper
    LOW         1.0–2.0     150 (1.50%)   $0.30    ~½ price
    DEVELOPING  2.0–3.0     125 (1.25%)   $0.25    ~½ price
    ESTABLISHED 3.0–4.0     100 (1.00%)   $0.15    ~3× cheaper
    TRUSTED     4.0–4.5      50 (0.50%)   $0.10    ~6× cheaper
    EXEMPLARY   4.5–5.0      25 (0.25%)   $0.00    ~12× cheaper / free floor

A single source of truth that both the fee-quote API and the transfer
completion hook consume. All integer math in minor units (cents, USDC
base, gwei·scale) — we *never* round on percentages in the hot path.

The baseline comparison (``BASELINE_RATE_BPS`` / ``BASELINE_MIN_MINOR``)
mirrors a typical card-processor fee so the UI can display honest
"you saved $X vs a typical processor" copy.

Nothing here persists state. Persistence belongs to
``nrsip.transaction_ledger`` (every fee is a sealed ledger entry on the
payer and treasury chains).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Mapping

# ---------------------------------------------------------------------------
# Canonical fee table
# ---------------------------------------------------------------------------

# bps = "basis points". 100 bps = 1.00 %. All integer-safe: fee_minor is
# computed as ``amount_minor * rate_bps // 10_000``.
FEE_TABLE: Final[Mapping[str, Mapping[str, int]]] = {
    "UNTRUSTED":   {"rate_bps": 200, "min_minor": 50},
    "LOW":         {"rate_bps": 150, "min_minor": 30},
    "DEVELOPING":  {"rate_bps": 125, "min_minor": 25},
    "ESTABLISHED": {"rate_bps": 100, "min_minor": 15},
    "TRUSTED":     {"rate_bps":  50, "min_minor": 10},
    "EXEMPLARY":   {"rate_bps":  25, "min_minor":  0},
}

# What we compare against for "you saved" copy. 290 bps + $0.30 is the
# headline Stripe online-card rate. If you change this, update the
# marketing copy in Wallet / TransferDrawer too.
BASELINE_RATE_BPS: Final[int]  = 290
BASELINE_MIN_MINOR: Final[int] = 30

# Currencies where we do NOT charge a fee today (e.g. test rails).
# Crypto rails still charge — the fee is booked in the crypto currency
# itself (e.g. 0.1 % USDC on a 50 USDC send).
FEE_EXEMPT_CURRENCIES: Final[frozenset[str]] = frozenset()

# Ledger kind string — keep in lockstep with LEDGER_KIND_FEE in
# ``nrsip.transaction_ledger``.
FEE_LEDGER_KIND: Final[str] = "fee"

# Default treasury account id when ``FEE_TREASURY_ACCOUNT`` is unset.
# It is *not* a user row — the ledger table's ``account_id`` is TEXT with
# no FK on users, so platform-owned accounts live here by convention.
DEFAULT_TREASURY_ACCOUNT: Final[str] = "acct:treasury:nrs-platform"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeeQuote:
    """Deterministic, pure-function fee quote for a single transaction.

    All fields are integer minor units. ``tier`` / ``rate_bps`` /
    ``min_minor`` / ``score`` are purely informational metadata that UI
    and audit logs want to show alongside the charge.
    """

    amount_minor:   int
    currency:       str
    tier:           str
    score:          float
    rate_bps:       int
    min_minor:      int
    fee_minor:      int            # what the payer is actually charged
    total_minor:    int            # amount + fee (what leaves payer wallet)
    baseline_minor: int            # what a typical processor would charge
    savings_minor:  int            # max(0, baseline - fee)
    exempt:         bool           # True → no fee is charged (currency carve-out)

    @property
    def rate_display(self) -> str:
        return f"{self.rate_bps / 100:.2f}%"

    @property
    def baseline_rate_display(self) -> str:
        return f"{BASELINE_RATE_BPS / 100:.2f}% + ${BASELINE_MIN_MINOR / 100:.2f}"

    def to_dict(self) -> dict[str, object]:
        return {
            "amount_minor":   self.amount_minor,
            "currency":       self.currency,
            "tier":           self.tier,
            "score":          round(self.score, 4),
            "rate_bps":       self.rate_bps,
            "rate_display":   self.rate_display,
            "min_minor":      self.min_minor,
            "fee_minor":      self.fee_minor,
            "total_minor":    self.total_minor,
            "baseline_minor": self.baseline_minor,
            "baseline_rate_display": self.baseline_rate_display,
            "savings_minor":  self.savings_minor,
            "exempt":         self.exempt,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "FeeQuote":
        """Round-trip from :meth:`to_dict` (e.g. Stripe PaymentIntent metadata)."""
        return cls(
            amount_minor=int(d["amount_minor"]),
            currency=str(d["currency"]),
            tier=str(d["tier"]),
            score=float(d["score"]),
            rate_bps=int(d["rate_bps"]),
            min_minor=int(d["min_minor"]),
            fee_minor=int(d["fee_minor"]),
            total_minor=int(d["total_minor"]),
            baseline_minor=int(d["baseline_minor"]),
            savings_minor=int(d["savings_minor"]),
            exempt=bool(d.get("exempt", False)),
        )


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------


def terms_for_tier(tier: str) -> tuple[int, int]:
    """Return ``(rate_bps, min_minor)`` for a tier. Unknown → UNTRUSTED."""
    row = FEE_TABLE.get(tier.upper(), FEE_TABLE["UNTRUSTED"])
    return int(row["rate_bps"]), int(row["min_minor"])


def quote_fee(
    *,
    amount_minor: int,
    tier: str,
    score: float = 0.0,
    currency: str = "USD",
) -> FeeQuote:
    """Compute the fee for a single transfer. Pure function, no side effects.

    Rules
    -----
    * ``fee_minor = max(min_minor, amount_minor * rate_bps // 10_000)``
      — always clamped at ``amount_minor`` so we never over-charge a tiny
      transfer.
    * When ``amount_minor <= 0`` or the currency is on the exemption
      list, ``fee_minor == 0`` and ``exempt == True``.
    * ``savings_minor`` is a non-negative comparison against the
      ``BASELINE_*`` card-processor benchmark.
    """
    if amount_minor <= 0 or currency.upper() in FEE_EXEMPT_CURRENCIES:
        return FeeQuote(
            amount_minor=max(0, amount_minor),
            currency=currency.upper(),
            tier=tier.upper(),
            score=float(score),
            rate_bps=0, min_minor=0,
            fee_minor=0, total_minor=max(0, amount_minor),
            baseline_minor=0, savings_minor=0,
            exempt=True,
        )

    rate_bps, min_minor = terms_for_tier(tier)

    pct_fee = (amount_minor * rate_bps) // 10_000
    fee_minor = max(pct_fee, min_minor)
    # Don't collect more in fees than the principal — rare, only on
    # micro-dust transfers against UNTRUSTED users.
    fee_minor = min(fee_minor, amount_minor)

    baseline = max((amount_minor * BASELINE_RATE_BPS) // 10_000, BASELINE_MIN_MINOR)
    baseline = min(baseline, amount_minor)
    savings = max(0, baseline - fee_minor)

    return FeeQuote(
        amount_minor=amount_minor,
        currency=currency.upper(),
        tier=tier.upper(),
        score=float(score),
        rate_bps=rate_bps,
        min_minor=min_minor,
        fee_minor=fee_minor,
        total_minor=amount_minor + fee_minor,
        baseline_minor=baseline,
        savings_minor=savings,
        exempt=False,
    )


def fee_quote_with_application_amount(
    *,
    principal_minor: int,
    currency: str,
    tier: str,
    score: float,
    application_fee_minor: int,
) -> FeeQuote:
    """Rebuild a quote when Stripe's ``application_fee_amount`` is authoritative.

    Used by webhooks so the Ironclad ledger matches what Stripe actually
    collected (tiers can drift between PI creation and capture).
    """
    base = quote_fee(
        amount_minor=principal_minor,
        tier=tier,
        score=score,
        currency=currency,
    )
    app = max(0, min(int(application_fee_minor), max(0, principal_minor)))
    if app == base.fee_minor:
        return base
    savings = max(0, base.baseline_minor - app)
    return FeeQuote(
        amount_minor=principal_minor,
        currency=base.currency,
        tier=base.tier,
        score=base.score,
        rate_bps=base.rate_bps,
        min_minor=base.min_minor,
        fee_minor=app,
        total_minor=principal_minor + app,
        baseline_minor=base.baseline_minor,
        savings_minor=savings,
        exempt=app <= 0,
    )


def format_minor(minor: int, currency: str) -> str:
    """Cheap human format — UI also has a richer version."""
    cur = currency.upper()
    if cur in {"USD", "EUR", "GBP", "USDC"}:
        return f"{cur} {minor / 100:.2f}"
    return f"{cur} {minor}"
