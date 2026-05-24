"""Shared types and the ChainDriver protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol


class ChainError(RuntimeError):
    """Generic chain RPC error (timeouts, 5xx, malformed payload)."""


class TxNotFound(ChainError):
    """The chain has no record of this hash (yet, or ever)."""


class TxFailed(ChainError):
    """The transaction was mined but reverted / errored on-chain."""


@dataclass(frozen=True)
class ChainTx:
    """Raw on-chain transaction snapshot returned by a driver.

    Fields are normalized across networks. ``raw`` keeps the unmodified
    JSON-RPC body for debugging and audit. Amounts and addresses are kept
    in the *chain's* native form (lower-case hex for EVM, base58 for
    Solana, etc.).
    """

    network:        str
    tx_hash:        str
    block_height:   Optional[int]
    block_hash:     Optional[str]
    status:         str          # "pending" | "success" | "failed"
    confirmations:  int          # 0 if pending or not yet finalized
    raw:            dict[str, Any]


@dataclass(frozen=True)
class ParsedTransfer:
    """A *single* token transfer extracted from a tx.

    The transaction may carry multiple transfers (e.g. a swap router); the
    NRSIP transfer layer asks the driver for the one that matches the
    expected ``(token, recipient, amount)``.
    """

    network:    str
    token:      str             # "ETH" | "USDC" | "USDT" | "SOL" | "BTC" ...
    contract:   Optional[str]   # ERC-20 / SPL mint address (None for native)
    from_addr:  str
    to_addr:    str
    amount:     int             # base units (wei / lamports / sat / token-base)
    decimals:   int             # 18 ETH, 6 USDC, 9 SOL, 8 BTC


class ChainDriver(Protocol):
    """Read-only chain client.

    Drivers must be safe to share across threads / coroutines (httpx /
    aiohttp under the hood). They never sign or broadcast.
    """

    network: str
    finality_confirmations: int   # what counts as "settled" on this chain

    async def get_tx(self, tx_hash: str) -> ChainTx | None:
        """Return tx if the chain knows about it; ``None`` if unknown."""
        ...

    async def confirmations(self, tx_hash: str) -> int:
        """Convenience wrapper — 0 if not seen."""
        ...

    async def parse_transfer(
        self,
        tx: ChainTx,
        *,
        token: str,
        expected_to: str,
        expected_amount: int,
    ) -> ParsedTransfer | None:
        """Find the transfer in ``tx`` that moves ``expected_amount`` of
        ``token`` to ``expected_to``. Returns the matched
        :class:`ParsedTransfer` or ``None`` if no match."""
        ...
