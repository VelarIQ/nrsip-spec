"""EVM driver — Ethereum L1 + L2s (Base, Arbitrum, Optimism, Polygon).

Pure JSON-RPC over httpx. We deliberately avoid web3.py to keep the
container lean and skip the keccak / abi-coder dependencies — we only
need to *read* and decode one event signature (``Transfer``).

For native ETH transfers we read ``tx.value`` directly.
For ERC-20 transfers we walk receipt logs and look for the canonical
``Transfer(address indexed from, address indexed to, uint256 value)``
event signature ``0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef``.

Public-RPC behaviour
~~~~~~~~~~~~~~~~~~~~
We honour the configured RPC; if it 5xx's or rate-limits we fall back to
the optional ``CHAIN_RPC_<NETWORK>_FALLBACK`` URL (single retry).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

from nrsip.chain.base import ChainDriver, ChainError, ChainTx, ParsedTransfer, TxNotFound
from nrsip.chain.registry import ChainSpec, token_contract

logger = logging.getLogger("nrsip.chain.evm")

ERC20_TRANSFER_TOPIC = (
    "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
)


def _hex_to_int(h: str | int | None) -> int:
    if h is None:
        return 0
    if isinstance(h, int):
        return h
    s = h.strip()
    if not s:
        return 0
    return int(s, 16) if s.startswith("0x") else int(s)


def _topic_to_addr(topic: str) -> str:
    """Topics are 32 bytes; addresses live in the last 20 bytes."""
    s = topic.lower().removeprefix("0x")
    return "0x" + s[-40:]


def _addr_eq(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return a.lower() == b.lower()


class EvmDriver(ChainDriver):
    """Read-only EVM JSON-RPC driver."""

    def __init__(
        self,
        *,
        spec: ChainSpec,
        rpc_url: str,
        fallback_rpc_url: Optional[str] = None,
        timeout_s: float = 6.0,
    ) -> None:
        self.spec = spec
        self.network = spec.network
        self.finality_confirmations = spec.finality_confirmations
        self._rpc = rpc_url
        self._fallback = fallback_rpc_url
        self._timeout = httpx.Timeout(timeout_s, connect=2.0)

    # --- internals ------------------------------------------------------

    async def _post(self, method: str, params: list[Any]) -> Any:
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        last_err: Exception | None = None
        for url in (self._rpc, self._fallback):
            if not url:
                continue
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as cli:
                    r = await cli.post(url, json=body)
                if r.status_code >= 500 or r.status_code == 429:
                    raise ChainError(f"RPC {url} status={r.status_code}")
                data = r.json()
                if "error" in data and data["error"]:
                    err = data["error"]
                    raise ChainError(f"RPC error: {err.get('message') or err}")
                return data.get("result")
            except Exception as exc:
                last_err = exc
                logger.debug("evm RPC %s %s failed: %s", url, method, exc)
                continue
        raise ChainError(f"EVM RPC failed for {method}: {last_err}")

    async def _block_number(self) -> int:
        res = await self._post("eth_blockNumber", [])
        return _hex_to_int(res)

    # --- ChainDriver impl ----------------------------------------------

    async def get_tx(self, tx_hash: str) -> ChainTx | None:
        if not tx_hash or not tx_hash.startswith("0x") or len(tx_hash) != 66:
            return None

        tx = await self._post("eth_getTransactionByHash", [tx_hash])
        if not tx:
            return None

        receipt = await self._post("eth_getTransactionReceipt", [tx_hash])

        block_height = _hex_to_int(tx.get("blockNumber")) if tx.get("blockNumber") else None
        block_hash = tx.get("blockHash")

        if receipt is None:
            return ChainTx(
                network=self.network,
                tx_hash=tx_hash,
                block_height=block_height,
                block_hash=block_hash,
                status="pending",
                confirmations=0,
                raw={"tx": tx, "receipt": None},
            )

        success = _hex_to_int(receipt.get("status")) == 1
        confirmations = 0
        if block_height is not None:
            head = await self._block_number()
            confirmations = max(0, head - block_height + 1)

        return ChainTx(
            network=self.network,
            tx_hash=tx_hash,
            block_height=block_height,
            block_hash=block_hash,
            status="success" if success else "failed",
            confirmations=confirmations,
            raw={"tx": tx, "receipt": receipt},
        )

    async def confirmations(self, tx_hash: str) -> int:
        ct = await self.get_tx(tx_hash)
        return ct.confirmations if ct else 0

    async def parse_transfer(
        self,
        tx: ChainTx,
        *,
        token: str,
        expected_to: str,
        expected_amount: int,
    ) -> ParsedTransfer | None:
        token_u = token.upper()

        # ── native ETH (or chain native) ────────────────────────────────
        if token_u in {"ETH", "MATIC", self.spec.native_symbol.upper()}:
            raw_tx = (tx.raw or {}).get("tx") or {}
            value = _hex_to_int(raw_tx.get("value"))
            to_addr = (raw_tx.get("to") or "").lower()
            from_addr = (raw_tx.get("from") or "").lower()
            if value != int(expected_amount):
                return None
            if not _addr_eq(to_addr, expected_to):
                return None
            return ParsedTransfer(
                network=self.network,
                token=self.spec.native_symbol,
                contract=None,
                from_addr=from_addr,
                to_addr=to_addr,
                amount=value,
                decimals=self.spec.native_decimals,
            )

        # ── ERC-20 ──────────────────────────────────────────────────────
        contract = token_contract(self.network, token_u)
        if not contract:
            return None  # token not configured on this chain
        receipt = (tx.raw or {}).get("receipt") or {}
        for log in receipt.get("logs", []) or []:
            if (log.get("address") or "").lower() != contract.lower():
                continue
            topics = log.get("topics") or []
            if not topics or topics[0].lower() != ERC20_TRANSFER_TOPIC:
                continue
            if len(topics) < 3:
                continue
            from_addr = _topic_to_addr(topics[1])
            to_addr = _topic_to_addr(topics[2])
            value = _hex_to_int(log.get("data"))
            if value != int(expected_amount):
                continue
            if not _addr_eq(to_addr, expected_to):
                continue
            decimals = 6 if token_u in ("USDC", "USDT") else 18
            return ParsedTransfer(
                network=self.network,
                token=token_u,
                contract=contract.lower(),
                from_addr=from_addr,
                to_addr=to_addr,
                amount=value,
                decimals=decimals,
            )
        return None
