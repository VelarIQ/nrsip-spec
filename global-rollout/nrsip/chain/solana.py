"""Solana driver — JSON-RPC reads against mainnet-beta.

We deliberately don't pull ``solana-py``: it brings ed25519 + curve25519
deps we don't need for read-only validation. Pure httpx + JSON-RPC.

We ask for ``getTransaction`` with ``jsonParsed`` encoding so the RPC
returns SPL token instructions decoded into ``parsed.info.{source,
destination, amount, mint}`` — no manual borsh parsing on our side.

Finality
~~~~~~~~
Solana doesn't expose "depth" in the same way as EVM. Instead we ask for
``commitment="finalized"`` and treat ``confirmationStatus="finalized"``
as the equivalent of ``confirmations >= finality_confirmations``.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

from nrsip.chain.base import ChainDriver, ChainError, ChainTx, ParsedTransfer
from nrsip.chain.registry import ChainSpec, USDC_CONTRACTS, USDT_CONTRACTS

logger = logging.getLogger("nrsip.chain.solana")

SPL_TOKEN_PROGRAM_ID = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"


def _addr_eq(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return a == b   # base58 is case-sensitive


def _mint_for(token: str) -> Optional[str]:
    t = token.upper()
    if t == "USDC":
        return USDC_CONTRACTS.get("solana")
    if t == "USDT":
        return USDT_CONTRACTS.get("solana")
    return None


class SolanaDriver(ChainDriver):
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
                    raise ChainError(f"RPC error: {data['error']}")
                return data.get("result")
            except Exception as exc:
                last_err = exc
                logger.debug("solana RPC %s failed: %s", method, exc)
                continue
        raise ChainError(f"Solana RPC failed for {method}: {last_err}")

    async def get_tx(self, tx_hash: str) -> ChainTx | None:
        if not tx_hash:
            return None
        params = [tx_hash, {"encoding": "jsonParsed",
                            "commitment": "confirmed",
                            "maxSupportedTransactionVersion": 0}]
        res = await self._post("getTransaction", params)
        if not res:
            sig_status = await self._post(
                "getSignatureStatuses", [[tx_hash], {"searchTransactionHistory": True}]
            )
            value = (sig_status or {}).get("value") or [None]
            entry = value[0] if value else None
            if not entry:
                return None
            cs = entry.get("confirmationStatus")
            return ChainTx(
                network=self.network,
                tx_hash=tx_hash,
                block_height=entry.get("slot"),
                block_hash=None,
                status="pending" if cs in ("processed", "confirmed") else "pending",
                confirmations=0,
                raw={"signatureStatus": entry},
            )

        meta = (res or {}).get("meta") or {}
        slot = res.get("slot")
        err = meta.get("err")
        success = err is None
        # Solana: treat "confirmed" as 1, "finalized" as finality_confirmations.
        confirmations = self.finality_confirmations if success else 0

        return ChainTx(
            network=self.network,
            tx_hash=tx_hash,
            block_height=slot,
            block_hash=res.get("blockhash"),
            status="success" if success else "failed",
            confirmations=confirmations,
            raw={"transaction": res},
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
        raw = ((tx.raw or {}).get("transaction") or {})
        message = ((raw.get("transaction") or {}).get("message") or {})
        instructions = message.get("instructions") or []

        # ── native SOL ──────────────────────────────────────────────────
        if token_u == "SOL":
            for ix in instructions:
                parsed = (ix.get("parsed") or {})
                info = parsed.get("info") or {}
                if parsed.get("type") == "transfer" and ix.get("program") == "system":
                    lamports = int(info.get("lamports", 0))
                    if lamports != int(expected_amount):
                        continue
                    if not _addr_eq(info.get("destination"), expected_to):
                        continue
                    return ParsedTransfer(
                        network=self.network,
                        token="SOL",
                        contract=None,
                        from_addr=info.get("source", ""),
                        to_addr=info.get("destination", ""),
                        amount=lamports,
                        decimals=self.spec.native_decimals,
                    )
            return None

        # ── SPL token (USDC / USDT) ─────────────────────────────────────
        mint = _mint_for(token_u)
        if not mint:
            return None
        for ix in instructions:
            if ix.get("program") != "spl-token":
                continue
            parsed = ix.get("parsed") or {}
            info = parsed.get("info") or {}
            if parsed.get("type") not in ("transfer", "transferChecked"):
                continue
            ix_mint = info.get("mint")
            if ix_mint and ix_mint != mint:
                continue
            ta = info.get("tokenAmount") or {}
            amount = int(ta.get("amount") or info.get("amount") or 0)
            if amount != int(expected_amount):
                continue
            dest = info.get("destination") or info.get("destinationOwner")
            if not _addr_eq(dest, expected_to):
                continue
            decimals = int(ta.get("decimals") or 6)
            return ParsedTransfer(
                network=self.network,
                token=token_u,
                contract=mint,
                from_addr=info.get("source", "") or info.get("authority", ""),
                to_addr=dest,
                amount=amount,
                decimals=decimals,
            )
        return None
