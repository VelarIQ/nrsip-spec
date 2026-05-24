"""Supported networks, RPC URLs, contract addresses.

We keep this purely declarative so adding a new chain is a one-row edit.
RPC URLs come from environment variables so each deployment can swap
providers (Alchemy, QuickNode, public RPC) without code changes.

Pattern:  ``CHAIN_RPC_<NETWORK>``  e.g. ``CHAIN_RPC_BASE``
Optional: ``CHAIN_RPC_<NETWORK>_FALLBACK`` for failover

If no env var is set we fall back to the chain's well-known public RPC
(rate-limited; fine for dev / low volume; switch to Alchemy in prod).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Final, Mapping, Optional

# ---------------------------------------------------------------------------
# Chain catalogue
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainSpec:
    network:        str          # canonical key used everywhere
    display_name:   str
    family:         str          # "evm" | "solana" | "bitcoin"
    chain_id:       Optional[int]  # EVM only
    native_symbol:  str
    native_decimals: int
    public_rpc:     str          # default RPC if no env override
    finality_confirmations: int  # what we treat as "settled"
    explorer_tx:    str          # f-string with {tx} placeholder


# Curated EVM set: USDC + USDT issuance is real on all of these.
# Adding a new EVM chain = add one row here + set CHAIN_RPC_<NETWORK>.
EVM_CHAINS: Final[Mapping[str, ChainSpec]] = {
    "ethereum": ChainSpec(
        network="ethereum",
        display_name="Ethereum",
        family="evm",
        chain_id=1,
        native_symbol="ETH",
        native_decimals=18,
        public_rpc="https://eth.llamarpc.com",
        finality_confirmations=12,
        explorer_tx="https://etherscan.io/tx/{tx}",
    ),
    "base": ChainSpec(
        network="base",
        display_name="Base",
        family="evm",
        chain_id=8453,
        native_symbol="ETH",
        native_decimals=18,
        public_rpc="https://mainnet.base.org",
        finality_confirmations=10,
        explorer_tx="https://basescan.org/tx/{tx}",
    ),
    "arbitrum": ChainSpec(
        network="arbitrum",
        display_name="Arbitrum One",
        family="evm",
        chain_id=42161,
        native_symbol="ETH",
        native_decimals=18,
        public_rpc="https://arb1.arbitrum.io/rpc",
        finality_confirmations=20,
        explorer_tx="https://arbiscan.io/tx/{tx}",
    ),
    "optimism": ChainSpec(
        network="optimism",
        display_name="Optimism",
        family="evm",
        chain_id=10,
        native_symbol="ETH",
        native_decimals=18,
        public_rpc="https://mainnet.optimism.io",
        finality_confirmations=20,
        explorer_tx="https://optimistic.etherscan.io/tx/{tx}",
    ),
    "polygon": ChainSpec(
        network="polygon",
        display_name="Polygon PoS",
        family="evm",
        chain_id=137,
        native_symbol="MATIC",
        native_decimals=18,
        public_rpc="https://polygon-rpc.com",
        finality_confirmations=128,
        explorer_tx="https://polygonscan.com/tx/{tx}",
    ),
}

SOLANA_CHAINS: Final[Mapping[str, ChainSpec]] = {
    "solana": ChainSpec(
        network="solana",
        display_name="Solana",
        family="solana",
        chain_id=None,
        native_symbol="SOL",
        native_decimals=9,
        public_rpc="https://api.mainnet-beta.solana.com",
        finality_confirmations=1,   # Solana uses commitment levels, not depth
        explorer_tx="https://solscan.io/tx/{tx}",
    ),
}

ALL_CHAINS: Final[Mapping[str, ChainSpec]] = {**EVM_CHAINS, **SOLANA_CHAINS}


# ---------------------------------------------------------------------------
# Token contract registry
# ---------------------------------------------------------------------------

# Canonical issuer addresses. Source: Circle / Tether docs as of 2025-12.
# All EVM addresses are checksummed-lowercased (we compare lowercase).
USDC_CONTRACTS: Final[Mapping[str, str]] = {
    "ethereum": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
    "base":     "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913",
    "arbitrum": "0xaf88d065e77c8cc2239327c5edb3a432268e5831",
    "optimism": "0x0b2c639c533813f4aa9d7837caf62653d097ff85",
    "polygon":  "0x3c499c542cef5e3811e1192ce70d8cc03d5c3359",
    # Solana SPL: mint address (base58)
    "solana":   "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
}

USDT_CONTRACTS: Final[Mapping[str, str]] = {
    "ethereum": "0xdac17f958d2ee523a2206206994597c13d831ec7",
    "arbitrum": "0xfd086bc7cd5c481dcc9c85ebe478a1c0b69fcbb9",
    "optimism": "0x94b008aa00579c1307b0ef2c499ad98a8ce58e58",
    "polygon":  "0xc2132d05d31c914a87c6611c10748aeb04b58e8f",
    "solana":   "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",
}


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def list_supported_chains() -> list[ChainSpec]:
    return list(ALL_CHAINS.values())


def chain_from_network(network: str) -> ChainSpec | None:
    if not network:
        return None
    return ALL_CHAINS.get(network.lower())


def rpc_url_for(spec: ChainSpec) -> str:
    """Resolve the RPC URL for ``spec``, env > public default."""
    env_key = f"CHAIN_RPC_{spec.network.upper()}"
    return os.environ.get(env_key, "").strip() or spec.public_rpc


def fallback_rpc_url_for(spec: ChainSpec) -> str | None:
    env_key = f"CHAIN_RPC_{spec.network.upper()}_FALLBACK"
    val = os.environ.get(env_key, "").strip()
    return val or None


def token_contract(network: str, token: str) -> Optional[str]:
    """Return the (lower-cased) contract for ``token`` on ``network``."""
    t = token.upper()
    n = network.lower()
    if t == "USDC":
        return USDC_CONTRACTS.get(n)
    if t == "USDT":
        return USDT_CONTRACTS.get(n)
    return None


def get_driver(network: str):
    """Return a ChainDriver instance for ``network``.

    Lazy import to avoid pulling httpx at module-load time for callers
    that only want the catalogue.
    """
    spec = chain_from_network(network)
    if spec is None:
        raise ValueError(f"unsupported network: {network!r}")
    if spec.family == "evm":
        from nrsip.chain.evm import EvmDriver
        return EvmDriver(spec=spec, rpc_url=rpc_url_for(spec),
                         fallback_rpc_url=fallback_rpc_url_for(spec))
    if spec.family == "solana":
        from nrsip.chain.solana import SolanaDriver
        return SolanaDriver(spec=spec, rpc_url=rpc_url_for(spec),
                            fallback_rpc_url=fallback_rpc_url_for(spec))
    raise ValueError(f"no driver for chain family {spec.family!r}")
