"""On-chain transaction validation drivers for NRSIP crypto rails.

The platform never holds crypto private keys. Users sign and broadcast from
their own wallets (MetaMask, Rainbow, Phantom, Coinbase Wallet, Apple Wallet,
hardware wallets, etc.). This package is the *read* side: given a transfer
that should have moved (token, amount, from, to) on a particular chain, we
ask a public RPC provider whether the transaction actually exists, what it
moved, and how many confirmations it has reached.

That is the "offload to the network" piece — we trust the chain's
cryptographic finality instead of trusting the client's tx_hash string.

Drivers
-------
- ``EvmDriver`` — Ethereum L1 + EVM L2s (Base, Arbitrum, Optimism, Polygon).
  Decodes ERC-20 ``Transfer(address,address,uint256)`` events from the
  receipt's logs to confirm USDC / USDT / any ERC-20 movement.
- ``SolanaDriver`` — Solana mainnet-beta. Parses SPL Token program
  instructions to confirm USDC (or any SPL token) movement.

Both share the :class:`ChainDriver` protocol so the watcher and the
NRSIP transfer layer remain network-agnostic.
"""

from nrsip.chain.base import (
    ChainDriver,
    ChainTx,
    ParsedTransfer,
    ChainError,
    TxNotFound,
    TxFailed,
)
from nrsip.chain.registry import (
    ChainSpec,
    list_supported_chains,
    get_driver,
    chain_from_network,
    EVM_CHAINS,
    USDC_CONTRACTS,
    USDT_CONTRACTS,
)

__all__ = [
    "ChainDriver",
    "ChainTx",
    "ParsedTransfer",
    "ChainError",
    "TxNotFound",
    "TxFailed",
    "ChainSpec",
    "list_supported_chains",
    "get_driver",
    "chain_from_network",
    "EVM_CHAINS",
    "USDC_CONTRACTS",
    "USDT_CONTRACTS",
]
