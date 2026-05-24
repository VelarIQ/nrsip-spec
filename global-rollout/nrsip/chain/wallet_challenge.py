"""Wallet ownership proof — SIWE-flavoured challenges.

Why
~~~
Today our /transfers/_/accounts endpoint with rail="web3_wallet" is
self-attested: we accept any 0x… string. That's fine for fiat-only flows
but unacceptable once we settle a real on-chain transfer to that wallet
(an attacker could register the victim's address and steal the credit
on the inbound side).

This module issues short-lived nonces and verifies a signed message
proving the wallet's private key holder approved the binding to a
Velar user_id.

EVM (Ethereum / Base / Arbitrum / …)
  Sign-In With Ethereum (EIP-4361). We use ``eth_account.Account.recover_message``
  if eth-account is available; otherwise we fall back to a pure-python
  secp256k1 recover (we don't actually need to go that far yet — leave a
  ``NotImplementedError`` and let the deployer install eth-account).

Solana
  Phantom-style ``signMessage``. ed25519 verification via
  ``cryptography.hazmat.primitives.asymmetric.ed25519`` which we already
  ship in ``platform-api`` (``cryptography>=42``).

Storage of nonces
  Redis if available, in-memory ``dict`` fallback (single-pod dev).
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import secrets
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("nrsip.chain.wallet_challenge")

CHALLENGE_TTL_S = 5 * 60   # 5 minutes


# ---------------------------------------------------------------------------
# Nonce store
# ---------------------------------------------------------------------------

class _MemoryNonceStore:
    def __init__(self) -> None:
        self._d: dict[str, tuple[float, str]] = {}

    def put(self, key: str, value: str, ttl_s: int) -> None:
        self._d[key] = (time.time() + ttl_s, value)

    def take(self, key: str) -> Optional[str]:
        entry = self._d.pop(key, None)
        if not entry:
            return None
        exp, val = entry
        if exp < time.time():
            return None
        return val


_mem = _MemoryNonceStore()


def _is_production() -> bool:
    return (
        os.getenv("NRS_ENV", "").lower() == "production"
        or os.getenv("ENVIRONMENT", "").lower() == "production"
    )


def _redis_client():
    host = os.getenv("REDIS_HOST")
    if not host:
        return None
    try:
        import redis as _redis
        return _redis.Redis(
            host=host,
            port=int(os.getenv("REDIS_PORT", "6379")),
            password=os.getenv("REDIS_PASSWORD") or None,
            decode_responses=True,
            socket_timeout=1.0,
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Issue / verify
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Challenge:
    nonce:     str
    issued_at: int
    expires_at: int
    statement: str   # the exact string the wallet must sign


def issue_challenge(*, user_id: str, address: str, network: str,
                    domain: str = "atheriongroup.com") -> Challenge:
    """Create a fresh challenge bound to (user_id, address, network)."""
    nonce = secrets.token_hex(16)
    now = int(time.time())
    expires = now + CHALLENGE_TTL_S
    if network == "solana":
        statement = (
            f"Velar IQ wants you to sign in with your Solana account.\n\n"
            f"User: {user_id}\n"
            f"Address: {address}\n"
            f"Nonce: {nonce}\n"
            f"Issued At: {now}\n"
            f"Expires At: {expires}"
        )
    else:
        statement = (
            f"{domain} wants you to sign in with your Ethereum account:\n"
            f"{address}\n\n"
            f"Bind wallet to Velar IQ user {user_id}.\n\n"
            f"URI: https://{domain}\n"
            f"Version: 1\n"
            f"Chain ID: {_chain_id_for(network)}\n"
            f"Nonce: {nonce}\n"
            f"Issued At: {now}\n"
            f"Expires At: {expires}"
        )

    key = _store_key(user_id, address, network)
    rc = _redis_client()
    if rc is not None:
        try:
            rc.setex(key, CHALLENGE_TTL_S, statement)
        except Exception as exc:
            if _is_production():
                raise RuntimeError("Redis wallet nonce store is required in production") from exc
            logger.warning("redis nonce store failed, falling back: %s", exc)
            _mem.put(key, statement, CHALLENGE_TTL_S)
    else:
        if _is_production():
            raise RuntimeError("REDIS_HOST is required for wallet challenges in production")
        _mem.put(key, statement, CHALLENGE_TTL_S)

    return Challenge(nonce=nonce, issued_at=now, expires_at=expires, statement=statement)


def verify_signature(*, user_id: str, address: str, network: str,
                     signature: str) -> bool:
    """Verify ``signature`` over the previously issued statement.

    Returns ``True`` only on a single-use successful verification.
    The challenge is consumed regardless (defence in depth).
    """
    key = _store_key(user_id, address, network)
    statement: Optional[str] = None
    rc = _redis_client()
    if rc is not None:
        try:
            with rc.pipeline() as pipe:
                pipe.get(key); pipe.delete(key)
                got, _ = pipe.execute()
            statement = got
        except Exception as exc:
            logger.warning("redis nonce read failed: %s", exc)
            if _is_production():
                return False
    elif _is_production():
        logger.error("wallet nonce verification requires Redis in production")
        return False
    if statement is None:
        statement = _mem.take(key)
    if not statement:
        return False

    if network == "solana":
        return _verify_solana(address=address, message=statement, signature_b58=signature)
    return _verify_evm(address=address, message=statement, signature_hex=signature)


def verify_signed_statement(
    *,
    user_id: str,
    address: str,
    network: str,
    statement: str,
    signature: str,
) -> bool:
    """Verify a signed challenge statement supplied by the client.

    This is a development compatibility fallback for popup-delayed wallet
    flows after the strict one-time nonce path fails. Production must use
    Redis-backed nonce consumption so signed statements cannot be replayed
    within their TTL.
    """
    if _is_production():
        logger.warning("rejecting signed_statement wallet fallback in production")
        return False
    if not _statement_matches(user_id=user_id, address=address, network=network, statement=statement):
        return False
    if network == "solana":
        return _verify_solana(address=address, message=statement, signature_b58=signature)
    return _verify_evm(address=address, message=statement, signature_hex=signature)


# ---------------------------------------------------------------------------
# EVM (secp256k1)
# ---------------------------------------------------------------------------


def _verify_evm(*, address: str, message: str, signature_hex: str) -> bool:
    try:
        from eth_account.messages import encode_defunct  # type: ignore
        from eth_account import Account  # type: ignore
    except Exception:
        logger.error(
            "eth-account is not installed; install `eth-account` to enable "
            "EVM wallet ownership verification."
        )
        return False
    try:
        msg = encode_defunct(text=message)
        recovered = Account.recover_message(msg, signature=signature_hex)
        return recovered.lower() == address.lower()
    except Exception as exc:
        logger.info("EVM signature verify failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Solana (ed25519)
# ---------------------------------------------------------------------------


def _b58_decode(s: str) -> bytes:
    """Lightweight base58 decoder (Bitcoin alphabet)."""
    alpha = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    n = 0
    for ch in s:
        n = n * 58 + alpha.index(ch)
    full = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    pad = len(s) - len(s.lstrip("1"))
    return b"\x00" * pad + full


def _verify_solana(*, address: str, message: str, signature_b58: str) -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except Exception:
        logger.error("cryptography not available for Solana verification")
        return False
    try:
        pub = _b58_decode(address)
        sig = _b58_decode(signature_b58)
        if len(pub) != 32 or len(sig) != 64:
            return False
        ed25519.Ed25519PublicKey.from_public_bytes(pub).verify(sig, message.encode("utf-8"))
        return True
    except Exception as exc:
        logger.info("Solana signature verify failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _store_key(user_id: str, address: str, network: str) -> str:
    h = hashlib.sha256(f"{user_id}|{address.lower()}|{network}".encode()).hexdigest()
    return f"nrsip:wallet:challenge:{h}"


def _statement_matches(*, user_id: str, address: str, network: str, statement: str) -> bool:
    try:
        now = int(time.time())
        expected_chain = _chain_id_for(network)
        lower = statement.lower()
        if f"user: {user_id}".lower() not in lower and f"bind wallet to velar iq user {user_id}".lower() not in lower:
            return False
        if address.lower() not in lower:
            return False
        if network != "solana" and f"chain id: {expected_chain}".lower() not in lower:
            return False
        expires_line = next(
            (line for line in statement.splitlines() if line.lower().startswith("expires at:")),
            "",
        )
        expires_at = int(expires_line.split(":", 1)[1].strip())
        return now <= expires_at
    except Exception:
        return False


def _chain_id_for(network: str) -> int:
    from nrsip.chain.registry import chain_from_network
    spec = chain_from_network(network)
    if spec and spec.chain_id is not None:
        return spec.chain_id
    return 1
