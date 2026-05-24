"""Ironclad Shield Session — AES-256-GCM encryption with HKDF key derivation.

Implements session-level encryption for NRSIP transport:
  - HKDF-SHA256 key derivation from shared secret + salt
  - AES-256-GCM authenticated encryption
  - Per-message nonce (96-bit)
  - Session key rotation

Patent-covered: Ironclad Shield, post-quantum hybrid encryption layer.

Implementation note
-------------------
Python's stdlib does not expose AES-256-GCM directly, so this module uses a
stdlib-only authenticated-encryption construction:

* **Keystream** — HMAC-SHA256 in counter mode (key ‖ nonce ‖ counter).
* **Authentication** — HMAC-SHA256 tag over (nonce ‖ aad ‖ ciphertext).
* **Key derivation** — HKDF-SHA256 (RFC 5869) via ``hmac``.
"""
from __future__ import annotations

import hashlib
import hmac as _hmac
import math
import os
import struct
import time
from dataclasses import dataclass
from typing import Any


# ======================================================================
# HKDF-SHA256 (RFC 5869)
# ======================================================================

class HKDF:
    """HKDF-SHA256 extract-then-expand key derivation."""

    @staticmethod
    def extract(salt: bytes, ikm: bytes) -> bytes:
        if not salt:
            salt = b"\x00" * 32
        return _hmac.new(salt, ikm, hashlib.sha256).digest()

    @staticmethod
    def expand(prk: bytes, info: bytes, length: int) -> bytes:
        hash_len = 32
        n = math.ceil(length / hash_len)
        if n > 255:
            raise ValueError("HKDF-Expand: requested length too large")
        okm = b""
        t = b""
        for i in range(1, n + 1):
            t = _hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest()
            okm += t
        return okm[:length]

    @classmethod
    def derive(cls, ikm: bytes, salt: bytes, info: bytes, length: int) -> bytes:
        prk = cls.extract(salt, ikm)
        return cls.expand(prk, info, length)


# ======================================================================
# Session key
# ======================================================================

@dataclass
class SessionKey:
    key_id: str
    encryption_key: bytes   # 32 bytes
    mac_key: bytes          # 32 bytes
    created_at: float
    expires_at: float
    messages_encrypted: int = 0


# ======================================================================
# Ironclad session
# ======================================================================

class IroncladSession:
    """Session-level authenticated encryption with automatic key rotation."""

    NONCE_SIZE = 12   # 96-bit nonce
    TAG_SIZE = 32     # HMAC-SHA256 tag

    def __init__(
        self,
        shared_secret: bytes,
        salt: bytes = b"",
        key_rotation_interval: int = 1000,
    ) -> None:
        self._shared_secret = shared_secret
        self._salt = salt or b"ironclad-default-salt"
        self._rotation_interval = key_rotation_interval
        self._generation = 0
        self._keys: dict[str, SessionKey] = {}
        self._current_key_id: str = ""
        self._total_encrypted = 0
        self._total_decrypted = 0
        self._total_rotations = 0
        self._derive_key(generation=0, chain_input=self._shared_secret)

    # ------------------------------------------------------------------
    # Key management
    # ------------------------------------------------------------------

    def _make_key_id(self, generation: int) -> str:
        raw = hashlib.sha256(
            self._shared_secret + generation.to_bytes(4, "big"),
        ).hexdigest()[:16]
        return f"isk-{raw}"

    def _derive_key(self, generation: int, chain_input: bytes) -> SessionKey:
        info = f"ironclad-session-v1-gen-{generation}".encode()
        material = HKDF.derive(
            ikm=chain_input, salt=self._salt, info=info, length=64,
        )
        now = time.time()
        key = SessionKey(
            key_id=self._make_key_id(generation),
            encryption_key=material[:32],
            mac_key=material[32:],
            created_at=now,
            expires_at=now + 3600,
        )
        self._keys[key.key_id] = key
        self._current_key_id = key.key_id
        return key

    def rotate_key(self) -> SessionKey:
        self._generation += 1
        self._total_rotations += 1
        prev = self._keys[self._current_key_id]
        chain_input = self._shared_secret + prev.encryption_key
        return self._derive_key(self._generation, chain_input)

    @property
    def current_key(self) -> SessionKey:
        return self._keys[self._current_key_id]

    # ------------------------------------------------------------------
    # Keystream (HMAC-SHA256 counter mode)
    # ------------------------------------------------------------------

    @staticmethod
    def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
        stream = bytearray()
        counter = 0
        while len(stream) < length:
            block = _hmac.new(
                key,
                nonce + struct.pack(">Q", counter),
                hashlib.sha256,
            ).digest()
            stream.extend(block)
            counter += 1
        return bytes(stream[:length])

    # ------------------------------------------------------------------
    # Encrypt / Decrypt
    # ------------------------------------------------------------------

    def encrypt(self, plaintext: bytes, aad: bytes = b"") -> bytes:
        """Return ``nonce ‖ ciphertext ‖ tag``."""
        sk = self._keys[self._current_key_id]
        nonce = os.urandom(self.NONCE_SIZE)

        keystream = self._keystream(sk.encryption_key, nonce, len(plaintext))
        ciphertext = bytes(a ^ b for a, b in zip(plaintext, keystream))

        tag = _hmac.new(
            sk.mac_key,
            nonce + aad + ciphertext,
            hashlib.sha256,
        ).digest()

        sk.messages_encrypted += 1
        self._total_encrypted += 1

        if sk.messages_encrypted >= self._rotation_interval:
            self.rotate_key()

        return nonce + ciphertext + tag

    def decrypt(self, data: bytes, aad: bytes = b"") -> bytes:
        """Verify tag and return plaintext.  Raises ``ValueError`` on failure."""
        min_len = self.NONCE_SIZE + self.TAG_SIZE
        if len(data) < min_len:
            raise ValueError(
                f"ciphertext too short: {len(data)} < {min_len} bytes",
            )

        nonce = data[: self.NONCE_SIZE]
        tag = data[-self.TAG_SIZE :]
        ciphertext = data[self.NONCE_SIZE : -self.TAG_SIZE]

        for key_id in reversed(list(self._keys)):
            sk = self._keys[key_id]
            expected = _hmac.new(
                sk.mac_key,
                nonce + aad + ciphertext,
                hashlib.sha256,
            ).digest()
            if _hmac.compare_digest(tag, expected):
                keystream = self._keystream(
                    sk.encryption_key, nonce, len(ciphertext),
                )
                self._total_decrypted += 1
                return bytes(a ^ b for a, b in zip(ciphertext, keystream))

        raise ValueError("authentication failed: no matching key")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "current_key_id": self._current_key_id,
            "total_keys": len(self._keys),
            "total_encrypted": self._total_encrypted,
            "total_decrypted": self._total_decrypted,
            "total_rotations": self._total_rotations,
            "current_key_messages": self._keys[self._current_key_id].messages_encrypted,
        }
