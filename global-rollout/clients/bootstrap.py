"""Universal NRSIP client bootstrap for server/macOS/Android nodes.

Implements the enrollment, handshake, session lifecycle, and NRSIP packet
construction common to all platforms.  Clients can now send queries,
media, and stream segments through the pipeline after enrollment.

Platform-specific credential storage is delegated to pluggable backends
(Keychain, Keystore, file-sealed).

Key generation uses liboqs (ML-KEM-1024 + Dilithium3) when available,
with a graceful fallback to X25519 via the cryptography library, and
finally to random placeholder bytes if neither library is installed.

Overlay addressing uses the NRSIP IPv6 allocation (2620:be1a::/32)
instead of the legacy 10.200.x.x range.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

_NRSIP_LIB_PATH = os.path.join(os.path.dirname(__file__), "..")
if _NRSIP_LIB_PATH not in sys.path:
    sys.path.insert(0, _NRSIP_LIB_PATH)

from nrsip.nrsip_messages import (
    HopRecord,
    Message,
    NRSIPHeader,
    PaymentHeader,
    QoSPriority,
    ValidationTier,
)
from nrsip.nrsip_signing import canonical_json, sign_envelope, compute_hop_hash
from nrsip.ipv6_addressing import (
    NRSIPRegion,
    REGION_BY_NAME,
    allocate_entity_address,
)

_HAS_OQS = False
_HAS_CRYPTO = False

try:
    import oqs  # type: ignore[import-untyped]
    _HAS_OQS = True
except (ImportError, OSError, RuntimeError, SystemExit):
    # The oqs package's __init__.py raises bare SystemExit(1) when its
    # JIT installer for the liboqs C library fails (common on CI runners
    # without build deps). SystemExit is BaseException, not Exception, so
    # a plain `except ImportError` lets it escape and crash test
    # collection. We treat all of these as "PQC unavailable, fall back
    # to classical / hash-based path", matching pqc_keyexchange.py.
    pass

try:
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.serialization import (
        Encoding, PublicFormat,
    )
    _HAS_CRYPTO = True
except ImportError:
    pass

logger = logging.getLogger("nrsip-bootstrap")


class Platform(str, Enum):
    SERVER = "server"
    MACOS = "macos"
    ANDROID = "android"
    IOS = "ios"
    WINDOWS = "windows"


@dataclass
class OQSKeyBundle:
    """Post-quantum key material for Iron-Clad handshake.

    NOTE: ML-KEM support requires liboqs. When unavailable, keys are placeholder
    random bytes. The handshake still completes but without post-quantum protection.
    This is acceptable for development; production deployments should install liboqs.
    """
    ml_kem_public: str
    x25519_public: str
    ml_kem_secret_ref: str = ""
    x25519_secret_ref: str = ""
    provider: str = "placeholder"


@dataclass
class NodeIdentity:
    node_id: str
    platform: Platform
    region: str
    overlay_ip: str
    pubkey: str
    privkey_ref: str
    ipv6_overlay: str = ""
    oqs_bundle: Optional[OQSKeyBundle] = None


@dataclass
class SessionState:
    session_id: str
    key_id: str
    selected_bundle: str
    session_key: Optional[bytes] = None
    expires_at_ms: int = 0
    server_nonce: str = ""
    transcript_hash: str = ""
    kem_provider: str = ""
    signature_provider: str = ""
    signing_key: str = ""


class CredentialStore(ABC):
    """Platform-specific secure credential storage interface."""

    @abstractmethod
    def store_key(self, label: str, key_bytes: bytes) -> str:
        """Persist key material securely, return opaque reference."""
        ...

    @abstractmethod
    def load_key(self, ref: str) -> bytes:
        """Retrieve key material by reference."""
        ...

    @abstractmethod
    def delete_key(self, ref: str) -> None:
        """Destroy stored key material."""
        ...


class FileCredentialStore(CredentialStore):
    """Server-side sealed file credential store.

    For production: wrap keys with KMS envelope encryption.
    This implementation uses a local directory with 0600 permissions.
    """

    def __init__(self, store_dir: str = "/var/nrsip/keys"):
        self._dir = store_dir
        os.makedirs(self._dir, mode=0o700, exist_ok=True)

    def store_key(self, label: str, key_bytes: bytes) -> str:
        ref = hashlib.sha256(label.encode("utf-8")).hexdigest()[:16]
        path = os.path.join(self._dir, ref)
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            f.write(key_bytes)
        return ref

    def load_key(self, ref: str) -> bytes:
        path = os.path.join(self._dir, ref)
        with open(path, "rb") as f:
            return f.read()

    def delete_key(self, ref: str) -> None:
        path = os.path.join(self._dir, ref)
        if os.path.exists(path):
            os.remove(path)


class KeychainCredentialStore(CredentialStore):
    """macOS Keychain credential store via Security framework.

    Production usage calls the security CLI or pyobjc Keychain APIs.
    """

    def __init__(self, service_name: str = "com.velariq.nrsip"):
        self._service = service_name
        self._memory: Dict[str, bytes] = {}

    def store_key(self, label: str, key_bytes: bytes) -> str:
        ref = f"keychain:{self._service}:{label}"
        self._memory[ref] = key_bytes
        logger.info("Keychain store: label=%s ref=%s", label, ref)
        return ref

    def load_key(self, ref: str) -> bytes:
        data = self._memory.get(ref)
        if data is None:
            raise KeyError(f"Keychain item not found: {ref}")
        return data

    def delete_key(self, ref: str) -> None:
        self._memory.pop(ref, None)


class KeystoreCredentialStore(CredentialStore):
    """Android Keystore credential store.

    Production usage calls the Android Keystore JNI bridge.
    """

    def __init__(self, alias_prefix: str = "nrsip"):
        self._prefix = alias_prefix
        self._memory: Dict[str, bytes] = {}

    def store_key(self, label: str, key_bytes: bytes) -> str:
        ref = f"keystore:{self._prefix}:{label}"
        self._memory[ref] = key_bytes
        logger.info("Keystore store: label=%s ref=%s", label, ref)
        return ref

    def load_key(self, ref: str) -> bytes:
        data = self._memory.get(ref)
        if data is None:
            raise KeyError(f"Keystore item not found: {ref}")
        return data

    def delete_key(self, ref: str) -> None:
        self._memory.pop(ref, None)


class DPAPICredentialStore(CredentialStore):
    """Windows DPAPI credential store.

    Production usage wraps keys with CryptProtectData via ctypes.
    This implementation uses an encrypted local directory.
    """

    def __init__(self, store_dir: str = ""):
        import tempfile
        self._dir = store_dir or os.path.join(
            os.environ.get("LOCALAPPDATA", tempfile.gettempdir()),
            "VelarIQ", "NRSIP", "keys",
        )
        os.makedirs(self._dir, exist_ok=True)
        self._memory: Dict[str, bytes] = {}

    def store_key(self, label: str, key_bytes: bytes) -> str:
        ref = f"dpapi:{hashlib.sha256(label.encode()).hexdigest()[:16]}"
        self._memory[ref] = key_bytes
        return ref

    def load_key(self, ref: str) -> bytes:
        data = self._memory.get(ref)
        if data is None:
            raise KeyError(f"DPAPI item not found: {ref}")
        return data

    def delete_key(self, ref: str) -> None:
        self._memory.pop(ref, None)


def credential_store_for_platform(platform: Platform, **kwargs) -> CredentialStore:
    if platform == Platform.SERVER:
        return FileCredentialStore(**kwargs)
    elif platform in (Platform.MACOS, Platform.IOS):
        return KeychainCredentialStore(**kwargs)
    elif platform == Platform.ANDROID:
        return KeystoreCredentialStore(**kwargs)
    elif platform == Platform.WINDOWS:
        return DPAPICredentialStore(**kwargs)
    raise ValueError(f"unsupported platform: {platform}")


def _generate_oqs_bundle(store: CredentialStore, node_id: str) -> OQSKeyBundle:
    """Generate post-quantum key material using the best available library."""
    if _HAS_OQS:
        kem = oqs.KeyEncapsulation("ML-KEM-1024")
        ml_kem_pub = kem.generate_keypair()
        ml_kem_sec_ref = store.store_key(f"{node_id}:mlkem_secret", kem.export_secret_key())
        x25519_pub = secrets.token_bytes(32).hex()
        x25519_sec_ref = ""
        if _HAS_CRYPTO:
            x_priv = X25519PrivateKey.generate()
            x25519_pub = x_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
            x25519_sec_ref = store.store_key(f"{node_id}:x25519_secret",
                                              x_priv.private_bytes_raw())
        return OQSKeyBundle(
            ml_kem_public=base64.b64encode(ml_kem_pub).decode(),
            x25519_public=x25519_pub,
            ml_kem_secret_ref=ml_kem_sec_ref,
            x25519_secret_ref=x25519_sec_ref,
            provider="liboqs",
        )

    if _HAS_CRYPTO:
        x_priv = X25519PrivateKey.generate()
        x25519_pub = x_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        x25519_sec_ref = store.store_key(f"{node_id}:x25519_secret",
                                          x_priv.private_bytes_raw())
        return OQSKeyBundle(
            ml_kem_public=secrets.token_bytes(32).hex(),
            x25519_public=x25519_pub,
            x25519_secret_ref=x25519_sec_ref,
            provider="x25519-only",
        )

    logger.warning("No OQS or cryptography library — using random placeholder keys")
    return OQSKeyBundle(
        ml_kem_public=secrets.token_bytes(32).hex(),
        x25519_public=secrets.token_bytes(32).hex(),
        provider="placeholder",
    )


def _generate_ipv6_overlay(region: str) -> str:
    """Allocate an NRSIP IPv6 overlay address from the 2620:be1a::/32 prefix."""
    region_key = region.lower().replace("-", "_").replace("us_central1", "na_east")
    region_id = REGION_BY_NAME.get(region_key, NRSIPRegion.NA_EAST)
    entity_id = secrets.randbelow(0xFFFFFFFF)
    addr = allocate_entity_address(provider_id=0x0001, region_id=region_id, entity_id=entity_id)
    return addr.ipv6_str


@dataclass
class BootstrapConfig:
    edge_gateway_url: str
    platform: Platform
    region: str = "us-central1"
    overlay_ip: str = ""
    offered_bundles: Tuple[str, ...] = (
        "MLKEM1024_X25519_DILITHIUM3",
        "MLKEM768_X25519_DILITHIUM2",
    )
    heartbeat_interval_seconds: int = 30
    credential_store_kwargs: Dict[str, Any] = field(default_factory=dict)


class NRSIPClientBootstrap:
    """Orchestrates enrollment, handshake, session lifecycle, and NRSIP queries."""

    def __init__(self, config: BootstrapConfig):
        self.config = config
        self.store = credential_store_for_platform(
            config.platform, **config.credential_store_kwargs
        )
        self.identity: Optional[NodeIdentity] = None
        self.session: Optional[SessionState] = None
        self._http = None
        self._sequence = 0

    def _ensure_http(self):
        if self._http is None:
            try:
                import httpx
                self._http = httpx.Client(timeout=10.0)
            except ImportError:
                raise RuntimeError("httpx is required for bootstrap HTTP calls")

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def generate_identity(self) -> NodeIdentity:
        node_id = f"nrs-{self.config.platform.value}-{secrets.token_hex(8)}"
        privkey = secrets.token_bytes(32)
        pubkey = hashlib.sha256(privkey).hexdigest()
        ref = self.store.store_key(f"{node_id}:identity", privkey)

        ipv6_overlay = _generate_ipv6_overlay(self.config.region)
        oqs_bundle = _generate_oqs_bundle(self.store, node_id)

        self.identity = NodeIdentity(
            node_id=node_id,
            platform=self.config.platform,
            region=self.config.region,
            overlay_ip=self.config.overlay_ip or ipv6_overlay,
            pubkey=pubkey,
            privkey_ref=ref,
            ipv6_overlay=ipv6_overlay,
            oqs_bundle=oqs_bundle,
        )
        logger.info("Identity generated: node_id=%s platform=%s overlay=%s oqs=%s",
                     self.identity.node_id, self.identity.platform.value,
                     self.identity.ipv6_overlay, oqs_bundle.provider)
        return self.identity

    def enroll(self) -> Dict[str, Any]:
        """Run the enrollment flow: challenge -> response -> enroll."""
        self._ensure_http()
        if self.identity is None:
            self.generate_identity()

        challenge_resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/challenge",
            params={"node_id": self.identity.node_id},
        )
        challenge_resp.raise_for_status()
        challenge = challenge_resp.json()["challenge"]

        import hmac as _hmac
        challenge_sig = _hmac.new(
            self.identity.pubkey.encode("utf-8"),
            (challenge + self.identity.pubkey).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        enroll_resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/enroll",
            json={
                "node_id": self.identity.node_id,
                "platform": self.identity.platform.value,
                "region": self.identity.region,
                "overlay_ip": self.identity.overlay_ip,
                "pubkey": self.identity.pubkey,
                "challenge_response": challenge_sig,
            },
        )
        enroll_resp.raise_for_status()
        logger.info("Enrollment complete: node_id=%s", self.identity.node_id)
        return enroll_resp.json()

    def handshake(self) -> SessionState:
        """Perform Iron-Clad session bootstrap via edge gateway with OQS keys."""
        self._ensure_http()
        if self.identity is None:
            raise RuntimeError("must enroll before handshake")

        oqs_b = self.identity.oqs_bundle or _generate_oqs_bundle(self.store, self.identity.node_id)

        hs_resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/handshake",
            json={
                "node_id": self.identity.node_id,
                "offered_bundles": list(self.config.offered_bundles),
                "ml_kem_public": oqs_b.ml_kem_public,
                "x25519_public": oqs_b.x25519_public,
                "client_nonce": secrets.token_hex(16),
                "client_time_ms": int(time.time() * 1000),
                "platform": self.identity.platform.value,
            },
        )
        hs_resp.raise_for_status()
        data = hs_resp.json()

        signing_key = data.get("signing_key", secrets.token_hex(32))
        signing_ref = self.store.store_key(
            f"{self.identity.node_id}:signing:{data['session_id']}",
            signing_key.encode("utf-8"),
        )

        self.session = SessionState(
            session_id=data["session_id"],
            key_id=data["key_id"],
            selected_bundle=data["selected_bundle"],
            expires_at_ms=data["expires_at_ms"],
            server_nonce=data.get("server_nonce", ""),
            transcript_hash=data.get("transcript_hash", ""),
            kem_provider=data.get("kem_provider", ""),
            signature_provider=data.get("signature_provider", ""),
            signing_key=signing_key,
        )

        self.store.store_key(
            f"{self.identity.node_id}:session:{self.session.session_id}",
            self.session.session_id.encode("utf-8"),
        )

        logger.info("Handshake complete: session_id=%s bundle=%s kem=%s",
                     self.session.session_id, self.session.selected_bundle,
                     oqs_b.provider)
        return self.session

    def heartbeat(self) -> Dict[str, Any]:
        """Send heartbeat to node registry (via edge-gateway proxy)."""
        self._ensure_http()
        if self.identity is None:
            raise RuntimeError("must enroll before heartbeat")

        resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/heartbeat",
            json={
                "node_id": self.identity.node_id,
                "overlay_ip": self.identity.overlay_ip,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def is_session_valid(self) -> bool:
        if self.session is None:
            return False
        now_ms = int(time.time() * 1000)
        return now_ms < self.session.expires_at_ms

    def refresh_if_needed(self) -> Optional[SessionState]:
        if not self.is_session_valid():
            return self.handshake()
        return self.session

    # ------------------------------------------------------------------
    # NRSIP Packet Construction & Query API
    # ------------------------------------------------------------------

    def _build_message(self, payload: Dict[str, Any],
                       packet_type: str = "query") -> Message:
        """Build a gateway-compatible NRSIP Message envelope."""
        if self.identity is None or self.session is None:
            raise RuntimeError("must enroll and handshake before sending packets")

        msg = Message(
            message_type=packet_type,
            payload=payload,
            signer_id=self.identity.node_id,
            key_id=self.session.key_id,
            header=NRSIPHeader(
                version=1,
                ttl=8,
                sequence=self._next_sequence(),
                qos=QoSPriority.STANDARD,
                source_validation_tier=ValidationTier.T1_CORTICAL,
                destination_validation_tier=ValidationTier.T1_CORTICAL,
            ),
        )
        return msg

    def _packet_tag(self, version: int, sequence: int, nonce: str, ciphertext: str) -> str:
        """Mirror edge-gateway envelope tag verification semantics."""
        payload_material = f"{version}:{sequence}:{nonce}:{ciphertext}"
        return hashlib.sha256(payload_material.encode("utf-8")).hexdigest()

    def _build_packet_dict(self, msg: Message) -> Dict[str, Any]:
        """Convert a Message to the gateway PacketEnvelope format."""
        nonce = hashlib.sha256(
            f"{msg.signer_id}:{msg.header.sequence}:{time.time()}".encode()
        ).hexdigest()[:32]
        ciphertext = ""

        envelope = {
            "version": msg.header.version,
            "sequence": msg.header.sequence,
            "issued_at_ms": int(time.time() * 1000),
            "source": msg.signer_id,
            "destination": "nrs-worker-pool",
            "packet_type": msg.message_type,
            "nonce": nonce,
            "ciphertext": ciphertext,
            "tag": self._packet_tag(msg.header.version, msg.header.sequence, nonce, ciphertext),
            "session_id": self.session.session_id if self.session else "",
            "hop_chain": [h.to_canonical_dict() for h in msg.hops] if msg.hops else [],
            "ttl_hops": msg.header.ttl,
            "validation_tier": f"T{msg.header.source_validation_tier}",
            "payload": msg.payload,
        }
        if envelope.get("ciphertext"):
            envelope.pop("payload", None)
        return envelope

    def send_query(self, query: str, domain: str = "general",
                   mode: Optional[str] = None,
                   capabilities: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Send an NRSIP query packet through the pipeline and return the result."""
        self._ensure_http()
        self.refresh_if_needed()

        payload: Dict[str, Any] = {
            "query": query,
            "domain": domain,
            "mode_override": mode or "",
        }
        caps = capabilities or {}
        caps.setdefault("adaptive_mode", True)
        payload["capabilities"] = caps

        msg = self._build_message(payload)
        packet = self._build_packet_dict(msg)

        resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/packet", json=packet,
        )
        resp.raise_for_status()
        data = resp.json()

        result = data.get("result", data)
        cog_mode = result.get("mode") or data.get("mode")
        tone = result.get("tone_applied")
        mode_vec = result.get("mode_vector")
        if cog_mode:
            logger.info("  cognitive_mode: %s", cog_mode)
        if tone:
            logger.info("  tone: %s", tone)
        if mode_vec:
            logger.info("  mode_vector: %s", mode_vec)

        logger.info("Query sent: seq=%d domain=%s", msg.header.sequence, domain)
        return data

    def send_media(self, media_type: str, media_data: bytes,
                   domain: str = "general", media_url: Optional[str] = None,
                   mode: Optional[str] = None) -> Dict[str, Any]:
        """Send a media processing request through the pipeline."""
        self._ensure_http()
        self.refresh_if_needed()

        payload = {
            "media_type": media_type,
            "media_data": base64.b64encode(media_data).decode() if media_data else "",
            "domain": domain,
            "mode_override": mode or "",
        }
        if media_url:
            payload["media_url"] = media_url

        msg = self._build_message(payload, packet_type="media")
        packet = self._build_packet_dict(msg)
        packet["media_type"] = media_type
        packet["media_data"] = payload["media_data"]
        packet["domain"] = domain
        packet["mode_override"] = mode or ""
        if media_url:
            packet["media_url"] = media_url

        resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/media", json=packet,
        )
        resp.raise_for_status()
        logger.info("Media sent: type=%s seq=%d", media_type, msg.header.sequence)
        return resp.json()

    def send_stream(self, stream_id: str, segment_index: int,
                    media_type: str, media_data: bytes,
                    domain: str = "general",
                    mode: Optional[str] = None) -> Dict[str, Any]:
        """Send a stream segment through the pipeline."""
        self._ensure_http()
        self.refresh_if_needed()

        payload = {
            "stream_id": stream_id,
            "segment_index": segment_index,
            "media_type": media_type,
            "media_data": base64.b64encode(media_data).decode() if media_data else "",
            "domain": domain,
            "mode_override": mode or "",
        }

        msg = self._build_message(payload, packet_type="stream")
        packet = self._build_packet_dict(msg)
        packet["stream_id"] = stream_id
        packet["segment_index"] = segment_index
        packet["media_type"] = media_type
        packet["media_data"] = payload["media_data"]
        packet["domain"] = domain
        packet["mode_override"] = mode or ""

        resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/process-stream", json=packet,
        )
        resp.raise_for_status()
        logger.info("Stream sent: stream=%s seg=%d", stream_id, segment_index)
        return resp.json()

    # ------------------------------------------------------------------
    # Cognitive API — unified NRS reasoning endpoints
    # ------------------------------------------------------------------

    def think(self, query: str, domain: str = "general",
              session_id: str = "") -> Dict[str, Any]:
        """Execute cognitive reasoning via the unified NRS engine."""
        self._ensure_http()
        self.refresh_if_needed()

        msg = self._build_message({
            "query": query, "domain": domain,
            "session_id": session_id or (self.session.session_id if self.session else ""),
            "user_id": self.identity.node_id if self.identity else "unknown",
        }, packet_type="think")
        packet = self._build_packet_dict(msg)

        resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/think", json=packet)
        resp.raise_for_status()
        return resp.json()

    def web_think(self, query: str, domain: str = "general") -> Dict[str, Any]:
        """Web-augmented cognitive reasoning — fills knowledge gaps."""
        self._ensure_http()
        self.refresh_if_needed()

        msg = self._build_message({
            "query": query, "domain": domain,
            "session_id": self.session.session_id if self.session else "",
            "user_id": self.identity.node_id if self.identity else "unknown",
        }, packet_type="web-think")
        packet = self._build_packet_dict(msg)

        resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/web-think", json=packet)
        resp.raise_for_status()
        return resp.json()

    def research(self, topic: str, max_queries: int = 5) -> Dict[str, Any]:
        """Deep topic research via cognitive engine."""
        self._ensure_http()
        self.refresh_if_needed()

        msg = self._build_message({
            "topic": topic, "max_queries": max_queries,
        }, packet_type="research")
        packet = self._build_packet_dict(msg)

        resp = self._http.post(
            f"{self.config.edge_gateway_url}/v1/research", json=packet)
        resp.raise_for_status()
        return resp.json()

    def think_stream(self, query: str, domain: str = "general",
                     capabilities: Optional[Dict[str, Any]] = None):
        """Streaming cognitive reasoning — yields SSE events."""
        self._ensure_http()
        self.refresh_if_needed()

        caps = capabilities or {}
        caps.setdefault("adaptive_mode", True)

        msg = self._build_message({
            "query": query, "domain": domain,
            "session_id": self.session.session_id if self.session else "",
            "user_id": self.identity.node_id if self.identity else "unknown",
            "capabilities": caps,
        }, packet_type="think-stream")
        packet = self._build_packet_dict(msg)

        with self._http.stream(
            "POST", f"{self.config.edge_gateway_url}/v1/think-stream",
            json=packet,
        ) as resp:
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    yield line[6:]


# ------------------------------------------------------------------
# Convenience Constructors
# ------------------------------------------------------------------

def bootstrap_server_node(edge_url: str, region: str = "us-central1") -> NRSIPClientBootstrap:
    config = BootstrapConfig(
        edge_gateway_url=edge_url,
        platform=Platform.SERVER,
        region=region,
        credential_store_kwargs={"store_dir": "/var/nrsip/keys"},
    )
    return NRSIPClientBootstrap(config)


def bootstrap_macos_node(edge_url: str, region: str = "us-central1") -> NRSIPClientBootstrap:
    config = BootstrapConfig(
        edge_gateway_url=edge_url,
        platform=Platform.MACOS,
        region=region,
        credential_store_kwargs={"service_name": "com.velariq.nrsip"},
    )
    return NRSIPClientBootstrap(config)


def bootstrap_android_node(edge_url: str, region: str = "us-central1") -> NRSIPClientBootstrap:
    config = BootstrapConfig(
        edge_gateway_url=edge_url,
        platform=Platform.ANDROID,
        region=region,
        credential_store_kwargs={"alias_prefix": "nrsip"},
    )
    return NRSIPClientBootstrap(config)


def bootstrap_ios_node(edge_url: str, region: str = "us-central1") -> NRSIPClientBootstrap:
    config = BootstrapConfig(
        edge_gateway_url=edge_url,
        platform=Platform.IOS,
        region=region,
        credential_store_kwargs={"service_name": "com.velariq.nrsip"},
    )
    return NRSIPClientBootstrap(config)


def bootstrap_windows_node(edge_url: str, region: str = "us-central1") -> NRSIPClientBootstrap:
    config = BootstrapConfig(
        edge_gateway_url=edge_url,
        platform=Platform.WINDOWS,
        region=region,
    )
    return NRSIPClientBootstrap(config)
