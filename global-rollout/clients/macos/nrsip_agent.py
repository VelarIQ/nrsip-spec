"""macOS NRSIP agent: persistent daemon for enrollment, session, heartbeat, and queries.

Designed to run as a launchd service on macOS. Stores credentials
in Keychain, maintains persistent session, auto-refreshes before expiry.
Supports query, media, and stream processing through the NRSIP pipeline.
"""

from __future__ import annotations

import logging
import signal
import sys
import time

sys.path.insert(0, "..")
from bootstrap import NRSIPClientBootstrap, BootstrapConfig, Platform

logger = logging.getLogger("nrsip-macos-agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

EDGE_URL = "https://edge.nrsip.velariq.net"
REGION = "us-central1"
HEARTBEAT_INTERVAL = 30

_running = True


def _signal_handler(signum, frame):
    global _running
    logger.info("Received signal %d, shutting down", signum)
    _running = False


def main():
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    config = BootstrapConfig(
        edge_gateway_url=EDGE_URL,
        platform=Platform.MACOS,
        region=REGION,
        credential_store_kwargs={"service_name": "com.velariq.nrsip"},
        heartbeat_interval_seconds=HEARTBEAT_INTERVAL,
    )
    client = NRSIPClientBootstrap(config)

    logger.info("Generating macOS node identity...")
    identity = client.generate_identity()
    logger.info("Node ID: %s  Overlay: %s  OQS: %s",
                identity.node_id, identity.ipv6_overlay,
                identity.oqs_bundle.provider if identity.oqs_bundle else "none")

    logger.info("Enrolling with edge gateway...")
    client.enroll()

    logger.info("Initiating Iron-Clad handshake...")
    session = client.handshake()
    logger.info("Session established: %s  Bundle: %s", session.session_id, session.selected_bundle)

    logger.info("Entering heartbeat loop (interval=%ds)...", HEARTBEAT_INTERVAL)
    while _running:
        try:
            client.heartbeat()
            client.refresh_if_needed()
        except Exception:
            logger.exception("Heartbeat/refresh error, will retry")
        time.sleep(HEARTBEAT_INTERVAL)

    logger.info("macOS agent shutdown complete")


def query(client: NRSIPClientBootstrap, text: str,
          domain: str = "general", mode: str | None = None) -> dict:
    """Send a query through the NRSIP pipeline. Callable from other code."""
    return client.send_query(text, domain=domain, mode=mode)


def send_media(client: NRSIPClientBootstrap, media_type: str,
               media_data: bytes, domain: str = "general") -> dict:
    """Send media for processing through the NRSIP pipeline."""
    return client.send_media(media_type, media_data, domain=domain)


def send_stream(client: NRSIPClientBootstrap, stream_id: str,
                segment_index: int, media_type: str,
                media_data: bytes, domain: str = "general") -> dict:
    """Send a stream segment through the NRSIP pipeline."""
    return client.send_stream(stream_id, segment_index, media_type,
                              media_data, domain=domain)


if __name__ == "__main__":
    main()
