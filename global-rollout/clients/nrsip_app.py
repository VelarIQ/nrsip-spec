#!/usr/bin/env python3
"""NRSIP Client — Cross-platform GUI application.

Provides enrollment, session management, querying, and status monitoring
through a native-feeling tkinter interface. Packaged as:
  - macOS:   NRS-Client.app inside NRS-Client.dmg
  - Windows: NRS-Client.exe
"""

from __future__ import annotations

import logging
import os
import platform
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from bootstrap import (
    NRSIPClientBootstrap,
    BootstrapConfig,
    Platform,
    _HAS_OQS,
    _HAS_CRYPTO,
)

logger = logging.getLogger("nrsip-app")

EDGE_URL_DEFAULT = "https://edge.nrsip.velariq.net"
REGIONS = [
    "us-central1", "us-east1", "us-west1",
    "me-gulf", "eu-west", "apac", "latam", "africa",
]


def _detect_platform() -> Platform:
    s = platform.system()
    if s == "Darwin":
        return Platform.MACOS
    if s == "Windows":
        return Platform.WINDOWS
    return Platform.SERVER


class NRSIPApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("VelarIQ NRS — NRSIP Client")
        self.root.minsize(640, 580)
        self.root.geometry("720x680")

        self.edge_url = tk.StringVar(value=EDGE_URL_DEFAULT)
        self.region_var = tk.StringVar(value="us-central1")
        self.query_var = tk.StringVar()
        self.domain_var = tk.StringVar(value="general")
        self.status_text = tk.StringVar(value="Disconnected")
        self.node_id_text = tk.StringVar(value="—")
        self.overlay_text = tk.StringVar(value="—")
        self.session_text = tk.StringVar(value="—")
        self.oqs_text = tk.StringVar(value="—")

        self._client: NRSIPClientBootstrap | None = None
        self._log_queue: queue.Queue = queue.Queue()
        self._connected = False

        self._build_ui()
        self._poll_log()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main, text="VelarIQ NRS — NRSIP Client",
                  font=("", 16, "bold")).pack(anchor=tk.W)
        ttk.Label(main, text="Neuromorphic Reasoning System — Post-Quantum Secure",
                  foreground="gray").pack(anchor=tk.W, pady=(0, 8))

        # --- Connection ---
        f_conn = ttk.LabelFrame(main, text="Connection", padding=8)
        f_conn.pack(fill=tk.X, pady=4)
        row = ttk.Frame(f_conn)
        row.pack(fill=tk.X)
        ttk.Label(row, text="Edge Gateway:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(row, textvariable=self.edge_url, width=40).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Label(row, text="Region:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(row, textvariable=self.region_var, values=REGIONS,
                     width=14, state="readonly").pack(side=tk.LEFT)
        row2 = ttk.Frame(f_conn)
        row2.pack(fill=tk.X, pady=(6, 0))
        self.btn_connect = ttk.Button(row2, text="Connect & Enroll",
                                       command=self._start_connect)
        self.btn_connect.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_disconnect = ttk.Button(row2, text="Disconnect",
                                          command=self._disconnect, state=tk.DISABLED)
        self.btn_disconnect.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(row2, textvariable=self.status_text, font=("", 10, "bold"),
                  foreground="red").pack(side=tk.LEFT)

        # --- Status ---
        f_status = ttk.LabelFrame(main, text="Node Status", padding=8)
        f_status.pack(fill=tk.X, pady=4)
        for label, var in [
            ("Node ID:", self.node_id_text),
            ("IPv6 Overlay:", self.overlay_text),
            ("Session:", self.session_text),
            ("OQS Provider:", self.oqs_text),
        ]:
            r = ttk.Frame(f_status)
            r.pack(fill=tk.X)
            ttk.Label(r, text=label, width=14, anchor=tk.W).pack(side=tk.LEFT)
            ttk.Label(r, textvariable=var, foreground="navy").pack(side=tk.LEFT)

        # --- Query ---
        f_query = ttk.LabelFrame(main, text="Query", padding=8)
        f_query.pack(fill=tk.X, pady=4)
        row_q = ttk.Frame(f_query)
        row_q.pack(fill=tk.X)
        ttk.Entry(row_q, textvariable=self.query_var, width=50).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Label(row_q, text="Domain:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(row_q, textvariable=self.domain_var,
                     values=["general", "medical", "legal", "financial",
                             "engineering", "physics"],
                     width=12, state="readonly").pack(side=tk.LEFT, padx=(0, 4))
        self.btn_query = ttk.Button(row_q, text="Send", command=self._send_query,
                                     state=tk.DISABLED)
        self.btn_query.pack(side=tk.LEFT)

        # --- Log ---
        f_log = ttk.LabelFrame(main, text="Activity Log", padding=4)
        f_log.pack(fill=tk.BOTH, expand=True, pady=4)
        self.log_text = scrolledtext.ScrolledText(
            f_log, height=14, wrap=tk.WORD, state=tk.DISABLED,
            font=("Consolas" if platform.system() == "Windows" else "Menlo", 10))
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # --- Footer ---
        f_foot = ttk.Frame(main)
        f_foot.pack(fill=tk.X, pady=(4, 0))
        oqs_label = "liboqs" if _HAS_OQS else ("cryptography" if _HAS_CRYPTO else "placeholder")
        ttk.Label(f_foot, text=f"OQS: {oqs_label} | Platform: {_detect_platform().value}",
                  foreground="gray").pack(side=tk.LEFT)

    def _log(self, msg: str) -> None:
        self._log_queue.put(msg)

    def _poll_log(self) -> None:
        try:
            while True:
                msg = self._log_queue.get_nowait()
                self.log_text.config(state=tk.NORMAL)
                ts = time.strftime("%H:%M:%S")
                self.log_text.insert(tk.END, f"[{ts}] {msg}\n")
                self.log_text.see(tk.END)
                self.log_text.config(state=tk.DISABLED)
        except queue.Empty:
            pass
        self.root.after(200, self._poll_log)

    def _start_connect(self) -> None:
        self.btn_connect.config(state=tk.DISABLED)
        self.status_text.set("Connecting...")
        threading.Thread(target=self._do_connect, daemon=True).start()

    def _do_connect(self) -> None:
        try:
            plat = _detect_platform()
            kw: dict = {}
            if plat == Platform.MACOS:
                kw = {"service_name": "com.velariq.nrsip"}
            elif plat == Platform.ANDROID:
                kw = {"alias_prefix": "nrsip"}

            config = BootstrapConfig(
                edge_gateway_url=self.edge_url.get(),
                platform=plat,
                region=self.region_var.get(),
                credential_store_kwargs=kw,
            )
            self._client = NRSIPClientBootstrap(config)

            self._log("Generating identity...")
            identity = self._client.generate_identity()
            self.root.after(0, lambda: self.node_id_text.set(identity.node_id))
            self.root.after(0, lambda: self.overlay_text.set(identity.ipv6_overlay))
            provider = identity.oqs_bundle.provider if identity.oqs_bundle else "none"
            self.root.after(0, lambda: self.oqs_text.set(provider))

            self._log(f"Identity: {identity.node_id} | OQS: {provider}")
            self._log("Enrolling...")
            self._client.enroll()
            self._log("Enrollment complete")

            self._log("Initiating Iron-Clad handshake...")
            session = self._client.handshake()
            self.root.after(0, lambda: self.session_text.set(
                f"{session.session_id[:12]}... ({session.selected_bundle})"))
            self._log(f"Session: {session.session_id[:16]}... Bundle: {session.selected_bundle}")

            self._connected = True
            self.root.after(0, lambda: self.status_text.set("Connected"))
            self.root.after(0, lambda: self.btn_disconnect.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.btn_query.config(state=tk.NORMAL))
            self._log("Ready — you can now send queries")

            threading.Thread(target=self._heartbeat_loop, daemon=True).start()

        except Exception as e:
            self._log(f"Connection failed: {e}")
            self.root.after(0, lambda: self.status_text.set("Failed"))
            self.root.after(0, lambda: self.btn_connect.config(state=tk.NORMAL))

    def _heartbeat_loop(self) -> None:
        while self._connected and self._client:
            try:
                self._client.heartbeat()
                self._client.refresh_if_needed()
            except Exception:
                self._log("Heartbeat error, retrying...")
            time.sleep(30)

    def _disconnect(self) -> None:
        self._connected = False
        self._client = None
        self.status_text.set("Disconnected")
        self.node_id_text.set("—")
        self.overlay_text.set("—")
        self.session_text.set("—")
        self.oqs_text.set("—")
        self.btn_connect.config(state=tk.NORMAL)
        self.btn_disconnect.config(state=tk.DISABLED)
        self.btn_query.config(state=tk.DISABLED)
        self._log("Disconnected")

    def _send_query(self) -> None:
        q = self.query_var.get().strip()
        if not q:
            return
        self.btn_query.config(state=tk.DISABLED)
        domain = self.domain_var.get()
        self._log(f"Query: {q} (domain={domain})")
        threading.Thread(target=self._do_query, args=(q, domain), daemon=True).start()

    def _do_query(self, q: str, domain: str) -> None:
        try:
            result = self._client.send_query(q, domain=domain)
            answer = result.get("result", {}).get("answer", str(result))
            mode = result.get("mode", "?")
            conf = result.get("confidence", 0)
            self._log(f"[{mode} conf={conf:.2f}] {answer[:200]}")
        except Exception as e:
            self._log(f"Query error: {e}")
        finally:
            self.root.after(0, lambda: self.btn_query.config(state=tk.NORMAL))

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app = NRSIPApp()
    app.run()
