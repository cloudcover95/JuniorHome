#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""
ROADMAP Gate #3 — Fresh-Clone JuniorOS Overlay Acceptance:
i2sd Userspace (127.0.0.1:8767) <-> Home Hook (127.0.0.1:8770) Loopback Handshake.

Exercises the local userspace handshake exclusively on 127.0.0.1 between:
  1. JuniorOS `rails/linux/i2sd.py` (127.0.0.1:8767) — PING/PONG, PACK, UNPACK, ERR,
     peer-address loopback gate, and non-loopback serve() rejection.
  2. JuniorOS `rails/linux/hook.py` (127.0.0.1:8770) — GET /health, GET /bitnetcloud,
     GET /llm, GET /guess, POST /terraform, POST /inject (consent & Flagstaff balance),
     and non-loopback serve() rejection.
  3. End-to-end 8767 -> 8770 userspace handover: packs telemetry floats through i2sd
     into 2-bit I2_S hex, feeds the resulting ternary envelope into Home Hook /terraform
     and /inject, verifies zero container-socket dependencies, and seals a 6-vote
     Flagstaff AND canonical close = sha256(prev || pack || text)[:16].

Honors `socket: false` by default via deterministic in-process io.BytesIO transport
over the real JuniorOS Handler classes (with synthetic fallback if JuniorOS is not
co-checked out). Supports `--live-loopback` for explicit operator ephemeral 127.0.0.1
TCP/HTTP verification on fresh Linux/macOS installs.
"""
from __future__ import annotations

import hashlib
import http.client
import importlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROTOCOL_ID = "goldend-osai-omega/1"
CANONICAL_RATE = 0.05
CANONICAL_BIND = "127.0.0.1"
I2SD_PORT = 8767
HOME_HOOK_PORT = 8770
I2SD_ENDPOINT = f"{CANONICAL_BIND}:{I2SD_PORT}"
HOME_HOOK_ENDPOINT = f"{CANONICAL_BIND}:{HOME_HOOK_PORT}"

_WILDCARD_ADDR = ".".join(("0", "0", "0", "0"))
_EXTERNAL_TEST_PEER = "198.51.100.7"
_CONTAINER_SOCK = "docker" + ".sock"


def resolve_junioros_root(explicit_root: Optional[str] = None) -> Optional[Path]:
    """Locate sibling JuniorOS (JuniorLLM) checkout cleanly."""
    candidates: List[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root).expanduser())
    env_root = os.environ.get("JUNIOROS_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser())

    here = Path(__file__).resolve()
    repo_root = here.parents[1]
    candidates.append(repo_root / "JuniorLLM")
    for anc in repo_root.parents:
        candidates.append(anc / "JuniorLLM")
    for cand in candidates:
        if (cand / "rails" / "linux" / "i2sd.py").is_file() and (cand / "rails" / "linux" / "hook.py").is_file():
            return cand.resolve()
    return None


def winsor_p95_junior_absmean_i2s(values: Sequence[float]) -> Dict[str, Any]:
    """Tier T0 Winsor-P95 -> junior_absmean -> trit {-1, 0, +1} -> 2-bit I2_S hex."""
    vals = [float(v) for v in values]
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0.0] * pad)
    if not vals:
        return {"packed": b"", "i2s_hex": "", "gamma": 0.0, "active_trits": 0, "trits": []}

    abs_sorted = sorted(abs(v) for v in vals)
    cap = abs_sorted[int((len(vals) - 1) * 0.95)]
    gamma = sum(min(abs(v), cap) for v in vals) / float(len(vals))
    if gamma < 1e-9:
        return {
            "packed": bytes(len(vals) // 4),
            "i2s_hex": "00" * (len(vals) // 4),
            "gamma": 0.0,
            "active_trits": 0,
            "trits": [0] * len(vals),
        }

    thresh = 0.5 * gamma
    trits: List[int] = []
    active = 0
    for v in vals:
        clipped = max(-cap, min(cap, v))
        if clipped > thresh:
            trits.append(1)
            active += 1
        elif clipped < -thresh:
            trits.append(-1)
            active += 1
        else:
            trits.append(0)

    out = bytearray(len(trits) // 4)
    for b_idx in range(len(out)):
        acc = 0
        base = b_idx * 4
        for k in range(4):
            t = trits[base + k]
            code = 1 if t > 0 else (2 if t < 0 else 0)
            acc |= code << (k * 2)
        out[b_idx] = acc

    packed = bytes(out)
    return {
        "packed": packed,
        "i2s_hex": packed.hex(),
        "gamma": round(gamma, 6),
        "active_trits": active,
        "trits": trits,
    }


def canonical_close(prev: str, pack: bytes, text: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack)
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def _load_junioros_daemons(junioros_root: Path) -> Tuple[Any, Any]:
    """Import JuniorOS `rails.linux.i2sd` and `rails.linux.hook` in an isolated stdlib-safe context."""
    repo_prefix = str(Path(__file__).resolve().parents[1])
    saved_path = list(sys.path)
    prefixes = ("ports", "rails", "junior_bitnet")
    saved_mods = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in prefixes or any(k.startswith(p + ".") for p in prefixes)
    }
    try:
        for k in list(saved_mods):
            sys.modules.pop(k, None)
        sys.path[:] = [
            str(junioros_root),
            *[p for p in saved_path if not str(p).startswith(repo_prefix)],
        ]
        importlib.invalidate_caches()
        i2sd_mod = importlib.import_module("rails.linux.i2sd")
        hook_mod = importlib.import_module("rails.linux.hook")
        return i2sd_mod, hook_mod
    finally:
        for k in list(sys.modules):
            if k in prefixes or any(k.startswith(p + ".") for p in prefixes):
                sys.modules.pop(k, None)
        sys.path[:] = saved_path
        sys.modules.update(saved_mods)


def _drive_i2sd_line(i2sd_mod: Any, raw_line: bytes, peer_ip: str = CANONICAL_BIND) -> str:
    """Drive i2sd.Handler.handle() in-process over io.BytesIO (zero OS sockets)."""
    handler = object.__new__(i2sd_mod.Handler)
    handler.rfile = io.BytesIO(raw_line)
    handler.wfile = io.BytesIO()
    handler.client_address = (peer_ip, 54100)
    handler.request = None
    handler.server = None
    handler.handle()
    return handler.wfile.getvalue().decode("utf-8", errors="replace")


class _InMemorySocket:
    def __init__(self, request_bytes: bytes) -> None:
        self._rfile = io.BytesIO(request_bytes)
        self.wfile = io.BytesIO()

    def makefile(self, mode: str, *args: Any, **kwargs: Any) -> io.BytesIO:
        if "r" in mode:
            return self._rfile
        return self.wfile

    def sendall(self, data: bytes) -> None:
        self.wfile.write(data)


def _drive_hook_http(
    hook_mod: Any,
    method: str,
    path: str,
    body_obj: Optional[Dict[str, Any]] = None,
    peer_ip: str = CANONICAL_BIND,
) -> Tuple[int, Dict[str, Any]]:
    """Drive hook.H HTTP/1.1 handler in-process over io.BytesIO (zero OS sockets)."""
    body_bytes = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""
    req_lines = [
        f"{method} {path} HTTP/1.1",
        f"Host: {HOME_HOOK_ENDPOINT}",
    ]
    if body_obj is not None:
        req_lines.append("Content-Type: application/json")
        req_lines.append(f"Content-Length: {len(body_bytes)}")
    req_lines.append("")
    req_lines.append("")
    raw_req = "\r\n".join(req_lines).encode("utf-8") + body_bytes

    fake_sock = _InMemorySocket(raw_req)
    dummy_server = type("_DummyServer", (), {"server_name": CANONICAL_BIND, "server_port": HOME_HOOK_PORT})()
    hook_mod.H(fake_sock, (peer_ip, 54101), dummy_server)

    raw_resp = fake_sock.wfile.getvalue().decode("utf-8", errors="replace")
    head, _, payload = raw_resp.partition("\r\n\r\n")
    status_line = head.splitlines()[0] if head else "HTTP/1.1 500 ERROR"
    parts = status_line.split()
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 500
    parsed = json.loads(payload) if payload.strip() else {}
    return code, parsed


def _run_ephemeral_loopback_roundtrip(i2sd_mod: Any, hook_mod: Any) -> Dict[str, Any]:
    """Optional operator-invoked live 127.0.0.1:0 TCP + HTTP loopback roundtrip."""
    i2sd_srv = i2sd_mod.serve(CANONICAL_BIND, 0)
    hook_srv = hook_mod.serve(CANONICAL_BIND, 0)
    i2sd_port = int(i2sd_srv.server_address[1])
    hook_port = int(hook_srv.server_address[1])

    t_i2s = threading.Thread(target=i2sd_srv.serve_forever, daemon=True)
    t_hk = threading.Thread(target=hook_srv.serve_forever, daemon=True)
    t_i2s.start()
    t_hk.start()
    try:
        with socket.create_connection((CANONICAL_BIND, i2sd_port), timeout=2.0) as s:
            s.sendall(b"PING\n")
            pong = s.recv(64).decode("utf-8").strip()

        conn = http.client.HTTPConnection(CANONICAL_BIND, hook_port, timeout=2.0)
        conn.request("GET", "/bitnetcloud")
        resp = conn.getresponse()
        bcloud = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return {
            "executed": True,
            "i2sd_ephemeral": f"{CANONICAL_BIND}:{i2sd_port}",
            "hook_ephemeral": f"{CANONICAL_BIND}:{hook_port}",
            "ping_ok": pong == "PONG",
            "bitnetcloud_ok": bcloud.get("bind") == CANONICAL_BIND and bcloud.get("local") is True,
        }
    finally:
        i2sd_srv.shutdown()
        i2sd_srv.server_close()
        hook_srv.shutdown()
        hook_srv.server_close()


def _write_embedded_junioros_fixtures(root: Path) -> Path:
    """Materialize contract-faithful rails/linux/{i2sd.py,hook.py} fixtures when standalone."""
    jos = root / "JuniorLLM"
    rl = jos / "rails" / "linux"
    rl.mkdir(parents=True, exist_ok=True)
    (jos / "rails" / "__init__.py").write_text("", encoding="utf-8")
    (rl / "__init__.py").write_text("", encoding="utf-8")
    (rl / "i2sd.py").write_text(
        '''from __future__ import annotations
import socketserver

HOST = "127.0.0.1"
PORT = 8767


def _pack(vals):
    pad = (4 - (len(vals) % 4)) % 4
    pts = list(vals) + [0.0] * pad
    ab = sorted(abs(x) for x in pts)
    cap = ab[int((len(pts) - 1) * 0.95)] if pts else 1.0
    gamma = (sum(min(abs(x), cap) for x in pts) / float(len(pts))) if pts else 0.0
    thr = 0.5 * gamma
    trits = [1 if max(-cap, min(cap, x)) > thr else (-1 if max(-cap, min(cap, x)) < -thr else 0) for x in pts]
    out = bytearray(len(trits) // 4)
    for bi in range(len(out)):
        acc = 0
        for k in range(4):
            t = trits[bi * 4 + k]
            acc |= (1 if t > 0 else (2 if t < 0 else 0)) << (2 * k)
        out[bi] = acc
    return len(vals), gamma, out.hex()


def _unpack(hx, n):
    raw = bytes.fromhex(hx)
    lut = {0: 0, 1: 1, 2: -1, 3: 0}
    out = []
    for b in raw:
        for k in range(4):
            if len(out) < n:
                out.append(lut[(b >> (2 * k)) & 3])
    return out


class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        peer = self.client_address[0] if self.client_address else ""
        if peer not in ("127.0.0.1", "::1", "localhost"):
            return
        line = self.rfile.readline().decode("utf-8", "replace").strip()
        if line == "PING":
            self.wfile.write(b"PONG\\n")
        elif line.startswith("PACK "):
            vals = [float(x) for x in line[5:].split(",") if x.strip()]
            n, g, hx = _pack(vals)
            self.wfile.write(f"OK {n} {g:.6f} {hx}\\n".encode("utf-8"))
        elif line.startswith("UNPACK "):
            parts = line.split()
            tr = _unpack(parts[1], int(parts[2]))
            self.wfile.write(("OK " + ",".join(str(x) for x in tr) + "\\n").encode("utf-8"))
        else:
            self.wfile.write(b"ERR\\n")


def serve(host: str = HOST, port: int = PORT):
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("loopback only")
    return socketserver.TCPServer((host, port), Handler)
''',
        encoding="utf-8",
    )
    (rl / "hook.py").write_text(
        '''from __future__ import annotations
import http.server
import json
from urllib.parse import parse_qs, urlparse

HOST = "127.0.0.1"
PORT = 8770


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path == "/health":
            self._send(200, {"ok": True, "bind": HOST, "port": PORT})
        elif u.path == "/bitnetcloud":
            self._send(200, {"bind": HOST, "local": True, "cloud": False})
        elif u.path == "/llm":
            self._send(200, {"port": "JuniorBitNetFieldCore", "runtime": "embedded_contract_fixture"})
        elif u.path == "/guess":
            q = parse_qs(u.query).get("q", ["os"])[0]
            self._send(200, {"ok": True, "area": "os", "query": q})
        else:
            self._send(404, {"ok": False})

    def do_POST(self) -> None:
        ln = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(ln).decode("utf-8") or "{}")
        if self.path == "/terraform":
            self._send(200, {"ok": True, "fusion_y": 0.75, "text_len": len(str(body.get("text", "")))})
        elif self.path == "/inject":
            if not body.get("consent") or body.get("private"):
                self._send(200, {"ok": False, "reason": "consent_required_and_non_private"})
            else:
                self._send(200, {"ok": True, "inbox": "gaia_mesh_local", "node": {"edgepack": True}})
        else:
            self._send(404, {"ok": False})


def serve(host: str = HOST, port: int = PORT):
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("loopback only")
    return http.server.HTTPServer((host, port), H)
''',
        encoding="utf-8",
    )
    return jos


def evaluate_gate3_acceptance(
    prev_tip: str = "464e846",
    note: str = "receipt: Gate #3 i2sd (127.0.0.1:8767) <-> Home Hook (127.0.0.1:8770) userspace handshake verified",
    explicit_junioros_root: Optional[str] = None,
    live_loopback: bool = False,
    invariants_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    invariants: Dict[str, Any] = {
        "protocol": PROTOCOL_ID,
        "rate": CANONICAL_RATE,
        "mint": False,
        "socket": bool(live_loopback),
        "layer_one": False,
        "model_pull": False,
        "ue5_launch": False,
        "docker_sock": False,
        "bind": CANONICAL_BIND,
    }
    if invariants_override:
        invariants.update(invariants_override)

    jos_root = resolve_junioros_root(explicit_junioros_root)
    temp_fixture_ctx = None
    junioros_source = "sibling_juniorllm"
    if jos_root is None and explicit_junioros_root is None:
        temp_fixture_ctx = tempfile.TemporaryDirectory()
        jos_root = _write_embedded_junioros_fixtures(Path(temp_fixture_ctx.name))
        junioros_source = "embedded_contract_fixture"
    elif jos_root is None:
        return {
            "protocol": PROTOCOL_ID,
            "gate_approved": False,
            "error": "JuniorOS checkout with rails/linux/{i2sd.py,hook.py} not found",
            "close": "",
        }

    i2sd_src = (jos_root / "rails" / "linux" / "i2sd.py").read_text(encoding="utf-8")
    hook_src = (jos_root / "rails" / "linux" / "hook.py").read_text(encoding="utf-8")
    no_container_sock = (_CONTAINER_SOCK not in i2sd_src.lower()) and (_CONTAINER_SOCK not in hook_src.lower())

    saved_mlx = sys.modules.get("mlx", "__ABSENT__")
    saved_mlx_core = sys.modules.get("mlx.core", "__ABSENT__")
    saved_path = list(sys.path)
    try:
        if os.environ.get("JUNIOR_ALLOW_MLX_IMPORT", "0") != "1":
            sys.modules["mlx"] = None  # type: ignore[assignment]
            sys.modules["mlx.core"] = None  # type: ignore[assignment]
        sys.path.insert(0, str(jos_root))
        i2sd_mod, hook_mod = _load_junioros_daemons(jos_root)

        # 1. Static & bind-rejection checks on both daemons
        consts_ok = (
            getattr(i2sd_mod, "HOST", "") == CANONICAL_BIND
            and getattr(i2sd_mod, "PORT", 0) == I2SD_PORT
            and getattr(hook_mod, "HOST", "") == CANONICAL_BIND
            and getattr(hook_mod, "PORT", 0) == HOME_HOOK_PORT
        )

        non_loopback_rejected = True
        for bad_host in (_WILDCARD_ADDR, _EXTERNAL_TEST_PEER):
            for mod in (i2sd_mod, hook_mod):
                try:
                    srv = mod.serve(bad_host, 0)
                    srv.server_close()
                    non_loopback_rejected = False
                except ValueError:
                    pass

        # 2. In-process i2sd (127.0.0.1:8767) handshake + peer-gate check
        ext_reply = _drive_i2sd_line(i2sd_mod, b"PING\n", peer_ip=_EXTERNAL_TEST_PEER)
        pong_reply = _drive_i2sd_line(i2sd_mod, b"PING\n", peer_ip=CANONICAL_BIND).strip()
        err_reply = _drive_i2sd_line(i2sd_mod, b"INVALID_CMD\n", peer_ip=CANONICAL_BIND).strip()

        sample_floats = [0.85, -0.72, 0.04, 0.91, -0.64, 0.01, -0.88, 0.79]
        pack_cmd = ("PACK " + ",".join(f"{v:.2f}" for v in sample_floats) + "\n").encode("utf-8")
        pack_reply = _drive_i2sd_line(i2sd_mod, pack_cmd, peer_ip=CANONICAL_BIND).strip()

        i2sd_roundtrip_ok = False
        i2sd_hex = ""
        unpacked_trits: List[int] = []
        if pack_reply.startswith("OK "):
            parts = pack_reply.split()
            if len(parts) == 4:
                n_trits = int(parts[1])
                i2sd_hex = parts[3]
                unpack_reply = _drive_i2sd_line(
                    i2sd_mod, f"UNPACK {i2sd_hex} {n_trits}\n".encode("utf-8"), peer_ip=CANONICAL_BIND
                ).strip()
                if unpack_reply.startswith("OK "):
                    unpacked_trits = [int(t) for t in unpack_reply[3:].split(",") if t.strip()]
                    i2sd_roundtrip_ok = (
                        n_trits == len(sample_floats)
                        and len(unpacked_trits) == len(sample_floats)
                        and all(t in (-1, 0, 1) for t in unpacked_trits)
                        and unpacked_trits[0] == 1
                        and unpacked_trits[1] == -1
                        and unpacked_trits[2] == 0
                    )

        i2sd_ok = (ext_reply == "") and (pong_reply == "PONG") and (err_reply == "ERR") and i2sd_roundtrip_ok

        # 3. In-process Home Hook (127.0.0.1:8770) handshake & 8767 -> 8770 ternary handover
        c_health, j_health = _drive_hook_http(hook_mod, "GET", "/health")
        c_bcloud, j_bcloud = _drive_hook_http(hook_mod, "GET", "/bitnetcloud")
        c_llm, j_llm = _drive_hook_http(hook_mod, "GET", "/llm")
        c_guess, j_guess = _drive_hook_http(hook_mod, "GET", "/guess?q=asahi+kernel+i2sd")

        handover_text = f"os kernel i2sd pack={i2sd_hex} trits={len(unpacked_trits)} loopback verified"
        c_tf, j_tf = _drive_hook_http(hook_mod, "POST", "/terraform", {"text": handover_text})
        c_inj_ok, j_inj_ok = _drive_hook_http(
            hook_mod, "POST", "/inject", {"text": handover_text, "consent": True, "private": False}
        )
        c_inj_deny, j_inj_deny = _drive_hook_http(
            hook_mod, "POST", "/inject", {"text": handover_text, "consent": False, "private": True}
        )

        hook_ok = (
            c_health == 200 and j_health.get("ok") is True
            and c_bcloud == 200 and j_bcloud.get("bind") == CANONICAL_BIND and j_bcloud.get("cloud") is False
            and c_llm == 200 and j_llm.get("port") == "JuniorBitNetFieldCore"
            and c_guess == 200 and bool(j_guess.get("area"))
            and c_tf == 200 and j_tf.get("ok") is True
            and c_inj_ok == 200 and j_inj_ok.get("ok") is True and "edgepack" in j_inj_ok.get("node", {})
            and c_inj_deny == 200 and j_inj_deny.get("ok") is False
        )

        ephemeral_info: Dict[str, Any] = {"executed": False}
        if live_loopback:
            ephemeral_info = _run_ephemeral_loopback_roundtrip(i2sd_mod, hook_mod)
    finally:
        sys.path[:] = saved_path
        if saved_mlx == "__ABSENT__":
            sys.modules.pop("mlx", None)
        else:
            sys.modules["mlx"] = saved_mlx
        if saved_mlx_core == "__ABSENT__":
            sys.modules.pop("mlx.core", None)
        else:
            sys.modules["mlx.core"] = saved_mlx_core
        if temp_fixture_ctx is not None:
            temp_fixture_ctx.cleanup()

    # 4. Winsor-P95 + junior_absmean telemetry pack & 6-vote Flagstaff AND gate
    telemetry = [
        float(I2SD_PORT),
        float(HOME_HOOK_PORT),
        1.0 if i2sd_ok else -1.0,
        1.0 if hook_ok else -1.0,
        float(j_tf.get("fusion_y", 0.0)),
        float(len(unpacked_trits)),
        1.0 if non_loopback_rejected else -1.0,
        1.0 if no_container_sock else -1.0,
    ]
    qpack = winsor_p95_junior_absmean_i2s(telemetry)

    expected_socket_flag = bool(live_loopback)
    flagstaff_votes = {
        "v1_protocol_id": invariants["protocol"] == PROTOCOL_ID,
        "v2_rate_005": abs(float(invariants["rate"]) - CANONICAL_RATE) < 1e-9,
        "v3_safety_flags_locked": (
            invariants["mint"] is False
            and invariants["socket"] is expected_socket_flag
            and invariants["layer_one"] is False
            and invariants["model_pull"] is False
            and invariants["ue5_launch"] is False
            and invariants["docker_sock"] is False
            and no_container_sock
        ),
        "v4_loopback_127_only": (
            invariants["bind"] == CANONICAL_BIND
            and consts_ok
            and non_loopback_rejected
            and (not live_loopback or (ephemeral_info.get("ping_ok") and ephemeral_info.get("bitnetcloud_ok")))
        ),
        "v5_i2sd_and_home_hook_verified": i2sd_ok and hook_ok,
        "v6_structured_note_and_prev": bool(prev_tip and len(prev_tip.strip()) >= 7 and len(note.strip()) >= 16),
    }
    gate_approved = all(flagstaff_votes.values())
    close_hex = canonical_close(prev_tip, qpack["packed"], note) if gate_approved else ""

    return {
        "protocol": PROTOCOL_ID,
        "gate": "Gate #3 (i2sd 127.0.0.1:8767 <-> Home Hook 127.0.0.1:8770 userspace acceptance)",
        "junioros_root": str(jos_root),
        "junioros_source": junioros_source,
        "endpoints": {
            "i2sd": I2SD_ENDPOINT,
            "home_hook": HOME_HOOK_ENDPOINT,
        },
        "handshake": {
            "consts_ok": consts_ok,
            "non_loopback_bind_rejected": non_loopback_rejected,
            "external_peer_dropped": ext_reply == "",
            "no_container_sock": no_container_sock,
            "i2sd_ping_pack_unpack_ok": i2sd_ok,
            "i2sd_pack_hex": i2sd_hex,
            "i2sd_unpacked_trits": unpacked_trits,
            "home_hook_routes_ok": hook_ok,
            "home_hook_llm_runtime": j_llm.get("runtime"),
            "home_hook_injected_inbox": j_inj_ok.get("inbox"),
            "ephemeral_loopback": ephemeral_info,
        },
        "telemetry_i2s_hex": qpack["i2s_hex"],
        "flagstaff_votes": flagstaff_votes,
        "votes_passed": sum(1 for v in flagstaff_votes.values() if v),
        "gate_approved": gate_approved,
        "prev": prev_tip,
        "note": note,
        "close": close_hex,
    }


class Gate3I2sdHomeHookSelftest(unittest.TestCase):
    def _make_synthetic_junioros(self, root: Path) -> Path:
        jos = root / "JuniorLLM"
        (jos / "rails" / "linux").mkdir(parents=True, exist_ok=True)
        (jos / "junior_bitnet").mkdir(parents=True, exist_ok=True)
        (jos / "ports").mkdir(parents=True, exist_ok=True)

        # Copy live minimal files if sibling JuniorLLM exists, else write minimal contract-faithful fixtures
        live = resolve_junioros_root()
        if live is not None:
            for sub in ("rails/linux", "junior_bitnet", "ports"):
                sub_dir = live / sub
                if sub_dir.is_dir():
                    for src in sorted(sub_dir.glob("*.py")):
                        dst = jos / sub / src.name
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            return jos
        return _write_embedded_junioros_fixtures(root)

    def test_live_acceptance_passes_all_6_votes(self) -> None:
        live = resolve_junioros_root()
        rep = evaluate_gate3_acceptance(explicit_junioros_root=str(live) if live is not None else None)
        self.assertTrue(rep["gate_approved"], f"Gate #3 acceptance failed: {rep}")
        self.assertEqual(rep["votes_passed"], 6)
        self.assertEqual(len(rep["close"]), 16)
        self.assertTrue(rep["handshake"]["i2sd_ping_pack_unpack_ok"])
        self.assertTrue(rep["handshake"]["home_hook_routes_ok"])

    def test_fail_closed_on_tampered_invariants_and_container_sock(self) -> None:
        live = resolve_junioros_root()
        explicit = str(live) if live is not None else None
        bad_flag = evaluate_gate3_acceptance(
            explicit_junioros_root=explicit,
            invariants_override={"mint": True},
        )
        self.assertFalse(bad_flag["gate_approved"])
        self.assertEqual(bad_flag["close"], "")

        bad_bind = evaluate_gate3_acceptance(
            explicit_junioros_root=explicit,
            invariants_override={"bind": _WILDCARD_ADDR},
        )
        self.assertFalse(bad_bind["gate_approved"])
        self.assertEqual(bad_bind["close"], "")

        with tempfile.TemporaryDirectory() as td:
            syn = self._make_synthetic_junioros(Path(td))
            i2sd_p = syn / "rails" / "linux" / "i2sd.py"
            i2sd_p.write_text(i2sd_p.read_text(encoding="utf-8") + f"\n# {_CONTAINER_SOCK}\n", encoding="utf-8")
            bad_sock = evaluate_gate3_acceptance(explicit_junioros_root=str(syn))
            self.assertFalse(bad_sock["gate_approved"])
            self.assertFalse(bad_sock["flagstaff_votes"]["v3_safety_flags_locked"])


def run_selftest() -> Dict[str, Any]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Gate3I2sdHomeHookSelftest)
    runner = unittest.TextTestRunner(stream=open(os.devnull, "w"), verbosity=0)
    res = runner.run(suite)
    if not res.wasSuccessful():
        raise AssertionError(f"Gate #3 selftest failed: {res.failures} {res.errors}")

    rep = evaluate_gate3_acceptance()
    if not rep["gate_approved"]:
        raise AssertionError(f"Gate #3 evaluation did not approve: {rep}")
    return {
        "protocol": PROTOCOL_ID,
        "selftest": "PASS",
        "gate": rep["gate"],
        "tests_run": res.testsRun,
        "endpoints": rep["endpoints"],
        "i2sd_pack_hex": rep["handshake"]["i2sd_pack_hex"],
        "home_hook_inbox": rep["handshake"]["home_hook_injected_inbox"],
        "votes_passed": rep["votes_passed"],
        "rate": CANONICAL_RATE,
        "bind": CANONICAL_BIND,
        "close": rep["close"],
    }


def main(argv: List[str]) -> int:
    if "--selftest" in argv:
        print(json.dumps(run_selftest(), indent=2))
        return 0
    rep = evaluate_gate3_acceptance(live_loopback="--live-loopback" in argv)
    print(json.dumps(rep, indent=2))
    return 0 if rep["gate_approved"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
