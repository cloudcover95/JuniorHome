#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Live In-House Connectivity Bridge for the JuniorHome UI Pipeline (127.0.0.1 & stdio MCP only, ZERO JS).

Bridges JuniorHome UI surfaces to live local in-house endpoints (`goldend`, `JuniorLand`,
`JuniorSea`, `web3node`) over explicit loopback HTTP (`127.0.0.1`) or JSON-RPC 2.0 stdio MCP.
Reports real latency, tool counts, close hashes, and honest `unreachable`/`degraded` errors
(never fabricates healthy state when a local endpoint is down).

Execution layer: pure user-space (`127.0.0.1` loopback / local stdio IPC only).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROTOCOL_ID = "goldend-osai-omega/1"
EXECUTION_LAYER = "user-space"
BIND_HOST = "127.0.0.1"
RATE = 0.05
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
GENESIS_CLOSE = "0" * 16
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "live_connectivity.json"


def assert_loopback_host(host: str) -> str:
    h = (host or "").strip().lower()
    if h not in LOOPBACK_HOSTS:
        raise ValueError(f"loopback_veto: non-loopback host rejected: {host!r}")
    return h


def canonical_close(prev: str, payload_hex: str, note: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(payload_hex.encode("utf-8"))
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def load_connectivity_config(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = path or DEFAULT_CONFIG_PATH
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert_loopback_host(str(data.get("bind_host", "")))
    if data.get("protocol") != PROTOCOL_ID:
        raise ValueError(f"protocol_veto: expected {PROTOCOL_ID}, got {data.get('protocol')!r}")
    for svc in data.get("services", []):
        if svc.get("transport") == "http_loopback":
            assert_loopback_host(str(svc.get("host", "")))
    return data


def probe_http_endpoint(
    name: str,
    host: str,
    port: int,
    path: str = "/",
    timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Probe a local loopback HTTP endpoint and return honest status + latency."""
    try:
        safe_host = assert_loopback_host(host)
    except ValueError as exc:
        return {
            "name": name,
            "transport": "http_loopback",
            "status": "vetoed",
            "ok": False,
            "error_kind": "loopback_veto",
            "error_detail": str(exc),
            "latency_ms": 0.0,
            "execution_layer": EXECUTION_LAYER,
        }

    t0 = time.perf_counter()
    conn: Optional[http.client.HTTPConnection] = None
    try:
        conn = http.client.HTTPConnection(safe_host, int(port), timeout=float(timeout_s))
        conn.request("GET", path, headers={"Host": f"{safe_host}:{int(port)}", "Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read(65536)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        body_json: Optional[Dict[str, Any]] = None
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(parsed, dict):
                body_json = parsed
        except json.JSONDecodeError:
            body_json = None

        if 200 <= resp.status < 300:
            return {
                "name": name,
                "transport": "http_loopback",
                "endpoint": f"http://{safe_host}:{int(port)}{path}",
                "status": "online",
                "ok": True,
                "http_status": resp.status,
                "latency_ms": latency_ms,
                "remote_close": body_json.get("close") if body_json else None,
                "remote_protocol": body_json.get("protocol") if body_json else None,
                "payload_keys": sorted(body_json.keys())[:12] if body_json else [],
                "execution_layer": EXECUTION_LAYER,
            }
        return {
            "name": name,
            "transport": "http_loopback",
            "endpoint": f"http://{safe_host}:{int(port)}{path}",
            "status": "degraded",
            "ok": False,
            "http_status": resp.status,
            "latency_ms": latency_ms,
            "error_kind": "http_error",
            "error_detail": f"HTTP {resp.status} {resp.reason}",
            "execution_layer": EXECUTION_LAYER,
        }
    except OSError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "name": name,
            "transport": "http_loopback",
            "endpoint": f"http://{safe_host}:{int(port)}{path}",
            "status": "unreachable",
            "ok": False,
            "latency_ms": latency_ms,
            "error_kind": type(exc).__name__,
            "error_detail": str(exc),
            "execution_layer": EXECUTION_LAYER,
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def probe_mcp_stdio_endpoint(
    name: str,
    command: Sequence[str],
    timeout_s: float = 3.0,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Probe a local JSON-RPC 2.0 stdio MCP server via initialize + tools/list."""
    if not command:
        return {
            "name": name,
            "transport": "mcp_stdio",
            "status": "unreachable",
            "ok": False,
            "error_kind": "empty_command",
            "error_detail": "No command configured",
            "latency_ms": 0.0,
            "execution_layer": EXECUTION_LAYER,
        }

    req_lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
    ]
    stdin_blob = ("\n".join(req_lines) + "\n").encode("utf-8")
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(command),
            input=stdin_blob,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=float(timeout_s),
            env=env,
            check=False,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    except (OSError, subprocess.TimeoutExpired) as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "name": name,
            "transport": "mcp_stdio",
            "status": "unreachable",
            "ok": False,
            "latency_ms": latency_ms,
            "error_kind": type(exc).__name__,
            "error_detail": str(exc),
            "execution_layer": EXECUTION_LAYER,
        }

    responses: List[Dict[str, Any]] = []
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and obj.get("jsonrpc") == "2.0":
                responses.append(obj)
        except json.JSONDecodeError:
            continue

    by_id = {r.get("id"): r for r in responses}
    init_res = by_id.get(1, {}).get("result") if isinstance(by_id.get(1), dict) else None
    tools_res = by_id.get(2, {}).get("result") if isinstance(by_id.get(2), dict) else None
    tools = tools_res.get("tools", []) if isinstance(tools_res, dict) else []

    if proc.returncode == 0 and isinstance(init_res, dict) and isinstance(tools, list):
        return {
            "name": name,
            "transport": "mcp_stdio",
            "status": "online",
            "ok": True,
            "latency_ms": latency_ms,
            "tools_count": len(tools),
            "tool_names": [str(t.get("name", "")) for t in tools if isinstance(t, dict)][:12],
            "execution_layer": EXECUTION_LAYER,
        }

    err_text = proc.stderr.decode("utf-8", errors="replace").strip()[:240]
    return {
        "name": name,
        "transport": "mcp_stdio",
        "status": "degraded" if responses else "unreachable",
        "ok": False,
        "exit_code": proc.returncode,
        "latency_ms": latency_ms,
        "error_kind": "mcp_handshake_failed",
        "error_detail": err_text or f"exit={proc.returncode}, responses={len(responses)}",
        "execution_layer": EXECUTION_LAYER,
    }


class LiveConnectivityBridge:
    """Aggregates live loopback HTTP & stdio MCP endpoint health for JuniorHome UI surfaces."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, extra_env: Optional[Dict[str, str]] = None) -> None:
        self.config = config if config is not None else load_connectivity_config()
        assert_loopback_host(str(self.config.get("bind_host", BIND_HOST)))
        self.extra_env = extra_env or {}

    def collect_snapshot(self) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []
        for svc in self.config.get("services", []):
            name = str(svc.get("name", "unknown"))
            transport = str(svc.get("transport", ""))
            timeout_s = float(svc.get("timeout_s", 2.0))
            if transport == "http_loopback":
                res = probe_http_endpoint(
                    name=name,
                    host=str(svc.get("host", BIND_HOST)),
                    port=int(svc.get("port", 8765)),
                    path=str(svc.get("path", "/")),
                    timeout_s=timeout_s,
                )
            elif transport == "mcp_stdio":
                res = probe_mcp_stdio_endpoint(
                    name=name,
                    command=svc.get("command", []),
                    timeout_s=timeout_s,
                    extra_env=self.extra_env,
                )
            else:
                res = {
                    "name": name,
                    "transport": transport,
                    "status": "vetoed",
                    "ok": False,
                    "error_kind": "unsupported_transport",
                    "error_detail": f"Unsupported transport: {transport!r}",
                    "latency_ms": 0.0,
                    "execution_layer": EXECUTION_LAYER,
                }
            res["required"] = bool(svc.get("required", False))
            results.append(res)

        online_count = sum(1 for r in results if r["ok"])
        req_ok = all(r["ok"] for r in results if r.get("required"))
        if online_count == len(results) and results:
            overall = "online"
        elif online_count > 0:
            overall = "degraded"
        else:
            overall = "offline"

        summary_key = [(r["name"], r["status"], bool(r["ok"])) for r in results]
        digest = hashlib.sha256(json.dumps(summary_key, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
        note = f"ui_live_bridge overall={overall} online={online_count}/{len(results)} bind={BIND_HOST} rate={RATE}"
        close = canonical_close(GENESIS_CLOSE, digest, note)
        return {
            "protocol": PROTOCOL_ID,
            "execution_layer": EXECUTION_LAYER,
            "bind_host": BIND_HOST,
            "rate": RATE,
            "mint": False,
            "socket": False,
            "model_pull": False,
            "overall_state": overall,
            "required_services_ok": req_ok,
            "online_count": online_count,
            "total_services": len(results),
            "services": results,
            "close": close,
        }


def render_no_js_html(snapshot: Dict[str, Any]) -> str:
    """Render a server-side plain HTML + CSS connectivity dashboard with ZERO JavaScript."""
    rows: List[str] = []
    for svc in snapshot.get("services", []):
        st = html.escape(str(svc.get("status", "unknown")))
        nm = html.escape(str(svc.get("name", "")))
        tr = html.escape(str(svc.get("transport", "")))
        lat = html.escape(str(svc.get("latency_ms", 0.0)))
        err = html.escape(str(svc.get("error_detail", "-")))
        rows.append(f"<tr><td>{nm}</td><td>{tr}</td><td>{st}</td><td>{lat} ms</td><td>{err}</td></tr>")
    overall = html.escape(str(snapshot.get("overall_state", "offline")))
    close = html.escape(str(snapshot.get("close", "")))
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>JuniorHome Live Connectivity (No-JS)</title>"
        "<style>body{font-family:monospace;background:#111;color:#eee;padding:1.5rem;}table{border-collapse:collapse;width:100%;}"
        "th,td{border:1px solid #333;padding:0.5rem;text-align:left;}</style></head><body>"
        f"<h1>JuniorHome Live Connectivity</h1><p>State: <b>{overall}</b> | Layer: {EXECUTION_LAYER} | Bind: {BIND_HOST} | Close: <code>{close}</code></p>"
        "<table><thead><tr><th>Service</th><th>Transport</th><th>Status</th><th>Latency</th><th>Detail</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></body></html>"
    )


def create_live_bridge_server(bridge: LiveConnectivityBridge, host: str = BIND_HOST, port: int = 0) -> ThreadingHTTPServer:
    safe_host = assert_loopback_host(host)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/api/connectivity/live":
                snap = bridge.collect_snapshot()
                self._send(200, json.dumps(snap, indent=2).encode("utf-8"), "application/json; charset=utf-8")
            elif self.path == "/api/connectivity/config":
                self._send(200, json.dumps(bridge.config, indent=2).encode("utf-8"), "application/json; charset=utf-8")
            elif self.path in ("/", "/index.html"):
                snap = bridge.collect_snapshot()
                self._send(200, render_no_js_html(snap).encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, json.dumps({"error": "not_found"}).encode("utf-8"), "application/json; charset=utf-8")

    return ThreadingHTTPServer((safe_host, int(port)), _Handler)


def _selftest() -> int:
    # Start an ephemeral loopback HTTP backend + verify online, unreachable, and stdio MCP paths
    class _MockBackend(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            payload = json.dumps({"ok": True, "protocol": PROTOCOL_ID, "close": "a1b2c3d4e5f60718"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    backend = ThreadingHTTPServer((BIND_HOST, 0), _MockBackend)
    bport = backend.server_address[1]
    t_back = threading.Thread(target=backend.serve_forever, daemon=True)
    t_back.start()
    try:
        mcp_inline = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "  req = json.loads(line)\n"
            "  if req.get('method') == 'initialize':\n"
            "    print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'serverInfo':{'name':'selftest'}}}))\n"
            "  elif req.get('method') == 'tools/list':\n"
            "    print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'tools':[{'name':'ping'}]}}))\n"
        )
        cfg = {
            "protocol": PROTOCOL_ID,
            "bind_host": BIND_HOST,
            "services": [
                {"name": "web3node_live", "transport": "http_loopback", "host": BIND_HOST, "port": bport, "path": "/api/mce/status", "required": True},
                {"name": "goldend_mcp", "transport": "mcp_stdio", "command": [sys.executable, "-c", mcp_inline], "required": True},
                {"name": "offline_peer", "transport": "http_loopback", "host": BIND_HOST, "port": 1, "path": "/", "timeout_s": 0.5, "required": False},
            ],
        }
        bridge = LiveConnectivityBridge(config=cfg)
        snap = bridge.collect_snapshot()
        by_name = {s["name"]: s for s in snap["services"]}
        ok = (
            snap["overall_state"] == "degraded"
            and snap["required_services_ok"] is True
            and by_name["web3node_live"]["status"] == "online"
            and by_name["goldend_mcp"]["status"] == "online"
            and by_name["offline_peer"]["status"] == "unreachable"
            and "<script" not in render_no_js_html(snap).lower()
        )
        print(json.dumps({"ok": ok, "overall_state": snap["overall_state"], "online": f"{snap['online_count']}/{snap['total_services']}", "close": snap["close"]}, indent=2))
        return 0 if ok else 1
    finally:
        backend.shutdown()
        backend.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="JuniorHome UI Live Connectivity Bridge (127.0.0.1, No-JS)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8769)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(_selftest())
    if args.serve:
        srv = create_live_bridge_server(LiveConnectivityBridge(), host=BIND_HOST, port=args.port)
        print(f"JuniorHome Live Connectivity Bridge listening on http://{BIND_HOST}:{args.port} (user-space, no-JS)")
        srv.serve_forever()
