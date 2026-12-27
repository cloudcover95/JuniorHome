#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""i2sd userspace daemon — ROADMAP #3: 127.0.0.1:8767, no container socket.

Real loopback HTTP service for canonical I2_S trit packing. Until now the
8767 surface was handshake seals only (nothing listened) and those seals
pack MSB-first, which disagrees with the canonical gaia encoding in
brain/gaia_bus.py (LSB-first, 0->0, +1->1, -1->2; [0,1,-1,0] -> 0x24).
This daemon packs canonical gaia and also returns the Microsoft BitNet
export encoding (-1->0, 0->1, +1->2) side by side, labelled, so the
parity decision stays explicit and nothing flips silently.

Endpoints (all under /api/ so kernel.ui.loopback_guard fetch-site rules
apply): GET /api/i2sd/health, GET /api/i2sd/status,
POST /api/i2sd/pack {"trits": [-1,0,1,...]},
POST /api/i2sd/unpack {"hex": "24", "n": 4, "mode": "gaia"|"ms"}.

Invariants: binds 127.0.0.1 only (any other host refused at startup),
Host/Origin/Sec-Fetch-Site/Content-Type/body-cap enforced by
kernel.ui.loopback_guard, Goldend flags all false, rate 0.05, no fetch,
no model pull, no mint, no UE5. Stdlib only.
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import FLAGS, PROTOCOL, RATE, canonical_close, pack_i2s_hex  # noqa: E402
from kernel.ui.loopback_guard import evaluate_request, security_headers  # noqa: E402

BIND_HOST = "127.0.0.1"
DEFAULT_PORT = 8767
MAX_TRITS = 65536
# gaia canonical (gaia_bus): 0->0, +1->1, -1->2.  ms export: -1->0, 0->1, +1->2.
# Code 3 is reserved in both and rejected on unpack.
_ENC = {"gaia": {0: 0, 1: 1, -1: 2}, "ms": {-1: 0, 0: 1, 1: 2}}
_DEC = {mode: {code: trit for trit, code in enc.items()} for mode, enc in _ENC.items()}


def _validate_trits(raw: Any) -> List[int]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("trits must be a non-empty list")
    if len(raw) > MAX_TRITS:
        raise ValueError(f"trits exceeds cap {MAX_TRITS}")
    for t in raw:
        if isinstance(t, bool) or not isinstance(t, int) or t not in (-1, 0, 1):
            raise ValueError("each trit must be an integer in {-1, 0, 1}")
    return list(raw)


def pack_trits(trits: List[int], mode: str) -> str:
    """LSB-first 4 trits/byte in the named encoding (gaia matches gaia_bus)."""
    if mode == "gaia":
        return pack_i2s_hex(trits)
    enc = _ENC[mode]
    out = bytearray((len(trits) + 3) // 4)
    for i, t in enumerate(trits):
        out[i >> 2] |= enc[t] << (2 * (i & 3))
    # Zero-trit padding must carry the mode's zero code, not raw 0 bits.
    for i in range(len(trits), len(out) * 4):
        out[i >> 2] |= enc[0] << (2 * (i & 3))
    return bytes(out).hex()


def unpack_hex(hex_str: Any, n: Any, mode: Any) -> List[int]:
    if mode not in _ENC:
        raise ValueError("mode must be 'gaia' or 'ms'")
    if not isinstance(hex_str, str) or not hex_str or len(hex_str) % 2:
        raise ValueError("hex must be a non-empty even-length string")
    if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= MAX_TRITS):
        raise ValueError(f"n must be an integer in [1, {MAX_TRITS}]")
    try:
        data = bytes.fromhex(hex_str)
    except ValueError:
        raise ValueError("hex is not valid hexadecimal") from None
    if n > len(data) * 4:
        raise ValueError("n exceeds packed capacity")
    dec = _DEC[mode]
    out: List[int] = []
    for i in range(n):
        code = (data[i >> 2] >> (2 * (i & 3))) & 3
        if code not in dec:
            raise ValueError(f"reserved code 3 at trit {i} in {mode} encoding")
        out.append(dec[code])
    return out


def status_payload(port: int) -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "service": "i2sd",
        "bind": BIND_HOST,
        "port": port,
        "userspace": True,
        "rate": RATE,
        "flags": {k: bool(v) for k, v in FLAGS.items() if k != "svd_removed"},
        "i2s": {
            "gaia": "LSB-first 0->0 +1->1 -1->2 (canonical, gaia_bus)",
            "ms": "LSB-first -1->0 0->1 +1->2 (Microsoft BitNet export)",
            "reserved_code": 3,
        },
        "endpoints": ["/api/i2sd/health", "/api/i2sd/status",
                      "/api/i2sd/pack", "/api/i2sd/unpack"],
    }


def handle(method: str, path: str, body: Any, port: int) -> Tuple[int, Dict[str, Any]]:
    """Pure dispatch (guard applied by the HTTP layer); returns (status, json)."""
    clean = (path or "/").split("?", 1)[0]
    if method == "GET" and clean in ("/api/i2sd/health", "/api/i2sd/status"):
        payload = status_payload(port)
        payload["ok"] = True
        return 200, payload
    if method == "POST" and clean == "/api/i2sd/pack":
        if not isinstance(body, dict) or set(body) != {"trits"}:
            return 400, {"ok": False, "error": "body must be {\"trits\": [...]}"}
        try:
            trits = _validate_trits(body["trits"])
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        gaia_hex = pack_trits(trits, "gaia")
        note = f"receipt: i2sd pack | n={len(trits)} | gaia={gaia_hex} | rate={RATE}"
        return 200, {
            "ok": True, "protocol": PROTOCOL, "rate": RATE, "n": len(trits),
            "gaia_hex": gaia_hex, "ms_hex": pack_trits(trits, "ms"),
            "close": canonical_close("0" * 16, gaia_hex, note), "note": note,
        }
    if method == "POST" and clean == "/api/i2sd/unpack":
        if not isinstance(body, dict) or set(body) != {"hex", "n", "mode"}:
            return 400, {"ok": False, "error": "body must be {\"hex\", \"n\", \"mode\"}"}
        try:
            trits = unpack_hex(body["hex"], body["n"], body["mode"])
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        return 200, {"ok": True, "protocol": PROTOCOL, "rate": RATE,
                     "mode": body["mode"], "n": len(trits), "trits": trits}
    return 404, {"ok": False, "error": "not_found"}


def make_handler(port_box: Dict[str, int]):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep daemon quiet
            pass

        def _reply(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for name, value in security_headers():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)

        def _dispatch(self) -> None:
            verdict = evaluate_request(
                self.command, self.path, dict(self.headers.items()),
                bound_port=port_box["port"])
            if not verdict["allowed"]:
                self._reply(verdict["status"],
                            {"ok": False, "error": verdict["reason"]})
                return
            body = None
            if self.command == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"null")
                except (ValueError, UnicodeDecodeError):
                    self._reply(400, {"ok": False, "error": "invalid_json"})
                    return
            status, payload = handle(self.command, self.path, body, port_box["port"])
            self._reply(status, payload)

        do_GET = _dispatch
        do_HEAD = _dispatch
        do_POST = _dispatch

    return Handler


def serve(host: str = BIND_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    if host != BIND_HOST:
        raise ValueError(f"i2sd binds {BIND_HOST} only, refused host {host!r}")
    port_box = {"port": port}
    server = ThreadingHTTPServer((BIND_HOST, port), make_handler(port_box))
    port_box["port"] = server.server_address[1]
    return server


def run_selftest() -> Dict[str, Any]:
    """Transient-port live check; server shut down before returning."""
    server = serve(port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def call(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection(BIND_HOST, port, timeout=5)
        hdrs = {"Host": f"{BIND_HOST}:{port}"}
        raw = None
        if body is not None:
            raw = json.dumps(body)
            hdrs["Content-Type"] = "application/json"
        hdrs.update(headers or {})
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = json.loads(resp.read() or b"{}")
        conn.close()
        return resp.status, data

    try:
        s_health, health = call("GET", "/api/i2sd/health")
        assert s_health == 200 and health["ok"] and health["port"] == port
        assert health["bind"] == BIND_HOST and not any(health["flags"].values())
        s_pack, packed = call("POST", "/api/i2sd/pack", {"trits": [0, 1, -1, 0]})
        assert s_pack == 200 and packed["gaia_hex"] == "24", packed
        # ms: 0->1, +1->2, -1->0, 0->1  LSB-first = 1 | 2<<2 | 0<<4 | 1<<6 = 0x49
        assert packed["ms_hex"] == "49", packed
        s_un, unpacked = call("POST", "/api/i2sd/unpack",
                              {"hex": "24", "n": 4, "mode": "gaia"})
        assert s_un == 200 and unpacked["trits"] == [0, 1, -1, 0]
        s_bad, _ = call("POST", "/api/i2sd/pack", {"trits": [0, 2]})
        assert s_bad == 400
        s_res, _ = call("POST", "/api/i2sd/unpack",
                        {"hex": "03", "n": 1, "mode": "gaia"})
        assert s_res == 400
        s_rebind, _ = call("GET", "/api/i2sd/health",
                           headers={"Host": f"rebind.attacker.example:{port}"})
        assert s_rebind == 403
        s_origin, _ = call("POST", "/api/i2sd/pack", {"trits": [1]},
                           headers={"Origin": "http://evil.example"})
        assert s_origin == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    return {"ok": True, "protocol": PROTOCOL, "bind": BIND_HOST,
            "transient_port": port, "gaia_hex_0_1_neg1_0": "24",
            "ms_hex_0_1_neg1_0": "49", "rebind_403": True,
            "cross_origin_403": True, "rate": RATE}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="i2sd userspace 127.0.0.1:8767")
    parser.add_argument("--host", default=BIND_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        print(json.dumps(run_selftest(), indent=1))
        return 0
    server = serve(host=args.host, port=args.port)
    print(json.dumps(status_payload(server.server_address[1])))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
