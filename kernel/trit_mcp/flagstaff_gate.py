#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Real 6-vote Flagstaff verifier and C11 I2_S trit_kernel ctypes bridge.

Replaces hardcoded PASS placeholders with genuine 6-vote invariant checks and
on-demand C11 compilation + selftest of kernel/trit_mcp/src/trit_kernel.c in a
temporary directory (never leaves .so artifacts inside the repository tree).
"""
from __future__ import annotations

import ctypes
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PROTOCOL_ID = "goldend-osai-omega/1"
CANONICAL_RATE = 0.05
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

HERE = Path(__file__).resolve().parent


def default_config() -> dict[str, Any]:
    return {
        "protocol": PROTOCOL_ID,
        "rate": CANONICAL_RATE,
        "mint": False,
        "socket": False,
        "model_pull": False,
        "bind": "127.0.0.1",
    }


def evaluate_flagstaff_6vote(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate all 6 canonical Flagstaff invariants. Never hardcodes PASS."""
    cfg = default_config() if config is None else dict(config)

    proto_ok = cfg.get("protocol") == PROTOCOL_ID
    rate_val = cfg.get("rate")
    try:
        rf = float(rate_val)
        rate_ok = (not isinstance(rate_val, bool)) and math.isfinite(rf) and abs(rf - CANONICAL_RATE) < 1e-9
    except (TypeError, ValueError):
        rate_ok = False
    mint_ok = cfg.get("mint") is False
    socket_ok = cfg.get("socket") is False
    pull_ok = cfg.get("model_pull") is False
    bind_val = cfg.get("bind")
    bind_ok = isinstance(bind_val, str) and bind_val.strip() in LOOPBACK_HOSTS

    checks = [
        ("protocol", proto_ok, f"expected {PROTOCOL_ID!r}, got {cfg.get('protocol')!r}"),
        ("rate", rate_ok, f"expected {CANONICAL_RATE}, got {rate_val!r}"),
        ("mint", mint_ok, f"expected False, got {cfg.get('mint')!r}"),
        ("socket", socket_ok, f"expected False, got {cfg.get('socket')!r}"),
        ("model_pull", pull_ok, f"expected False, got {cfg.get('model_pull')!r}"),
        ("bind", bind_ok, f"expected loopback host, got {bind_val!r}"),
    ]
    votes = [ok for _, ok, _ in checks]
    failed = [{"check": n, "reason": m} for n, ok, m in checks if not ok]
    all_ok = all(votes)
    return {
        "protocol": PROTOCOL_ID,
        "rate": CANONICAL_RATE,
        "votes": votes,
        "passed": sum(1 for v in votes if v),
        "total": len(votes),
        "checks": {n: ok for n, ok, _ in checks},
        "failed": failed,
        "status": "PASS" if all_ok else "FAIL",
        "ok": all_ok,
    }


def run_c_trit_selftest(trit_dir: Path | None = None) -> dict[str, Any]:
    """Compile src/trit_kernel.c into a temp shared library and run C11 selftest + parity checks."""
    base = Path(trit_dir) if trit_dir else HERE
    src = base / "src" / "trit_kernel.c"
    inc = base / "include"
    if not src.is_file() or not (inc / "junior_trit.h").is_file():
        return {"ok": False, "status": "FAIL", "error": f"trit_kernel.c or header missing under {base}"}
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return {"ok": False, "status": "FAIL", "error": "no C compiler (cc/gcc/clang) found"}

    with tempfile.TemporaryDirectory(prefix="jh_trit_c_") as td:
        so_path = Path(td) / "libjunior_trit.so"
        cmd = [
            cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter",
            "-fPIC", "-shared", "-D_POSIX_C_SOURCE=200809L",
            f"-I{inc}", str(src), "-o", str(so_path), "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return {"ok": False, "status": "FAIL", "error": f"compile failed: {proc.stderr.strip()}"}

        lib = ctypes.CDLL(str(so_path))
        lib.junior_trit_selftest.restype = ctypes.c_int
        rc = int(lib.junior_trit_selftest())

        # Also verify pack -> unpack and scalar == SWAR == NEON dot parity on 64 trits (16 bytes)
        n = 64
        n_bytes = n // 4
        a_trits = (ctypes.c_int8 * n)(*[(i % 3) - 1 for i in range(n)])
        b_trits = (ctypes.c_int8 * n)(*[((2 * i + 1) % 3) - 1 for i in range(n)])
        a_pack = (ctypes.c_uint8 * n_bytes)()
        b_pack = (ctypes.c_uint8 * n_bytes)()
        a_out = (ctypes.c_int8 * n)()

        lib.junior_i2s_pack(a_trits, n, a_pack)
        lib.junior_i2s_pack(b_trits, n, b_pack)
        lib.junior_i2s_unpack(a_pack, n, a_out)
        roundtrip_ok = list(a_out) == list(a_trits)

        lib.junior_i2s_dot_scalar.restype = ctypes.c_int32
        lib.junior_i2s_dot_swar.restype = ctypes.c_int32
        lib.junior_i2s_dot_neon.restype = ctypes.c_int32
        d_scalar = int(lib.junior_i2s_dot_scalar(a_pack, b_pack, n_bytes))
        d_swar = int(lib.junior_i2s_dot_swar(a_pack, b_pack, n_bytes))
        d_neon = int(lib.junior_i2s_dot_neon(a_pack, b_pack, n_bytes))
        expected = sum(int(a_trits[i]) * int(b_trits[i]) for i in range(n))
        parity_ok = (d_scalar == d_swar == d_neon == expected)

        all_ok = (rc == 0) and roundtrip_ok and parity_ok
        return {
            "ok": all_ok,
            "status": "PASS" if all_ok else "FAIL",
            "selftest_rc": rc,
            "roundtrip_ok": roundtrip_ok,
            "dot_scalar": d_scalar,
            "dot_swar": d_swar,
            "dot_neon": d_neon,
            "dot_expected": expected,
            "parity_ok": parity_ok,
        }


def handle_request(req: dict[str, Any]) -> dict[str, Any]:
    """Handle one JSON-RPC 2.0 request cleanly."""
    req_id = req.get("id", 1)
    method = req.get("method", "")
    params = req.get("params") if isinstance(req.get("params"), dict) else None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": "pong"}
    if method == "flagstaff":
        return {"jsonrpc": "2.0", "id": req_id, "result": evaluate_flagstaff_6vote(params)}
    if method == "trit_selftest":
        return {"jsonrpc": "2.0", "id": req_id, "result": run_c_trit_selftest()}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"method not found: {method}"}}


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        fs = evaluate_flagstaff_6vote()
        ck = run_c_trit_selftest()
        ok = fs["ok"] and ck["ok"]
        print(json.dumps({"status": "PASS" if ok else "FAIL", "flagstaff": fs, "c_kernel": ck}))
        return 0 if ok else 1
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("JSON-RPC request must be an object")
            resp = handle_request(req)
        except Exception as e:
            resp = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32700, "message": str(e)}}
        print(json.dumps(resp))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
