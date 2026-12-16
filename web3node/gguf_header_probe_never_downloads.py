#!/usr/bin/env python3
"""GGUF header probe that never downloads.

ROADMAP Order #2. Operator sets JUNIOR_GGUF. Bots do not download.
Reads only local magic + version. No network, no weights, no socket, no mint, no UE boot.
Rate 0.05. Pool held. Additive. Stdlib only.
Does not wrap path.py, chain_record.py, or record_block.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
BIND = "127.0.0.1"
MAGIC = b"GGUF"

_ENC = {0: 0, 1: 1, -1: 2}


def pack(trits) -> bytes:
    acc = bits = 0
    out = bytearray()
    for t in trits:
        if t not in _ENC:
            raise ValueError("trit must be -1, 0 or 1")
        acc = (acc << 2) | _ENC[t]
        bits += 2
        if bits == 8:
            out.append(acc)
            acc = bits = 0
    if bits:
        out.append(acc << (8 - bits))
    return bytes(out)


TRIT_PACK = (1, 0, -1, 1, 0, -1)
PACK = pack(TRIT_PACK)


def anticon() -> dict:
    bad = []
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if BIND != "127.0.0.1":
        bad.append("bind")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str | Path | None) -> bool:
    if not path:
        return False
    p = str(path).lower().replace("\\", "/")
    return "docker.sock" in p


def probe_header(path: str | Path | None) -> dict:
    """Read only GGUF magic + version from a local file. Never downloads."""
    if path is None:
        path = os.environ.get("JUNIOR_GGUF", "")
    p = Path(path) if path else None
    result = {
        "ok": False,
        "magic": None,
        "version": None,
        "path": str(p) if p else None,
        "exists": False,
        "model_pull": False,
        "download": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
    }
    if reject_docker_sock(p):
        result["reason"] = "docker.sock rejected"
        return result
    if not p or not p.is_file():
        result["reason"] = "no local file"
        return result
    result["exists"] = True
    try:
        with p.open("rb") as f:
            magic = f.read(4)
            if magic != MAGIC:
                result["reason"] = "bad magic"
                result["magic"] = magic.decode("ascii", errors="replace")
                return result
            result["magic"] = "GGUF"
            ver_bytes = f.read(4)
            if len(ver_bytes) < 4:
                result["reason"] = "truncated"
                return result
            version = struct.unpack("<I", ver_bytes)[0]
            result["version"] = version
            result["ok"] = True
            result["reason"] = "header only"
    except OSError as e:
        result["reason"] = str(e)
    return result


def selftest() -> dict:
    """Verify probe never downloads, rejects docker.sock, and handles headers correctly."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "anticon", "reject": ac["reject"]}

    # synthetic good header
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(MAGIC + struct.pack("<I", 3) + b"\x00" * 16)
        good = tf.name
    try:
        good_res = probe_header(good)
        if not good_res["ok"] or good_res["version"] != 3 or good_res["download"] or good_res["model_pull"]:
            return {"ok": False, "reason": "good header failed", "got": good_res}

        # bad magic
        with open(good, "wb") as f:
            f.write(b"BAD!" + struct.pack("<I", 1))
        bad_res = probe_header(good)
        if bad_res["ok"] or bad_res.get("magic") == "GGUF":
            return {"ok": False, "reason": "bad magic not rejected"}

        # missing file
        miss = probe_header("/tmp/does-not-exist-junior.gguf")
        if miss["ok"] or miss["exists"]:
            return {"ok": False, "reason": "missing not rejected"}

        # docker.sock rejection
        sock = probe_header("/var/run/docker.sock")
        if sock["ok"] or "docker.sock" not in str(sock.get("reason", "")):
            return {"ok": False, "reason": "docker.sock not rejected", "got": sock}

        # env unset
        old = os.environ.pop("JUNIOR_GGUF", None)
        try:
            none_res = probe_header(None)
            if none_res["ok"]:
                return {"ok": False, "reason": "unset env not rejected"}
        finally:
            if old is not None:
                os.environ["JUNIOR_GGUF"] = old

        tip = hashlib.sha256(
            f"gguf-header-probe-never-download|{RATE}|{POOL}".encode() + PACK
        ).hexdigest()[:16]
        return {
            "ok": True,
            "tip": tip,
            "rate": RATE,
            "pool": POOL,
            "mint": MINT,
            "socket": SOCKET,
            "model_pull": False,
            "ue5_launch": False,
            "note": "GGUF header probe local only; never downloads; rejects docker.sock; magic+version; additive 20261216",
        }
    finally:
        Path(good).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="GGUF header probe (never downloads)")
    ap.add_argument("--selftest", action="store_true", help="run self-test and exit")
    ap.add_argument("--path", help="local GGUF path (or JUNIOR_GGUF env)")
    args = ap.parse_args()
    if args.selftest:
        out = selftest()
        print(json.dumps(out, indent=2))
        return 0 if out["ok"] else 1
    out = probe_header(args.path)
    out["anticon"] = anticon()
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
