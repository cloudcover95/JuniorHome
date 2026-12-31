#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads.

Local only. Reads magic + version from a local path or synthetic header.
Rejects any download intent, docker.sock, non-local paths, bad magic.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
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
SEAL_TAG = "local_gguf_header_probe_never_downloads_sys_version_info_seal_20261231_0917"
ITEM = (
    "GGUF header probe that never downloads. Local sys.version_info seal only. "
    "Never downloads. Never opens socket. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)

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


def rejects_docker_sock(path: str) -> bool:
    low = path.lower()
    return "docker.sock" in low or "/var/run/docker" in low


def probe_header(path: str | Path | None = None) -> dict:
    """Probe GGUF header locally. Never downloads. Rejects docker.sock."""
    if path is None:
        path = os.environ.get("JUNIOR_GGUF", "")
    p = Path(path) if path else None
    result = {
        "ok": False,
        "magic": None,
        "version": None,
        "path": str(p) if p else None,
        "exists": False,
        "download": False,
        "model_pull": MODEL_PULL,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "seal": SEAL_TAG,
    }
    if p and rejects_docker_sock(str(p)):
        result["reason"] = "docker.sock"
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
    """Verify probe never downloads, rejects docker.sock, and seals locally."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "anticon", "reject": ac["reject"]}

    # synthetic good header
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(MAGIC + struct.pack("<I", 3) + b"\x00" * 8)
        good = tf.name
    try:
        good_res = probe_header(good)
        if not good_res["ok"] or good_res["version"] != 3 or good_res["download"]:
            return {"ok": False, "reason": "good header failed", "got": good_res}

        # bad magic
        with open(good, "wb") as f:
            f.write(b"BAD!" + struct.pack("<I", 1))
        bad_res = probe_header(good)
        if bad_res["ok"]:
            return {"ok": False, "reason": "bad magic not rejected"}

        # missing
        miss = probe_header("/tmp/does-not-exist-junior-gguf-probe.gguf")
        if miss["ok"] or miss["exists"]:
            return {"ok": False, "reason": "missing not rejected"}

        # docker.sock reject
        sock = probe_header("/var/run/docker.sock")
        if sock["ok"] or sock.get("reason") != "docker.sock":
            return {"ok": False, "reason": "docker.sock not rejected", "got": sock}

        # local seal via sys.version_info
        ver = sys.version_info
        seal_body = f"gguf|{ver.major}.{ver.minor}|{SEAL_TAG}".encode() + PACK
        tip = hashlib.sha256(seal_body).hexdigest()[:16]

        return {
            "ok": True,
            "tip": tip,
            "rate": RATE,
            "pool": POOL,
            "mint": MINT,
            "socket": SOCKET,
            "model_pull": False,
            "ue5_launch": False,
            "download": False,
            "seal": SEAL_TAG,
            "sys_version": f"{ver.major}.{ver.minor}.{ver.micro}",
            "note": "GGUF header probe never downloads; local sys.version_info seal; rejects docker.sock; additive",
        }
    finally:
        Path(good).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="GGUF header probe that never downloads")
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
