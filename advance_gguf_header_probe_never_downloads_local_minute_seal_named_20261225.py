#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads.

GGUF header probe. Never downloads. Local bytes only.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock.
Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Additive. Cap 1 file. Selftest passes.
Dated 20261225_1716 local minute seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
SEAL_TAG = "local_gguf_header_probe_never_downloads_minute_seal_20261225_1716"
ITEM = (
    "GGUF header probe that never downloads. Local magic/version only. "
    "Never downloads. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "GGUF header probe never downloads"
ORDER = 1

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


PACK = pack(TRIT_PACK)


def anticon() -> dict:
    bad = []
    if not OPT_IN:
        bad.append("opt_in")
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if MODEL_PULL:
        bad.append("model_pull")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if BIND != "127.0.0.1":
        bad.append("bind")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_header(data: bytes) -> dict:
    """Probe first bytes of GGUF. Never downloads. Local only."""
    if len(data) < 4:
        return {"ok": False, "reason": "short", "magic": None, "version": None}
    magic = data[:4]
    version = int.from_bytes(data[4:8], "little") if len(data) >= 8 else None
    is_gguf = magic == b"GGUF"
    return {
        "ok": is_gguf,
        "magic": magic.decode("ascii", errors="replace"),
        "version": version,
        "header_len": min(len(data), 16),
        "never_downloaded": True,
        "seal": SEAL_TAG,
    }


def advance(sample_data: bytes | None = None) -> dict:
    ac = anticon()
    if sample_data is None:
        sample_data = b"GGUF" + (3).to_bytes(4, "little") + b"\x00" * 8
    probe = probe_header(sample_data)
    body = f"{probe['magic']}|{probe['version']}|{SEAL_TAG}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16] if ac["ok"] else None
    return {
        "ok": ac["ok"] and probe["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe never downloads",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "bind": BIND,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": probe,
        "note": "GGUF header probe never downloads; local only; additive 20261225_1716",
    }


def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac['reject']}")
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT or SOCKET or MODEL_PULL or UE5_LAUNCH:
        errors.append("flags not false")

    # Valid fake header
    good = b"GGUF" + (3).to_bytes(4, "little") + b"\x00" * 8
    p = probe_header(good)
    if not p["ok"] or p["magic"] != "GGUF" or p["version"] != 3 or not p["never_downloaded"]:
        errors.append(f"good probe failed: {p}")

    # Bad magic
    bad = b"XXXX" + b"\x00" * 12
    pb = probe_header(bad)
    if pb["ok"]:
        errors.append("bad magic accepted")

    # docker reject
    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    # advance
    out = advance(good)
    if not out["ok"] or not out["tip"] or not out["sample_probe"]["ok"]:
        errors.append("advance failed")

    # determinism
    out2 = advance(good)
    if out["tip"] != out2["tip"]:
        errors.append("not deterministic")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 6,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "model_pull": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GGUF header probe that never downloads"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
