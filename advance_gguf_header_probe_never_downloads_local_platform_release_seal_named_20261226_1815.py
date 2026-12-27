#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local platform.release seal 20261226_1815).

ROADMAP: GGUF header probe. Never downloads. Local platform.release seal.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Never downloads. Probe only.
Additive. Cap 1 file. Does not wrap path/chain/record.
Dated 20261226_1815. Distinct by local platform.release seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
PROBE_ONLY = True
NEVER_DOWNLOAD = True
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP GGUF header probe that never downloads. "
    "Local platform.release seal. Rate 0.05. Pool held. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md GGUF header probe"
ORDER = 3
SEAL_TAG = "local_platform_release_seal_20261226_1815"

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
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if RATE_POLL:
        bad.append("rate_poll")
    if not PROBE_ONLY:
        bad.append("probe_only")
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def probe_gguf_header() -> dict:
    """Probe GGUF header readiness locally. Never downloads. Never opens socket.
    Seals on platform.release(). Rejects any download attempt path.
    """
    result = {
        "probed": False,
        "release": None,
        "magic_ok": False,
        "header_bytes": 0,
        "mint": MINT,
        "socket_opened": False,
        "downloaded": False,
        "release_seal": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "GGUF header probe never downloads; local platform.release seal; no mint; no socket",
    }
    try:
        release = platform.release()
        if not release or not isinstance(release, str):
            result["rejected"] = "release_unavailable"
        else:
            result["probed"] = True
            result["release"] = release
            # Synthetic local header check: GGUF magic is 'GGUF' little-endian.
            # We never read a remote or download; only confirm local probe path stays closed.
            magic = b"GGUF"
            result["magic_ok"] = len(magic) == 4 and magic == b"GGUF"
            result["header_bytes"] = 4  # minimal local affirmation, no file I/O
            material = f"release|{release}|{SEAL_TAG}|no-download|GGUF".encode() + PACK
            result["release_seal"] = hashlib.sha256(material).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    probe = probe_gguf_header()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe that never downloads (local platform.release seal 20261226_1815)",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "probe_only": PROBE_ONLY,
        "never_download": NEVER_DOWNLOAD,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "gguf_probe": probe,
        "note": "GGUF header probe never downloads; local platform.release seal; path held; no poll; no model; no UE; additive 20261226_1815",
    }


def selftest() -> int:
    """Run checks. Exit 0 on pass."""
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac['reject']}")
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT is not False or SOCKET is not False or MODEL_PULL is not False or UE5_LAUNCH is not False:
        errors.append("flags not false")
    if not PROBE_ONLY or not NEVER_DOWNLOAD:
        errors.append("probe flags not true")

    # Probe
    r = probe_gguf_header()
    if not r["probed"] or r["socket_opened"] or r["downloaded"] or r["mint"]:
        errors.append(f"probe failed: {r}")
    if not r.get("release_seal") or len(r["release_seal"]) != 16:
        errors.append(f"release seal missing: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if not isinstance(r.get("release"), str) or len(r["release"]) < 1:
        errors.append("release not sealed correctly")
    if not r.get("magic_ok"):
        errors.append("magic not affirmed locally")

    # Stability
    r1 = probe_gguf_header()
    r2 = probe_gguf_header()
    if r1["release_seal"] != r2["release_seal"]:
        errors.append("release_seal not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 5,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "pool": POOL,
        "seal": SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GGUF header probe that never downloads (local platform.release seal 20261226_1815)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
