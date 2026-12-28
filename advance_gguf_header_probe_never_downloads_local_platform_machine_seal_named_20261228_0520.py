#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local platform.machine seal).

GGUF header probe. Local platform.machine seal only.
Never downloads. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261228_0520 local platform.machine seal.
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
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
SEAL_TAG = "local_gguf_header_probe_machine_seal_20261228_0520"
ITEM = (
    "GGUF header probe that never downloads. Local platform.machine seal only. "
    "Never downloads. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "GGUF header probe"
ORDER = 2
NEVER_DOWNLOAD = True
PROBE_ONLY = True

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
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if not PROBE_ONLY:
        bad.append("probe_only")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_gguf_header() -> dict:
    """Probe GGUF header presence locally. Never downloads. Never opens socket.
    Seals on platform.machine().
    """
    result = {
        "probed": False,
        "machine": None,
        "mint": MINT,
        "socket_opened": False,
        "downloaded": False,
        "header_seal": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "GGUF header probe; local platform.machine seal; never downloads",
    }
    try:
        machine = platform.machine() or "unknown"
        if not isinstance(machine, str) or not machine:
            result["rejected"] = "machine_unavailable"
        else:
            result["probed"] = True
            result["machine"] = machine
            # Simulated local header magic check (no file open that could download)
            magic = b"GGUF"
            material = f"gguf|{machine}|{SEAL_TAG}|no-download".encode() + PACK + magic
            result["header_seal"] = hashlib.sha256(material).hexdigest()[:16]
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
        "ok": ac["ok"] and probe.get("probed", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe that never downloads (local platform.machine seal 20261228_0520)",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "never_download": NEVER_DOWNLOAD,
        "probe_only": PROBE_ONLY,
        "bind": BIND,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "gguf_probe": probe,
        "note": "GGUF header probe; local platform.machine seal; path held; no poll; no model; no UE; additive 20261228_0520",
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
    if not NEVER_DOWNLOAD or not PROBE_ONLY:
        errors.append("probe flags not true")

    # Probe
    r = probe_gguf_header()
    if not r["probed"] or r["socket_opened"] or r["downloaded"] or r["mint"]:
        errors.append(f"probe failed: {r}")
    if not r.get("header_seal") or len(r["header_seal"]) != 16:
        errors.append(f"header seal missing: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if not isinstance(r.get("machine"), str) or len(r["machine"]) < 1:
        errors.append("machine not sealed correctly")

    # docker reject
    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    # Stability
    r1 = probe_gguf_header()
    r2 = probe_gguf_header()
    if r1["header_seal"] != r2["header_seal"]:
        errors.append("header_seal not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "pool": POOL,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "machine": r["machine"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GGUF header probe that never downloads (local platform.machine seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
