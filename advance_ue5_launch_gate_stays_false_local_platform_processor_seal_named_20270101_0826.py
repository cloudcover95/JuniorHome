#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform.processor seal 20270101_0826).

ROADMAP: UE5 launch gate. Stays false. Local platform.processor seal.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Never downloads. Gate stays false.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20270101_0826 local platform.processor seal.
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
SEAL_TAG = "local_ue5_launch_gate_platform_processor_seal_20270101_0826"
ITEM = (
    "UE5 launch gate that stays false. Local platform.processor seal only. "
    "Never downloads. Never opens socket. Hard-rejects docker.sock. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate"
ORDER = 5
NEVER_DOWNLOAD = True
GATE_STAYS_FALSE = True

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
    if not GATE_STAYS_FALSE:
        bad.append("gate_stays_false")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_gate() -> dict:
    """Probe UE5 launch gate. Stays false. Local platform.processor seal. Never downloads. Never boots."""
    result = {
        "ok": False,
        "platform_processor": None,
        "launch": False,
        "allowed_by_conditions": False,
        "receipt": None,
        "seal": SEAL_TAG,
        "never_downloaded": True,
        "socket_opened": False,
        "note": "UE5 launch gate stays false; local platform.processor seal; never downloads; no UE boot",
    }
    try:
        proc = platform.processor() or "unknown"
        if not isinstance(proc, str) or not proc:
            result["rejected"] = "processor_unavailable"
        else:
            # Gate stays false regardless of conditions; local processor only
            result["ok"] = True
            result["platform_processor"] = proc
            result["launch"] = False
            result["allowed_by_conditions"] = False  # hard false in this module
            body = f"gate|{proc}|launch:false|{SEAL_TAG}|no-download|no-boot".encode() + PACK
            result["receipt"] = hashlib.sha256(body).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = probe_gate()
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False) and sample.get("launch") is False,
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local platform.processor seal 20270101_0826)",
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
        "never_download": NEVER_DOWNLOAD,
        "gate_stays_false": GATE_STAYS_FALSE,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "UE5 launch gate stays false; local platform.processor seal; additive 20270101_0826",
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
    if not NEVER_DOWNLOAD or not GATE_STAYS_FALSE:
        errors.append("flags not true")

    p = probe_gate()
    if not p["ok"] or not p["never_downloaded"] or p["socket_opened"] or p["launch"] is not False:
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not p.get("platform_processor"):
        errors.append("platform_processor not probed")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance failed")

    out2 = advance()
    if out["tip"] != out2["tip"]:
        errors.append("not deterministic")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "model_pull": False,
        "ue5_launch": False,
        "never_download": True,
        "gate_stays_false": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "platform_processor": p["platform_processor"],
        "launch": p["launch"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local platform.processor seal 20270101_0826)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
