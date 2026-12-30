#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform.python_version seal 20261230_1614).

UE5 launch gate. Stays false. Local platform.python_version seal only.
Never boots UE. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261230_1614 local platform.python_version seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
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
SEAL_TAG = "local_ue5_launch_gate_python_version_seal_20261230_1614"
ITEM = (
    "UE5 launch gate that stays false. Local platform.python_version seal only. "
    "Never boots. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate that stays false"
ORDER = 5
NEVER_BOOT = True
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
    if not NEVER_BOOT:
        bad.append("never_boot")
    if not GATE_STAYS_FALSE:
        bad.append("gate_stays_false")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_gate() -> dict:
    """Probe UE5 launch gate. Local platform.python_version seal. Stays false. Never boots."""
    pyver = platform.python_version() or "unknown"
    # Gate logic: conditions may be true, but launch forced false.
    env_ue5 = os.environ.get("JUNIOR_UE5", "")
    watts_raw = os.environ.get("JUNIOR_WATTS", "0")
    try:
        watts = max(0, int(watts_raw))
    except ValueError:
        watts = 0
    allowed = env_ue5 == "1" and watts >= 80
    launch = False  # hard stay-false
    body = f"ue5gate|{pyver}|{SEAL_TAG}|launch=false".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": True,
        "platform_python_version": pyver,
        "launch": launch,
        "allowed_by_conditions": allowed,
        "receipt": tip,
        "seal": SEAL_TAG,
        "never_booted": True,
        "socket_opened": False,
        "note": "UE5 launch gate stays false; local platform.python_version seal; never boots",
    }


def advance() -> dict:
    ac = anticon()
    sample = probe_gate()
    tip = sample["receipt"] if ac["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and not sample["launch"] and sample["never_booted"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local platform.python_version seal 20261230_1614)",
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
        "never_boot": NEVER_BOOT,
        "gate_stays_false": GATE_STAYS_FALSE,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "UE5 launch gate that stays false; local platform.python_version seal; additive 20261230_1614",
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
    if not NEVER_BOOT or not GATE_STAYS_FALSE:
        errors.append("gate flags not true")

    p = probe_gate()
    if not p["ok"] or p["launch"] is not False or not p["never_booted"] or p["socket_opened"]:
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not p.get("platform_python_version"):
        errors.append("platform_python_version not probed")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    out = advance()
    if not out["ok"] or not out["tip"] or out["sample_probe"]["launch"]:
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
        "never_boot": True,
        "gate_stays_false": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "platform_python_version": p["platform_python_version"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local platform.python_version seal 20261230_1614)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
