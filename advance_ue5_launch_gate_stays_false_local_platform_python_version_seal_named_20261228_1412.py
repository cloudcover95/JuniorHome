#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform.python_version seal 20261228_1412).

UE5 launch gate. Stays false. Local platform.python_version seal only.
Never boots UE. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261228_1412 local platform.python_version seal.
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
SEAL_TAG = "local_ue5_launch_gate_python_version_seal_20261228_1412"
ITEM = (
    "UE5 launch gate that stays false. Local platform.python_version seal only. "
    "Never boots. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate"
ORDER = 5
WATTS_MIN = 80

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


def gate(env_ue5: str | None = None, watts: int | None = None) -> dict:
    """Return the gate state. Launch remains false. Local python_version seal."""
    pyver = platform.python_version() or "unknown"
    body = f"ue5|{pyver}|{SEAL_TAG}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    if env_ue5 is None:
        env_ue5 = os.environ.get("JUNIOR_UE5", "")
    if watts is None:
        try:
            watts = max(0, int(os.environ.get("JUNIOR_WATTS", "0")))
        except ValueError:
            watts = 0
    allowed = env_ue5 == "1" and watts >= WATTS_MIN
    # Hard stay-false: this module never sets launch true.
    launch = False
    return {
        "ok": True and not launch,
        "launch": launch,
        "allowed_by_conditions": allowed,
        "ue5_env": env_ue5 == "1",
        "watts": watts,
        "watts_min": WATTS_MIN,
        "python_version": pyver,
        "receipt": tip,
        "seal": SEAL_TAG,
        "never_boot": True,
        "note": "UE5 launch gate stays false; local platform.python_version seal; no UE boot",
    }


def advance() -> dict:
    ac = anticon()
    sample = gate()
    tip = sample["receipt"] if ac["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and sample["never_boot"] and not sample["launch"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false",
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
        "sample_gate": sample,
        "note": "UE5 launch gate; local platform.python_version seal; additive 20261228_1412",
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

    g = gate()
    if not g["ok"] or g["launch"] or not g["never_boot"] or not g.get("receipt"):
        errors.append(f"gate failed: {g}")
    if g.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not g.get("python_version"):
        errors.append("python_version not probed")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    # conditions met but launch still false
    g1 = gate(env_ue5="1", watts=100)
    if g1["launch"] or not g1["allowed_by_conditions"] or not g1["ok"]:
        errors.append("conditions met but launch not forced false")

    # env only
    g2 = gate(env_ue5="1", watts=10)
    if g2["launch"] or g2["allowed_by_conditions"]:
        errors.append("env only not rejected")

    # watts only
    g3 = gate(env_ue5="", watts=200)
    if g3["launch"] or g3["allowed_by_conditions"]:
        errors.append("watts only not rejected")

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
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "python_version": g["python_version"],
        "never_boot": True,
        "launch": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local platform.python_version seal 20261228_1412)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
