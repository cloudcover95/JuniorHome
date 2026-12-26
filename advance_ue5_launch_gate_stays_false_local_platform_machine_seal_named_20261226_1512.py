#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform.machine seal).

UE5 launch gate. Always launch=false. Local platform.machine seal only.
Never boots. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261226_1512 local platform.machine seal.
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
SEAL_TAG = "local_ue5_launch_gate_stays_false_platform_machine_seal_20261226_1512"
ITEM = (
    "UE5 launch gate that stays false. Local platform.machine seal only. "
    "Always launch=false. Never boots. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate"
ORDER = 5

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


def gate_ue5() -> dict:
    """UE5 launch gate. Always stays false. Local platform.machine seal. Never boots."""
    machine = platform.machine() or "unknown"
    body = f"ue5|{machine}|{SEAL_TAG}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    launch = False  # always false, never boots
    return {
        "ok": True,
        "launch": launch,
        "platform_machine": machine,
        "receipt": tip,
        "seal": SEAL_TAG,
        "never_boot": True,
        "note": "UE5 launch gate; always false; local platform.machine seal; never boots",
    }


def advance() -> dict:
    ac = anticon()
    sample = gate_ue5()
    tip = sample["receipt"] if ac["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and sample["launch"] is False and sample["never_boot"],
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
        "note": "UE5 launch gate that stays false; local platform.machine seal; additive 20261226_1512",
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

    g = gate_ue5()
    if not g["ok"] or g["launch"] is not False or not g["never_boot"]:
        errors.append(f"gate failed: {g}")
    if not g.get("receipt") or len(g["receipt"]) != 16:
        errors.append("receipt missing")
    if g.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not g.get("platform_machine"):
        errors.append("platform_machine not sealed")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    out = advance()
    if not out["ok"] or not out["tip"] or out["sample_gate"]["launch"]:
        errors.append("advance failed")

    out2 = advance()
    if out["tip"] != out2["tip"]:
        errors.append("not deterministic")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "platform_machine": g["platform_machine"],
        "never_boot": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local platform.machine seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
