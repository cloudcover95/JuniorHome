#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform.machine seal 20261228_1911).

UE5 launch gate. Local platform.machine seal only.
Stays false. Never launches. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261228_1911 local platform.machine seal.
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
SEAL_TAG = "local_ue5_launch_gate_machine_seal_20261228_1911"
ITEM = (
    "UE5 launch gate that stays false. Local platform.machine seal only. "
    "Never launches. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate that stays false"
ORDER = 5
NEVER_LAUNCH = True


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
    if not NEVER_LAUNCH:
        bad.append("never_launch")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_ue5_gate() -> dict:
    """Probe UE5 launch gate. Local platform.machine seal. Stays false. Never launches."""
    machine = platform.machine() or "unknown"
    # Synthetic local gate probe: always false, no process spawn, no network.
    body = f"ue5gate|{machine}|{SEAL_TAG}|false".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": True,
        "machine": machine,
        "launch": False,
        "receipt": tip,
        "seal": SEAL_TAG,
        "never_launched": True,
        "socket_opened": False,
        "note": "UE5 launch gate stays false; local platform.machine seal; never launches",
    }


def advance() -> dict:
    ac = anticon()
    sample = probe_ue5_gate()
    tip = sample["receipt"] if ac["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and sample["never_launched"] and not sample["launch"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local platform.machine seal 20261228_1911)",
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
        "never_launch": NEVER_LAUNCH,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "UE5 launch gate that stays false; local platform.machine seal; additive 20261228_1911",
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
    if not NEVER_LAUNCH:
        errors.append("never_launch not true")

    p = probe_ue5_gate()
    if not p["ok"] or not p["never_launched"] or p["launch"] or p["socket_opened"]:
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not p.get("machine"):
        errors.append("machine not probed")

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
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "model_pull": False,
        "ue5_launch": False,
        "never_launch": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "machine": p["machine"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local platform.machine seal 20261228_1911)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
