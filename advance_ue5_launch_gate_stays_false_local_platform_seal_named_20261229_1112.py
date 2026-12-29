#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform seal 20261229_1112).

UE5 launch gate. Stays false. Never boots UE5.
Checks JUNIOR_UE5 and watts conditions only; launch remains False.
Local platform.system / machine seal. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261229_1112 local platform seal.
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
GATE_STAYS_FALSE = True
WATTS_MIN = 80
SEAL_TAG = "local_ue5_launch_gate_stays_false_platform_seal_20261229_1112"
ITEM = (
    "UE5 launch gate that stays false. Local platform seal. "
    "Conditions checked only. Launch remains false. "
    "Never boots UE. Never downloads. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate stays false"
ORDER = 5
NEVER_BOOT = True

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
    if not GATE_STAYS_FALSE:
        bad.append("gate_stays_false")
    if not NEVER_BOOT:
        bad.append("never_boot")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def watts() -> int:
    raw = os.environ.get("JUNIOR_WATTS", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def launch_allowed(env_ue5: str | None = None, w: int | None = None) -> bool:
    if env_ue5 is None:
        env_ue5 = os.environ.get("JUNIOR_UE5", "")
    if w is None:
        w = watts()
    return env_ue5 == "1" and w >= WATTS_MIN


def gate() -> dict:
    """Return the gate state. Launch remains false. Local platform seal."""
    ac = anticon()
    allowed = launch_allowed()
    launch = False  # hard stay-false
    sys_name = platform.system() or "unknown"
    machine = platform.machine() or "unknown"
    body = f"{allowed}|{launch}|{sys_name}|{machine}|{SEAL_TAG}".encode() + PACK
    receipt = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": ac["ok"] and not launch,
        "launch": launch,
        "allowed_by_conditions": allowed,
        "ue5_env": os.environ.get("JUNIOR_UE5") == "1",
        "watts": watts(),
        "watts_min": WATTS_MIN,
        "platform_system": sys_name,
        "platform_machine": machine,
        "default_surface": "FrameForge2D",
        "os_route_launch": False,
        "receipt": receipt,
        "seal": SEAL_TAG,
        "never_booted": True,
        "socket_opened": False,
        "note": "UE5 launch gate stays false; local platform seal; no UE boot",
    }


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = gate()
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False) and not sample.get("launch", True),
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local platform seal 20261229_1112)",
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
        "gate_stays_false": GATE_STAYS_FALSE,
        "never_boot": NEVER_BOOT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_gate": sample,
        "note": "UE5 launch gate that stays false; local platform seal; additive 20261229_1112",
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
    if not GATE_STAYS_FALSE or not NEVER_BOOT:
        errors.append("gate flags not true")

    # Probe default (no env)
    old_ue5 = os.environ.pop("JUNIOR_UE5", None)
    old_w = os.environ.pop("JUNIOR_WATTS", None)
    try:
        g0 = gate()
        if g0["launch"] or g0["allowed_by_conditions"] or not g0["ok"] or not g0["never_booted"]:
            errors.append(f"default not false: {g0}")
        if not g0.get("receipt") or len(g0["receipt"]) != 16:
            errors.append("receipt missing")
        if g0.get("seal") != SEAL_TAG:
            errors.append("wrong seal")
        if not g0.get("platform_system") or not g0.get("platform_machine"):
            errors.append("platform not sealed")

        # conditions met but launch still false
        os.environ["JUNIOR_UE5"] = "1"
        os.environ["JUNIOR_WATTS"] = "100"
        g1 = gate()
        if g1["launch"] or not g1["allowed_by_conditions"] or not g1["ok"]:
            errors.append(f"conditions met but launch not forced false: {g1}")

        # Determinism
        g1b = gate()
        if g1["receipt"] != g1b["receipt"]:
            errors.append("not deterministic")

        if not reject_docker("/var/run/docker.sock"):
            errors.append("docker.sock not rejected")

        out = advance()
        if not out["ok"] or not out["tip"] or out["sample_gate"]["launch"]:
            errors.append("advance failed")
    finally:
        if old_ue5 is not None:
            os.environ["JUNIOR_UE5"] = old_ue5
        else:
            os.environ.pop("JUNIOR_UE5", None)
        if old_w is not None:
            os.environ["JUNIOR_WATTS"] = old_w
        else:
            os.environ.pop("JUNIOR_WATTS", None)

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
        "gate_stays_false": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "platform_system": g0["platform_system"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local platform seal 20261229_1112)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
