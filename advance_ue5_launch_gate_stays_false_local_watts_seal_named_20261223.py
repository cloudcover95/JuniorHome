#!/usr/bin/env python3
"""Advance UE5 launch gate (stays false, local watts seal).

ROADMAP Order #5: JUNIOR_UE5=1 and watts>=80. Default FrameForge2D.
os_route.launch false until then. No UE boot from this gate.
Rate 0.05. Pool held. mint false. socket false. No model pull.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261223. Distinct by explicit local watts seal that keeps launch false.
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
UE5_LAUNCH = False  # gate stays false
MODEL_PULL = False
BIND = "127.0.0.1"
WATTS_MIN = 80
OPT_IN = True
PROBE_ONLY = True
NEVER_DOWNLOAD = True
SEAL_TAG = "local_watts_seal_stays_false_20261223"
ITEM = (
    "ROADMAP #5 UE5 launch gate stays false. Local watts seal. "
    "JUNIOR_UE5 and watts>=80 checked only. Default FrameForge2D. "
    "os_route.launch false. No UE boot. Bind 127.0.0.1. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull."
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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if not PROBE_ONLY or not NEVER_DOWNLOAD:
        bad.append("probe")
    return {"ok": not bad, "reject": bad}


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
    ac = anticon()
    allowed = launch_allowed()
    launch = False  # hard stay-false
    tip_material = f"{SEAL_TAG}|{RATE}|{POOL}|launch=false".encode() + PACK
    tip = hashlib.sha256(tip_material).hexdigest()[:16]
    return {
        "ok": ac["ok"] and not launch,
        "launch": launch,
        "allowed_by_conditions": allowed,
        "ue5_env": os.environ.get("JUNIOR_UE5") == "1",
        "watts": watts(),
        "watts_min": WATTS_MIN,
        "default_surface": "FrameForge2D",
        "os_route_launch": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "anticon": ac,
        "seal": SEAL_TAG,
        "tip": tip,
        "note": "UE5 launch gate stays false; local watts seal; no UE boot; conditions checked only; additive 20261223",
    }


def advance() -> dict:
    g = gate()
    return {
        "ok": g["ok"],
        "item": ITEM,
        "named": "UE5 launch gate stays false (local watts seal)",
        "order": 5,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": False,
        "model_pull": MODEL_PULL,
        "probe_only": PROBE_ONLY,
        "never_download": NEVER_DOWNLOAD,
        "gate": g,
        "note": "UE5 launch gate; stays false; local watts seal; path held; no boot; additive 20261223",
    }


def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags wrong")

    old_ue5 = os.environ.pop("JUNIOR_UE5", None)
    old_w = os.environ.pop("JUNIOR_WATTS", None)
    try:
        g0 = gate()
        if g0["launch"] or g0["allowed_by_conditions"] or not g0["ok"] or g0["seal"] != SEAL_TAG:
            errors.append(f"default not false: {g0}")

        os.environ["JUNIOR_UE5"] = "1"
        os.environ["JUNIOR_WATTS"] = "100"
        g1 = gate()
        if g1["launch"] or not g1["allowed_by_conditions"] or not g1["ok"]:
            errors.append(f"conditions met but launch not forced false: {g1}")

        os.environ["JUNIOR_WATTS"] = "10"
        g2 = gate()
        if g2["launch"] or g2["allowed_by_conditions"]:
            errors.append("env only not rejected")

        os.environ.pop("JUNIOR_UE5", None)
        os.environ["JUNIOR_WATTS"] = "200"
        g3 = gate()
        if g3["launch"] or g3["allowed_by_conditions"]:
            errors.append("watts only not rejected")

        adv = advance()
        if not adv["ok"] or adv["ue5_launch"] is not False or not adv["gate"]["tip"]:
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
        "checks": 5,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "launch": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate stays false (local watts seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
