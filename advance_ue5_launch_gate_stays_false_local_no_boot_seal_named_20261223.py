#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local no-boot seal).

Working module: local-only gate that always reports launch=false.
Conditions may be evaluated but gate never boots UE and never sets launch true.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261223. Cap 1 file. Distinct by explicit local no-boot seal.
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
UE5_LAUNCH = False
MODEL_PULL = False
BIND = "127.0.0.1"
WATTS_MIN = 80
ITEM = (
    "UE5 launch gate that stays false. Local no-boot seal. "
    "Path held. Opt-in AntiCon. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
NO_BOOT_SEAL_TAG = "local_no_boot_seal_20261223"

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
    return {"ok": not bad, "reject": bad}


def watts() -> int:
    raw = os.environ.get("JUNIOR_WATTS", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def launch_allowed() -> bool:
    env_ue5 = os.environ.get("JUNIOR_UE5", "")
    return env_ue5 == "1" and watts() >= WATTS_MIN


def gate() -> dict:
    """Gate always stays false. Never boots."""
    ac = anticon()
    allowed = launch_allowed()
    launch = False  # hard stay-false
    material = f"{NO_BOOT_SEAL_TAG}|{launch}".encode() + PACK
    seal = hashlib.sha256(material).hexdigest()[:16]
    return {
        "ok": ac["ok"] and not launch,
        "launch": launch,
        "allowed_by_conditions": allowed,
        "watts": watts(),
        "watts_min": WATTS_MIN,
        "default_surface": "FrameForge2D",
        "os_route_launch": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "seal": seal,
        "anticon": ac,
        "note": "UE5 launch gate stays false; local no-boot seal; no UE boot",
    }


def selftest() -> int:
    """Run checks. Exit 0 on pass."""
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac['reject']}")
    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or MODEL_PULL or UE5_LAUNCH:
        errors.append("flags not held false")

    # Default: launch false
    old_ue5 = os.environ.pop("JUNIOR_UE5", None)
    old_w = os.environ.pop("JUNIOR_WATTS", None)
    try:
        g0 = gate()
        if g0["launch"] or not g0["ok"]:
            errors.append(f"default launch not false: {g0}")

        # Conditions met: still false
        os.environ["JUNIOR_UE5"] = "1"
        os.environ["JUNIOR_WATTS"] = "100"
        g1 = gate()
        if g1["launch"] or not g1["allowed_by_conditions"] or not g1["ok"]:
            errors.append(f"conditions met but launch not forced false: {g1}")

        # Seal present and stable
        if not g1.get("seal") or len(g1["seal"]) != 16:
            errors.append("seal missing")
        g2 = gate()
        if g1["seal"] != g2["seal"]:
            errors.append("seal not stable")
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
        "checks": 3,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "launch": False,
        "seal": NO_BOOT_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local no-boot seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = gate()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
