#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform.machine seal 20261227_2315).

UE5 launch gate. Stays false until conditions, and never boots UE.
Local platform.machine seal only. Never launches. Never opens socket.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261227_2315 local platform.machine seal.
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
UE5_LAUNCH = False  # gate stays false
MODEL_PULL = False
BIND = "127.0.0.1"
WATTS_MIN = 80
SEAL_TAG = "local_ue5_launch_gate_stays_false_platform_machine_seal_20261227_2315"
ITEM = (
    "UE5 launch gate that stays false. Local platform.machine seal only. "
    "Never boots UE5. Conditions checked only. Path held. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate that stays false"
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
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:  # must stay false
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if BIND != "127.0.0.1":
        bad.append("bind")
    return {"ok": not bad, "reject": bad}


def watts() -> int:
    """Local watts probe. Never boots. Returns 0 if unknown."""
    raw = os.environ.get("JUNIOR_WATTS", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def launch_allowed(env_ue5: str | None = None, w: int | None = None) -> bool:
    """Gate: true only if JUNIOR_UE5=1 AND watts >= 80. Still never launches."""
    if env_ue5 is None:
        env_ue5 = os.environ.get("JUNIOR_UE5", "")
    if w is None:
        w = watts()
    return env_ue5 == "1" and w >= WATTS_MIN


def gate() -> dict:
    """Return the gate state. Launch remains false. Local machine seal."""
    ac = anticon()
    allowed = launch_allowed()
    # Hard stay-false: even if conditions met, this module does not set launch true.
    launch = False
    mach = platform.machine() or "unknown"
    body = f"ue5|launch|gate|{mach}|{SEAL_TAG}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": ac["ok"] and not launch,
        "launch": launch,
        "allowed_by_conditions": allowed,
        "ue5_env": os.environ.get("JUNIOR_UE5") == "1",
        "watts": watts(),
        "watts_min": WATTS_MIN,
        "machine": mach,
        "seal": SEAL_TAG,
        "header_seal": tip,
        "default_surface": "FrameForge2D",
        "os_route_launch": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "anticon": ac,
        "note": "UE5 launch gate stays false; local platform.machine seal; no UE boot; conditions checked only",
    }


def advance() -> dict:
    ac = anticon()
    sample = gate()
    tip = sample["header_seal"] if ac["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and not sample["launch"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false",
        "order": ORDER,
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
        "note": "UE5 launch gate stays false; local platform.machine seal; additive 20261227_2315",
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

    # default: no env, watts 0 -> allowed false, launch false
    old_ue5 = os.environ.pop("JUNIOR_UE5", None)
    old_w = os.environ.pop("JUNIOR_WATTS", None)
    try:
        g0 = gate()
        if g0["launch"] or g0["allowed_by_conditions"] or not g0["ok"]:
            errors.append(f"default not false: {g0}")

        # conditions met but launch still false
        os.environ["JUNIOR_UE5"] = "1"
        os.environ["JUNIOR_WATTS"] = "100"
        g1 = gate()
        if g1["launch"] or not g1["allowed_by_conditions"] or not g1["ok"]:
            errors.append(f"conditions met but launch not forced false: {g1}")

        # env only
        os.environ["JUNIOR_WATTS"] = "10"
        g2 = gate()
        if g2["launch"] or g2["allowed_by_conditions"]:
            errors.append("env only not rejected")

        # watts only
        os.environ.pop("JUNIOR_UE5", None)
        os.environ["JUNIOR_WATTS"] = "200"
        g3 = gate()
        if g3["launch"] or g3["allowed_by_conditions"]:
            errors.append("watts only not rejected")

        if not g0.get("machine"):
            errors.append("machine not probed")
        if g0.get("seal") != SEAL_TAG:
            errors.append("wrong seal")

        out = advance()
        if not out["ok"] or not out["tip"]:
            errors.append("advance failed")

        out2 = advance()
        if out["tip"] != out2["tip"]:
            errors.append("not deterministic")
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
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "machine": g0.get("machine"),
        "model_pull": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local platform.machine seal 20261227_2315)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
