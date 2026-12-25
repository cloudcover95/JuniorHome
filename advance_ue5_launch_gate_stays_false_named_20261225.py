#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false.

UE5 launch gate. Stays false. Never boots UE5.
Checks JUNIOR_UE5 and watts conditions only; launch remains False.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261225. Distinct by local conditions-check seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
GATE_STAYS_FALSE = True
BIND = "127.0.0.1"
WATTS_MIN = 80
ITEM = (
    "UE5 launch gate stays false. Conditions checked only. "
    "Never boots UE. Never downloads. Never listens. Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate stays false"
ORDER = 1
SEAL_TAG = "local_ue5_launch_gate_stays_false_seal_20261225"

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
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if RATE_POLL:
        bad.append("rate_poll")
    if not GATE_STAYS_FALSE:
        bad.append("gate_stays_false")
    if BIND != "127.0.0.1":
        bad.append("bind")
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
    """Return the gate state. Launch remains false."""
    ac = anticon()
    allowed = launch_allowed()
    launch = False  # hard stay-false
    body = f"{allowed}|{launch}|{SEAL_TAG}".encode() + PACK
    receipt = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": ac["ok"] and not launch,
        "launch": launch,
        "allowed_by_conditions": allowed,
        "ue5_env": os.environ.get("JUNIOR_UE5") == "1",
        "watts": watts(),
        "watts_min": WATTS_MIN,
        "default_surface": "FrameForge2D",
        "os_route_launch": False,
        "receipt": receipt,
        "seal": SEAL_TAG,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "anticon": ac,
        "note": "UE5 launch gate stays false; no UE boot; conditions checked only",
    }


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    sample = gate()
    return {
        "ok": ac["ok"] and sample["ok"] and not sample["launch"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate stays false",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "gate_stays_false": GATE_STAYS_FALSE,
        "bind": BIND,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_gate": sample,
        "note": "UE5 launch gate stays false; path held; no poll; no model; no UE; additive 20261225",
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
    if not GATE_STAYS_FALSE:
        errors.append("gate not staying false")

    # Probe default
    old_ue5 = os.environ.pop("JUNIOR_UE5", None)
    old_w = os.environ.pop("JUNIOR_WATTS", None)
    try:
        g0 = gate()
        if g0["launch"] or g0["allowed_by_conditions"] or not g0["ok"]:
            errors.append(f"default not false: {g0}")
        if not g0.get("receipt") or len(g0["receipt"]) != 16:
            errors.append("receipt missing")
        if g0.get("seal") != SEAL_TAG:
            errors.append("wrong seal tag")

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

        # Tip
        out = advance()
        if not out["ok"] or not out["tip"] or out["sample_gate"]["launch"]:
            errors.append("advance tip failed")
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
        "checks": 6,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "gate_stays_false": True,
        "seal": SEAL_TAG,
        "sample_receipt": g0["receipt"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
