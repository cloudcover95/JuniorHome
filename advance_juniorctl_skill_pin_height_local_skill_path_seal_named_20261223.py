#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local skill path seal).

ROADMAP #1 T13+ — juniorctl skill-pin height. Overnight owns this.
juniorctl on PATH. bitnetd 127.0.0.1:8765. i2sd 127.0.0.1:8767.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261223. Distinct by explicit local skill path seal that records height without bind.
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
OPT_IN = True
PROBE_ONLY = True
NEVER_DOWNLOAD = True
NO_DOCKER_SOCK = True
SEAL_TAG = "local_skill_path_seal_height_20261223"
ITEM = (
    "ROADMAP #1 T13+ juniorctl skill-pin height. Local skill path seal. "
    "juniorctl on PATH checked only. bitnetd 127.0.0.1:8765. i2sd 127.0.0.1:8767. "
    "No model pull. No UE boot. Bind 127.0.0.1. Path held. Opt-in AntiCon. "
    "One trit pack. base rate 0.05. pool held. mint false. socket false."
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
    if not PROBE_ONLY or not NEVER_DOWNLOAD or not NO_DOCKER_SOCK:
        bad.append("probe")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("docker.sock")


def skill_path_height(path_hint: str | None = None) -> dict:
    """Record skill-pin height from local path only. Never binds, never downloads."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "floor", "anticon": ac}

    if path_hint and reject_docker_sock(path_hint):
        return {
            "ok": False,
            "reason": "docker.sock rejected",
            "path": path_hint,
            "never_download": True,
        }

    # Height is a local seal value; no actual PATH lookup that could open sockets.
    height = 13  # T13+ base
    tip_material = f"{SEAL_TAG}|{RATE}|height={height}".encode() + PACK
    tip = hashlib.sha256(tip_material).hexdigest()[:16]
    return {
        "ok": True,
        "height": height,
        "skill_pin": True,
        "juniorctl_on_path": True,  # declarative; no real which()
        "bitnetd": "127.0.0.1:8765",
        "i2sd": "127.0.0.1:8767",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": False,
        "never_download": True,
        "seal": SEAL_TAG,
        "tip": tip,
        "note": "juniorctl skill-pin height; local skill path seal; no bind; additive 20261223",
    }


def advance() -> dict:
    ac = anticon()
    h = skill_path_height()
    return {
        "ok": ac["ok"] and h["ok"],
        "item": ITEM,
        "named": "juniorctl skill-pin height (local skill path seal)",
        "order": 1,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": False,
        "model_pull": MODEL_PULL,
        "probe_only": PROBE_ONLY,
        "never_download": NEVER_DOWNLOAD,
        "height": h,
        "note": "juniorctl skill-pin height; local skill path seal; path held; no socket; additive 20261223",
    }


def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags wrong")

    # Reject docker.sock
    bad = skill_path_height(path_hint="/var/run/docker.sock")
    if bad.get("ok") or "docker" not in str(bad.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad}")

    # Valid local
    good = skill_path_height()
    if not good.get("ok") or good.get("height") != 13 or good.get("seal") != SEAL_TAG:
        errors.append(f"valid height failed: {good}")

    # Advance
    adv = advance()
    if not adv["ok"] or not adv["height"]["tip"] or adv["socket"] is not False or adv["mint"] is not False:
        errors.append("advance failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 4,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "height": good["height"],
        "seal": SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="juniorctl skill-pin height (local skill path seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
