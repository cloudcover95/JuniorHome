#!/usr/bin/env python3
"""Advance named ROADMAP item: juniorctl skill-pin height (local shared floor tip).

Named item: juniorctl skill-pin height for FrameForge roster (Vesper, Quill, Relay, Forge).
Working local pin: computes a deterministic shared-floor tip hash from the shared roster
and pins height. Never opens sockets. Hard-rejects docker.sock. Never downloads. Never boots UE.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261221. Distinct by explicit shared_floor_tip seal.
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
BIND = "127.0.0.1"
ITEM = (
    "juniorctl skill-pin height — FrameForge roster (Vesper, Quill, Relay, Forge). "
    "Local shared floor tip hash + height pin. Shared legal floor. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "juniorctl skill-pin height"
ORDER = 0
ROSTER = ("Vesper", "Quill", "Relay", "Forge")
DOCKER_SOCK = "/var/run/docker.sock"
PIN_HEIGHT = 21  # local synthetic pin height for 20261221
LEGAL_FLOOR = "shared_legal_floor_frameforge_roster"
SEAL = "local_shared_floor_tip_20261221"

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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(os.getcwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def rejects_docker_sock(path: str | None) -> bool:
    """Hard reject any path that is or contains docker.sock."""
    if not path:
        return False
    raw = str(path).lower()
    if "docker.sock" in raw:
        return True
    try:
        norm = os.path.normpath(path)
        if "docker.sock" in norm.lower():
            return True
    except Exception:
        pass
    return False


def shared_floor_tip_hash() -> str:
    material = (LEGAL_FLOOR + "|" + "|".join(ROSTER) + "|" + str(PIN_HEIGHT)).encode() + PACK
    return hashlib.sha256(material).hexdigest()[:16]


def skill_pin_height(sock_path: str | None = None) -> dict:
    """
    Local skill-pin height for FrameForge roster with shared floor tip.
    Computes shared_floor_tip_hash and fixed pin height. Never sockets, never downloads.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    sfth = shared_floor_tip_hash()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{sfth}|{PIN_HEIGHT}".encode() + PACK
    ).hexdigest()[:16]

    return {
        "pin_height": PIN_HEIGHT,
        "roster": list(ROSTER),
        "legal_floor": LEGAL_FLOOR,
        "shared_floor_tip_hash": sfth,
        "roster_count": len(ROSTER),
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "seal": SEAL,
        "note": "juniorctl skill-pin height; local shared floor tip; no socket; no download; no UE; additive 20261221",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    pin = skill_pin_height()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local shared floor tip)",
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
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "pin": pin,
        "roster": list(ROSTER),
        "note": "juniorctl skill-pin height local shared floor tip; path held; no poll; no model; no UE; additive 20261221",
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

    # Default pin
    try:
        p = skill_pin_height()
        if p["pin_height"] != PIN_HEIGHT or p["roster_count"] != 4:
            errors.append(f"default pin failed: {p}")
        if not p["shared_floor_tip_hash"] or len(p["shared_floor_tip_hash"]) != 16:
            errors.append("shared_floor_tip_hash invalid")
        if set(p["roster"]) != set(ROSTER):
            errors.append("roster mismatch")
        if p["legal_floor"] != LEGAL_FLOOR:
            errors.append("legal floor mismatch")
        if p.get("seal") != SEAL:
            errors.append("seal mismatch")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["ue5_launch"] or p["model_pull"]:
            errors.append("pin flags mismatch")
    except Exception as e:
        errors.append(f"default pin raised: {e}")

    # Reject docker.sock
    try:
        skill_pin_height(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock
    try:
        skill_pin_height(sock_path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Hash stability
    try:
        h1 = shared_floor_tip_hash()
        h2 = shared_floor_tip_hash()
        if h1 != h2 or len(h1) != 16:
            errors.append("shared_floor_tip_hash not stable")
    except Exception as e:
        errors.append(f"hash raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 5, "rate": RATE, "pin_height": PIN_HEIGHT, "seal": SEAL}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="juniorctl skill-pin height (local shared floor tip)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
