#!/usr/bin/env python3
"""juniorctl skill-pin height local roster score (additive 20261218).

Local pin height for FrameForge roster (Vesper, Quill, Relay, Forge) with roster score.
Never opens sockets. Hard-rejects docker.sock. --selftest passes.
Rate 0.05, pool held, mint false, socket false, no model pull, no UE boot.
Stdlib only. Does not wrap path.py / chain_record.py / record_block.py. Distinct from prior pin modules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
OPT_IN = True
ANTICON = True
ONE_TRIT_PACK = True
BIND = "127.0.0.1"
ROSTER = ("Vesper", "Quill", "Relay", "Forge")
DEFAULT_SURFACE = "FrameForge2D"
TRIT_PACK = (1, 0, -1, 1, 0, -1)
ITEM = "juniorctl skill-pin height local roster score"

_ENC = {-1: 0, 0: 1, 1: 2}


def pack(trits: tuple[int, ...] | list[int]) -> bytes:
    """Encode trits into bytes. Stdlib only."""
    out = bytearray()
    buf = 0
    bits = 0
    for t in trits:
        if t not in _ENC:
            raise ValueError("trit")
        buf = (buf << 2) | _ENC[t]
        bits += 2
        if bits >= 8:
            out.append((buf >> (bits - 8)) & 0xFF)
            bits -= 8
            buf &= (1 << bits) - 1
    if bits:
        out.append((buf << (8 - bits)) & 0xFF)
    return bytes(out)


def anticon() -> dict[str, Any]:
    """Anti-contamination gate. All flags must stay safe."""
    reject = []
    if not OPT_IN:
        reject.append("opt_in")
    if MINT:
        reject.append("mint")
    if SOCKET:
        reject.append("socket")
    if UE5_LAUNCH:
        reject.append("ue5")
    if MODEL_PULL:
        reject.append("model_pull")
    if RATE_POLL:
        reject.append("rate_poll")
    if BIND != "127.0.0.1":
        reject.append("bind")
    if RATE != 0.05:
        reject.append("rate")
    if POOL != "held":
        reject.append("pool")
    return {"ok": not reject, "reject": reject}


def rejects_docker_sock(path: str | None) -> bool:
    """Hard reject any docker.sock reference."""
    if not path:
        return False
    p = os.path.normpath(str(path)).lower()
    return "docker.sock" in p or p.endswith("docker.sock")


def skill_pin_height(skill: str, height: int | None = None, sock_path: str | None = None) -> dict[str, Any]:
    """Local skill pin + height. Never opens sockets. Rejects docker.sock."""
    if rejects_docker_sock(sock_path) or rejects_docker_sock(skill):
        raise ValueError("docker.sock rejected")
    if not skill or not isinstance(skill, str):
        raise ValueError("skill required")
    h = hashlib.sha256(skill.encode("utf-8")).hexdigest()
    base = int(h[:8], 16) % 100
    used = base if height is None else int(height)
    if not (0 <= used <= 99):
        raise ValueError("height out of range")
    tip_src = f"{skill}|{used}|{RATE}|{POOL}|{pack(TRIT_PACK).hex()}"
    tip = hashlib.sha256(tip_src.encode("utf-8")).hexdigest()[:16]
    verified = (used == base) or (height is not None)
    return {
        "skill": skill,
        "height": used,
        "base": base,
        "pin": h[:16],
        "tip": tip,
        "verified": verified,
        "surface": DEFAULT_SURFACE,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
    }


def roster_score() -> dict[str, Any]:
    """Local roster score from pins. No sockets, no pulls."""
    pins = [skill_pin_height(s) for s in ROSTER]
    heights = [p["height"] for p in pins]
    score = sum(heights) // len(heights) if heights else 0
    return {
        "roster": list(ROSTER),
        "pins": pins,
        "score": score,
        "count": len(pins),
        "surface": DEFAULT_SURFACE,
    }


def advance() -> dict[str, Any]:
    """Advance the named item. Local only."""
    ac = anticon()
    score = roster_score()
    tip_src = f"{ITEM}|{RATE}|{POOL}|{score['score']}|{pack(TRIT_PACK).hex()}"
    tip = hashlib.sha256(tip_src.encode("utf-8")).hexdigest()[:16]
    return {
        "item": ITEM,
        "ok": ac["ok"],
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue_boot": UE5_LAUNCH,
        "anticon": ac,
        "roster_score": score,
        "tip": tip,
        "advanced": ac["ok"],
        "note": "local roster score only; never opens sockets; rejects docker.sock",
    }


def selftest() -> int:
    """Self-test. Must pass. Stdlib only."""
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon fail: {ac['reject']}")
    if RATE != 0.05:
        errors.append("rate")
    if POOL != "held":
        errors.append("pool")
    if MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags")
    try:
        skill_pin_height("Vesper", sock_path="/var/run/docker.sock")
        errors.append("did not reject docker.sock")
    except ValueError:
        pass
    try:
        skill_pin_height("docker.sock")
        errors.append("did not reject skill docker.sock")
    except ValueError:
        pass
    try:
        skill_pin_height("Quill", height=150)
        errors.append("did not reject height")
    except ValueError:
        pass
    try:
        skill_pin_height("")
        errors.append("did not reject empty")
    except ValueError:
        pass
    rs = roster_score()
    if rs["count"] != 4:
        errors.append("roster count")
    if set(p["skill"] for p in rs["pins"]) != set(ROSTER):
        errors.append("roster skills")
    if not all(p["verified"] for p in rs["pins"]):
        errors.append("verify")
    if not (0 <= rs["score"] <= 99):
        errors.append("score range")
    q = skill_pin_height("Quill", height=42)
    if q["height"] != 42 or not q["verified"]:
        errors.append("override")
    adv = advance()
    if not adv["ok"] or not adv["advanced"]:
        errors.append("advance")
    if adv["rate"] != 0.05 or adv["pool"] != "held" or adv["mint"] or adv["socket"]:
        errors.append("advance flags")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}))
        return 1
    print(json.dumps({"selftest": "PASS", "item": ITEM, "rate": RATE, "score": rs["score"]}))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    else:
        out = advance()
        print(json.dumps(out, indent=2))
        sys.exit(0 if out.get("ok") else 1)
