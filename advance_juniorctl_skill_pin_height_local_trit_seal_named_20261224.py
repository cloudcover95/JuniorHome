#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local trit seal).

ROADMAP Order #1 T13+ — juniorctl skill-pin height.
Computes pinned height from skill id + trit pack + rate.
Deterministic, local, never downloads, never launches UE5.
Rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Does not wrap path/chain/record.
Dated 20261224. Distinct by explicit local trit seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Iterable, List, Tuple

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
BIND = "127.0.0.1"
PORT = 0
OPT_IN = True
SEAL_TAG = "local_trit_seal_skill_pin_height_20261224"
ITEM = (
    "juniorctl skill-pin height. Local trit seal. "
    "Pinned height from skill_id + trit pack + rate. "
    "Rejects docker.sock. Never downloads. No UE boot. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull."
)

_ENC = {0: 0, 1: 1, -1: 2}


def pack_trits(trits: Iterable[int]) -> bytes:
    """Pack trits into bytes. Stdlib only."""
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


TRIT_PACK: Tuple[int, ...] = (1, 0, -1, 1, 0, -1)
PACKED = pack_trits(TRIT_PACK)


def anticon() -> dict:
    bad: List[str] = []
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
    if PORT != 0:
        bad.append("port")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("docker.sock")


def skill_pin_height(skill_id: str, extra: str = "") -> dict:
    """Compute pinned height for a juniorctl skill. Local trit seal."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "height": None, "anticon": ac, "reason": "floor"}

    if reject_docker_sock(skill_id) or reject_docker_sock(extra):
        return {
            "ok": False,
            "height": None,
            "reason": "docker.sock rejected",
            "skill_id": skill_id,
            "seal": SEAL_TAG,
        }

    body = f"{skill_id}|{RATE}|{POOL}|{SEAL_TAG}|{extra}".encode() + PACKED
    tip = hashlib.sha256(body).hexdigest()
    height = int(tip[:8], 16)
    if height == 0:
        height = 1

    return {
        "ok": True,
        "skill_id": skill_id,
        "height": height,
        "tip": tip[:16],
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "bind": BIND,
        "anticon": ac,
        "trit_pack": list(TRIT_PACK),
        "seal": SEAL_TAG,
        "note": "juniorctl skill-pin height; local trit seal; path held; no model; no UE; no docker.sock; additive 20261224",
    }


def advance() -> dict:
    ac = anticon()
    sample = skill_pin_height("vesper")
    return {
        "ok": ac["ok"] and sample.get("ok"),
        "item": ITEM,
        "named": "juniorctl skill-pin height (local trit seal)",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": False,
        "model_pull": MODEL_PULL,
        "sample": sample,
        "seal": SEAL_TAG,
        "note": "juniorctl skill-pin height advance; local trit seal; path held; additive 20261224",
    }


def selftest() -> int:
    """Run local checks. Exit 0 on pass. No network. No UE. No downloads."""
    errors = []

    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags not false")

    try:
        p = pack_trits(TRIT_PACK)
        if not p:
            errors.append("empty pack")
    except Exception as e:
        errors.append(f"pack failed: {e}")

    h1 = skill_pin_height("vesper")
    if not h1.get("ok") or not isinstance(h1.get("height"), int) or h1["height"] <= 0:
        errors.append(f"bad height for vesper: {h1}")
    if h1.get("seal") != SEAL_TAG:
        errors.append("seal mismatch")

    h2 = skill_pin_height("quill", "extra")
    if not h2.get("ok") or h2.get("height") == h1.get("height"):
        errors.append("heights not distinct or failed")

    bad = skill_pin_height("/var/run/docker.sock")
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad}")

    bad2 = skill_pin_height("ok", extra="docker.sock")
    if bad2.get("ok"):
        errors.append("extra docker.sock not rejected")

    h3 = skill_pin_height("vesper")
    if h3.get("height") != h1.get("height") or h3.get("tip") != h1.get("tip"):
        errors.append("not deterministic")

    if any(r.get("ue5_launch") for r in (h1, h2)):
        errors.append("ue5_launch not false")

    adv = advance()
    if not adv["ok"] or not adv["sample"].get("tip"):
        errors.append("advance failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
        "seal": SEAL_TAG,
        "sample_height": h1["height"],
        "sample_tip": h1["tip"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local trit seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    skill = sys.argv[1] if len(sys.argv) > 1 else "default"
    out = skill_pin_height(skill)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
