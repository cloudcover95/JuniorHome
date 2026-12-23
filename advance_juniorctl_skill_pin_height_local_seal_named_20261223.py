#!/usr/bin/env python3
"""Advance juniorctl skill-pin height.

ROADMAP Order #1 T13+ — juniorctl skill-pin height. Overnight owns this.
Computes a local pinned height from skill id + trit pack + rate.
Deterministic. Never downloads. Never opens socket. Never boots UE5.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No wrappers on path.py / chain_record.py / record_block.py.
Additive. Stdlib only. Dated 20261223. Distinct by explicit height seal on skill pin.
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
PORT = 0  # no listen
OPT_IN = True
ANTICON = True
NO_DOCKER_SOCK = True
ITEM = (
    "ROADMAP Order #1 T13+ — juniorctl skill-pin height. Overnight owns this. "
    "juniorctl on PATH. bitnetd 127.0.0.1:8765. i2sd 127.0.0.1:8767. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. pool held. "
    "mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK: Tuple[int, ...] = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #1 juniorctl skill-pin height"
ORDER = 1
SKILL_PIN_SEAL_TAG = "juniorctl_skill_pin_height_20261223"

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


PACKED = pack_trits(TRIT_PACK)


def anticon() -> dict:
    """Shared legal floor. Rejects mint / socket / UE / model pull / non-loopback / docker.sock."""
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
    if not NO_DOCKER_SOCK:
        bad.append("no_docker_sock")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    """True if the path looks like docker.sock. Must reject."""
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("/var/run/docker.sock") or p.endswith("docker.sock")


def skill_pin_height(skill_id: str, extra: str = "") -> dict:
    """Compute pinned height for a juniorctl skill.

    Height is a positive int derived from sha256 of skill_id + trit pack + rate + seal tag.
    Deterministic, local, no network, no download, no UE, no socket.
    """
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "height": None, "anticon": ac, "reason": "floor"}

    if reject_docker_sock(skill_id) or reject_docker_sock(extra):
        return {
            "ok": False,
            "height": None,
            "reason": "docker.sock rejected",
            "skill_id": skill_id,
        }

    body = f"{skill_id}|{RATE}|{POOL}|{SKILL_PIN_SEAL_TAG}|{extra}".encode() + PACKED
    tip = hashlib.sha256(body).hexdigest()
    # Height: first 8 hex chars as int, always positive, pinned.
    height = int(tip[:8], 16)
    if height == 0:
        height = 1  # never zero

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
        "seal_tag": SKILL_PIN_SEAL_TAG,
        "note": "juniorctl skill-pin height; T13+; path held; no model; no UE; no docker.sock; additive 20261223",
    }


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACKED
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    sample = skill_pin_height("vesper")
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "no_docker_sock": NO_DOCKER_SOCK,
        "bind": BIND,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_height": sample.get("height"),
        "sample_tip": sample.get("tip"),
        "seal_tag": SKILL_PIN_SEAL_TAG,
        "note": "juniorctl skill-pin height seal; path held; additive 20261223; no socket; no UE",
    }


def selftest() -> int:
    """Run local checks. Exit 0 on pass. No network. No UE. No downloads. No socket."""
    errors = []

    # Floor
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    # Constants
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags not false")
    if not NO_DOCKER_SOCK or BIND != "127.0.0.1":
        errors.append("bind/no_docker_sock wrong")

    # Trit pack
    try:
        p = pack_trits(TRIT_PACK)
        if not p:
            errors.append("empty pack")
    except Exception as e:
        errors.append(f"pack failed: {e}")

    # Height computation
    h1 = skill_pin_height("vesper")
    if not h1.get("ok") or not isinstance(h1.get("height"), int) or h1["height"] <= 0:
        errors.append(f"bad height for vesper: {h1}")

    h2 = skill_pin_height("quill", "extra")
    if not h2.get("ok") or h2.get("height") == h1.get("height"):
        errors.append("heights not distinct or failed")

    # docker.sock rejection
    bad = skill_pin_height("/var/run/docker.sock")
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad}")

    bad2 = skill_pin_height("ok", extra="docker.sock")
    if bad2.get("ok"):
        errors.append("extra docker.sock not rejected")

    # Determinism
    h3 = skill_pin_height("vesper")
    if h3.get("height") != h1.get("height") or h3.get("tip") != h1.get("tip"):
        errors.append("not deterministic")

    # Seal presence
    if h1.get("seal_tag") != SKILL_PIN_SEAL_TAG:
        errors.append("seal_tag missing or wrong")

    # Advance tip
    adv = advance()
    if not adv["ok"] or not adv["tip"] or not adv["sample_height"]:
        errors.append("advance failed")
    if adv["socket"] is not False or adv["ue5_launch"] is not False:
        errors.append("advance flags not held false")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "selftest": "PASS",
        "checks": 9,
        "sample_height": h1["height"],
        "sample_tip": h1["tip"],
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
        "seal_tag": SKILL_PIN_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local seal, path held)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args, rest = parser.parse_known_args()
    if args.selftest:
        sys.exit(selftest())
    # Default: compute for argv skill or "default"
    skill = rest[0] if rest else "default"
    out = skill_pin_height(skill)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
