#!/usr/bin/env python3
"""Advance named ROADMAP item: juniorctl skill-pin height (local skill height seal).

Named item: juniorctl skill-pin height.
Working module: local skill-pin height probe with skill height seal. Never downloads. Never opens socket. Never boots UE.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261222. Distinct by explicit local skill height seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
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
    "juniorctl skill-pin height. "
    "Local skill height seal. Height pinned. Never downloads. Never opens socket. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "juniorctl skill-pin height"
ORDER = 1
DOCKER_SOCK = "/var/run/docker.sock"
SKILL_HEIGHT_SEAL_TAG = "local_skill_height_seal_20261222"
PIN_HEIGHT = 13  # T13+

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


def skill_pin_height(sock_path: str | None = None) -> dict:
    """
    Local juniorctl skill-pin height. Pins height. Never downloads. Never boots.
    Rejects docker.sock. No socket. No model pull. Local skill height seal.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    system = platform.system() or "unknown"
    release = platform.release() or "unknown"
    version = platform.version() or "unknown"
    # Local seal material: skill height + platform bits, no network
    material = f"{system}|{release}|height={PIN_HEIGHT}|skill_height_seal".encode() + PACK
    skill_height_seal = hashlib.sha256(material).hexdigest()[:16]

    return {
        "pinned": True,
        "height": PIN_HEIGHT,
        "skill_height_seal": skill_height_seal,
        "system": system,
        "release": release,
        "version": version,
        "downloaded": False,
        "docker_sock_rejected": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": SKILL_HEIGHT_SEAL_TAG,
        "note": "juniorctl skill-pin height; local skill height seal; no download; no socket; no UE; additive 20261222",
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
        "named": "juniorctl skill-pin height (local skill height seal)",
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
        "seal": SKILL_HEIGHT_SEAL_TAG,
        "note": "juniorctl skill-pin height with local skill height seal; path held; no poll; no model; no UE; additive 20261222",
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
        if not p["pinned"] or p["height"] != PIN_HEIGHT:
            errors.append(f"pin failed: {p}")
        if not p["skill_height_seal"] or len(p["skill_height_seal"]) != 16:
            errors.append("skill_height_seal invalid")
        if not p["system"] or not p["release"]:
            errors.append("missing platform fields")
        if p.get("seal") != SKILL_HEIGHT_SEAL_TAG:
            errors.append("missing or wrong seal")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["model_pull"] or p["ue5_launch"] or p["downloaded"]:
            errors.append("pin flags mismatch")
        if not p["docker_sock_rejected"]:
            errors.append("docker flag")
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

    # Seal stability
    try:
        p1 = skill_pin_height()
        p2 = skill_pin_height()
        if p1["skill_height_seal"] != p2["skill_height_seal"]:
            errors.append("skill_height_seal not stable")
    except Exception as e:
        errors.append(f"seal raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 5,
        "rate": RATE,
        "height": PIN_HEIGHT,
        "seal": SKILL_HEIGHT_SEAL_TAG,
        "pinned": True
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="juniorctl skill-pin height (local skill height seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
