#!/usr/bin/env python3
"""Advance named ROADMAP item: juniorctl skill-pin height (local tip-height seal).

Named item: juniorctl skill-pin height — pins a local tip height from trit pack + rate.
Rejects docker.sock. Never opens sockets. Never downloads. Never boots UE.

Working local pin: synthetic tip height from sha256 of constants + trit pack.
Always returns a sealed height. Hard-rejects docker.sock.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261220. Distinct by explicit local tip_height seal.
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
    "juniorctl skill-pin height (local tip-height seal). "
    "Pins local tip from trit pack + rate. Rejects docker.sock. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md juniorctl skill-pin height"
ORDER = 1
DOCKER_SOCK = "/var/run/docker.sock"
TIP_HEIGHT_PIN = 20261220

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


def skill_pin_height(
    tip_override: int | None = None,
    path: str | None = None,
) -> dict:
    """
    Local juniorctl skill-pin height. Never downloads. Never opens socket.
    Seals tip height from constants + trit pack. Rejects docker.sock.
    """
    if path and rejects_docker_sock(path):
        raise ValueError("docker.sock rejected")

    raw = f"{ITEM}|{RATE}|{POOL}|{TIP_HEIGHT_PIN}".encode() + PACK
    h = hashlib.sha256(raw).digest()
    # map first 4 bytes into a small positive height offset
    offset = int.from_bytes(h[:4], "little") % 1000
    height = TIP_HEIGHT_PIN + offset if tip_override is None else tip_override

    tip = hashlib.sha256(raw + str(height).encode()).hexdigest()[:16]

    return {
        "pinned": True,
        "height": height,
        "tip_height_pin": TIP_HEIGHT_PIN,
        "offset": offset,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "tip": tip,
        "seal": "local_tip_height_20261220",
        "note": "juniorctl skill-pin height; local tip-height seal; no socket; no download; no UE",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    pin = skill_pin_height()
    return {
        "ok": ac["ok"] and pin["pinned"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local tip-height seal)",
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
        "seal": "local_tip_height_20261220",
        "note": "juniorctl skill-pin height; local tip-height seal; path held; no poll; no model; no UE; additive 20261220",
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
        if not p["pinned"] or p["height"] < TIP_HEIGHT_PIN:
            errors.append(f"default pin failed: {p}")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["model_pull"] or p["ue5_launch"]:
            errors.append("pin flags mismatch")
        if not p.get("seal"):
            errors.append("missing seal")
    except Exception as e:
        errors.append(f"default pin raised: {e}")

    # Explicit override
    try:
        p = skill_pin_height(tip_override=42)
        if not p["pinned"] or p["height"] != 42:
            errors.append(f"override failed: {p}")
    except Exception as e:
        errors.append(f"override raised: {e}")

    # Reject docker.sock
    try:
        skill_pin_height(path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock in path
    try:
        skill_pin_height(path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Deterministic default
    try:
        p1 = skill_pin_height()
        p2 = skill_pin_height()
        if p1["height"] != p2["height"] or p1["tip"] != p2["tip"]:
            errors.append("not deterministic")
    except Exception as e:
        errors.append(f"determinism raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 6,
        "rate": RATE,
        "pool": POOL,
        "seal": "local_tip_height_20261220"
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="juniorctl skill-pin height (local tip-height seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
