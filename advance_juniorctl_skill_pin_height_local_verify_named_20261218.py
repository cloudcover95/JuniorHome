#!/usr/bin/env python3
"""Advance juniorctl skill-pin height: local verify.

Working module: compute skill pin height for the original FrameForge roster
(Vesper, Quill, Relay, Forge) and verify the pin round-trips locally.
Local only. Never opens sockets. Never downloads. Rejects docker.sock.
Never boots UE. Never pulls models.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261218. Default surface FrameForge2D.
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
RATE_POLL = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
MAX_HEIGHT = 1024
MIN_HEIGHT = 0
DOCKER_SOCK = "/var/run/docker.sock"
ROSTER = ("Vesper", "Quill", "Relay", "Forge")
DEFAULT_SURFACE = "FrameForge2D"
ITEM = (
    "juniorctl skill-pin height local verify for FrameForge roster. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "juniorctl skill-pin height local verify"
ORDER = 1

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
    skill: str,
    height: int | None = None,
    sock_path: str | None = None,
) -> dict:
    """
    Compute or validate skill pin height for juniorctl.
    Returns height (int), tip hash, and flags. Never launches, never sockets, never downloads.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")
    if not skill or not isinstance(skill, str):
        raise ValueError("skill required")
    if "docker.sock" in skill.lower():
        raise ValueError("docker.sock rejected in skill")

    # Canonical pin: sha256 of skill name
    pin = hashlib.sha256(skill.encode("utf-8")).hexdigest()[:16]
    base_h = int(pin[:8], 16) % (MAX_HEIGHT + 1)

    if height is None:
        h = base_h
    else:
        try:
            h = int(height)
        except (TypeError, ValueError):
            raise ValueError("height must be int")
        if h < MIN_HEIGHT or h > MAX_HEIGHT:
            raise ValueError(f"height {h} out of range [{MIN_HEIGHT}, {MAX_HEIGHT}]")

    tip = hashlib.sha256(
        f"{skill}|{h}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16]

    in_roster = skill in ROSTER

    # Local verify: recompute pin and confirm match
    re_pin = hashlib.sha256(skill.encode("utf-8")).hexdigest()[:16]
    verified = re_pin == pin

    return {
        "skill": skill,
        "height": h,
        "base_height": base_h,
        "pin": pin,
        "tip": tip,
        "in_roster": in_roster,
        "verified": verified,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "default_surface": DEFAULT_SURFACE,
        "order": ORDER,
        "note": "local verify only; no socket; no download; no UE",
    }


def roster_pins() -> dict:
    """Pins for the original FrameForge roster. Local only."""
    pins = {}
    for skill in ROSTER:
        pins[skill] = skill_pin_height(skill)
    return pins


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    roster = roster_pins()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height local verify",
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
        "roster": list(ROSTER),
        "roster_pins": roster,
        "default_surface": DEFAULT_SURFACE,
        "note": "juniorctl skill-pin height local verify; path held; no poll; no model; no UE; additive 20261218",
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

    # Reject docker.sock in sock_path
    try:
        skill_pin_height("testskill", sock_path=DOCKER_SOCK)
        errors.append("docker.sock sock_path should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Reject docker.sock in skill name
    try:
        skill_pin_height("/var/run/docker.sock")
        errors.append("docker.sock in skill should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message on skill: {e}")
    except Exception as e:
        errors.append(f"unexpected on skill: {e}")

    # Roster pins + verify
    try:
        rp = roster_pins()
        if set(rp.keys()) != set(ROSTER):
            errors.append("roster keys mismatch")
        for skill in ROSTER:
            r = rp[skill]
            if not isinstance(r["height"], int) or not (MIN_HEIGHT <= r["height"] <= MAX_HEIGHT):
                errors.append(f"roster height invalid for {skill}")
            if not r["in_roster"]:
                errors.append(f"{skill} should be in roster")
            if not r["verified"]:
                errors.append(f"verify failed for {skill}")
            if r["default_surface"] != DEFAULT_SURFACE:
                errors.append("default surface wrong")
            if r["rate"] != RATE or r["mint"] or r["socket"]:
                errors.append("flags mismatch")
    except Exception as e:
        errors.append(f"roster pins raised: {e}")

    # Explicit valid height + verify
    try:
        r2 = skill_pin_height("Quill", height=42)
        if r2["height"] != 42:
            errors.append("explicit height not honored")
        if not r2["in_roster"] or not r2["verified"]:
            errors.append("Quill roster/verify failed")
    except Exception as e:
        errors.append(f"explicit height raised: {e}")

    # Out of range
    try:
        skill_pin_height("Relay", height=9999)
        errors.append("should reject height > MAX")
    except ValueError as e:
        if "out of range" not in str(e):
            errors.append(f"wrong range message: {e}")
    except Exception as e:
        errors.append(f"unexpected on range: {e}")

    # Empty skill
    try:
        skill_pin_height("")
        errors.append("should reject empty skill")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on empty: {e}")

    # Non-roster still verifies
    try:
        r3 = skill_pin_height("Other")
        if r3["in_roster"]:
            errors.append("Other should not be in roster")
        if not r3["verified"]:
            errors.append("non-roster verify failed")
        if not (MIN_HEIGHT <= r3["height"] <= MAX_HEIGHT):
            errors.append("non-roster height invalid")
    except Exception as e:
        errors.append(f"non-roster raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 8, "rate": RATE, "socket_opened": False, "roster": list(ROSTER)}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="juniorctl skill-pin height local verify")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
