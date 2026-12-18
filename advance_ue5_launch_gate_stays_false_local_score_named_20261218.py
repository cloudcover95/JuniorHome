#!/usr/bin/env python3
"""Advance named ROADMAP item: UE5 launch gate that stays false with local score.

Named item: Order #5 **UE5 launched** — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D. os_route.launch false until then.
Working module: gate that inspects env/watts and local platform score but always returns launch=false.
Local only. Never opens sockets. Never downloads. Rejects docker.sock.
Never boots UE. Never pulls models.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261218.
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
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
DOCKER_SOCK = "/var/run/docker.sock"
ITEM = (
    "ROADMAP Order #5 UE5 launched — JUNIOR_UE5=1 and watts>=80. "
    "Default FrameForge2D. os_route.launch false until then. "
    "Local score. Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #5 UE5 launched"
ORDER = 5
DEFAULT_SURFACE = "FrameForge2D"
WATTS_THRESHOLD = 80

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


def local_score() -> dict:
    """Local platform score. Never launches, never sockets, never downloads."""
    uname = platform.uname()
    system = uname.system.lower()
    machine = uname.machine.lower()
    # Score for Asahi/Apple Silicon readiness without launching
    is_darwin = "darwin" in system
    is_arm = "arm" in machine or "aarch64" in machine
    score = 0
    if is_darwin and is_arm:
        score = 80  # hypothetical local readiness score
    tip = hashlib.sha256(
        f"{system}|{machine}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16]
    return {
        "system": system,
        "machine": machine,
        "is_darwin": is_darwin,
        "is_arm": is_arm,
        "score": score,
        "tip": tip,
        "note": "local score only; no launch",
    }


def ue5_launch_gate(
    junior_ue5: str | None = None,
    watts: int | float | None = None,
    sock_path: str | None = None,
) -> dict:
    """
    Inspect JUNIOR_UE5, watts, and local score. Always return launch=False.
    Never boots, never sockets, never downloads.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    # Read from env if not provided
    if junior_ue5 is None:
        junior_ue5 = os.environ.get("JUNIOR_UE5", "0")
    if watts is None:
        try:
            watts = float(os.environ.get("WATTS", "0"))
        except (TypeError, ValueError):
            watts = 0.0

    env_ok = str(junior_ue5).strip() in ("1", "true", "True", "yes")
    watts_ok = isinstance(watts, (int, float)) and watts >= WATTS_THRESHOLD

    ls = local_score()
    score_ok = ls["score"] >= WATTS_THRESHOLD

    # Gate condition met but launch stays false by design
    conditions_met = env_ok and watts_ok

    tip = hashlib.sha256(
        f"UE5|{junior_ue5}|{watts}|{ls['score']}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16]

    return {
        "junior_ue5": junior_ue5,
        "watts": watts,
        "env_ok": env_ok,
        "watts_ok": watts_ok,
        "local_score": ls["score"],
        "score_ok": score_ok,
        "conditions_met": conditions_met,
        "launch": False,  # always false
        "os_route_launch": False,
        "default_surface": DEFAULT_SURFACE,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "order": ORDER,
        "tip": tip,
        "note": "gate stays closed; FrameForge2D default; local score; no boot",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    receipt = ue5_launch_gate()
    ls = local_score()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false with local score",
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
        "receipt": receipt,
        "local_score": ls,
        "note": "UE5 launch gate stays false with local score; path held; no poll; no model; no UE; additive 20261218",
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

    # Reject docker.sock
    try:
        ue5_launch_gate(sock_path=DOCKER_SOCK)
        errors.append("docker.sock sock_path should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Always launch false, even when conditions met
    try:
        r1 = ue5_launch_gate(junior_ue5="1", watts=100)
        if r1["launch"] is not False:
            errors.append("launch must stay false")
        if r1["os_route_launch"] is not False:
            errors.append("os_route_launch must stay false")
        if r1["default_surface"] != DEFAULT_SURFACE:
            errors.append("default surface wrong")
        if not r1["conditions_met"]:
            errors.append("conditions should be met for this case")
        if r1["rate"] != RATE or r1["mint"] or r1["socket"]:
            errors.append("flags mismatch")
        if "local_score" not in r1:
            errors.append("local_score missing")
    except Exception as e:
        errors.append(f"conditions-met case raised: {e}")

    # Conditions not met
    try:
        r2 = ue5_launch_gate(junior_ue5="0", watts=10)
        if r2["launch"] is not False:
            errors.append("launch must stay false when conditions not met")
        if r2["conditions_met"]:
            errors.append("conditions should not be met")
    except Exception as e:
        errors.append(f"conditions-not-met raised: {e}")

    # Env fallback (no args)
    try:
        old = os.environ.get("JUNIOR_UE5")
        os.environ["JUNIOR_UE5"] = "1"
        os.environ["WATTS"] = "90"
        r3 = ue5_launch_gate()
        if r3["launch"] is not False or not r3["conditions_met"]:
            errors.append("env fallback failed")
        if old is None:
            del os.environ["JUNIOR_UE5"]
        else:
            os.environ["JUNIOR_UE5"] = old
        if "WATTS" in os.environ:
            del os.environ["WATTS"]
    except Exception as e:
        errors.append(f"env fallback raised: {e}")

    # Invalid watts
    try:
        r4 = ue5_launch_gate(junior_ue5="1", watts="bad")
        if r4["launch"] is not False or r4["watts_ok"]:
            errors.append("invalid watts should keep launch false and watts_ok false")
    except Exception as e:
        errors.append(f"invalid watts raised: {e}")

    # Local score is local
    try:
        ls = local_score()
        if not isinstance(ls["score"], int):
            errors.append("local score not int")
        if ls["system"] not in ("linux", "darwin", "windows"):
            # Accept whatever, but ensure it's present
            pass
    except Exception as e:
        errors.append(f"local_score raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 7, "rate": RATE, "socket_opened": False, "launch": False}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate that stays false with local score")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
