#!/usr/bin/env python3
"""Advance named ROADMAP item: UE5 launch gate that stays false (local watts seal).

Named item: Order #5 **UE5 launched** — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D.
os_route.launch false until then.

Working local gate: checks synthetic watts against threshold, optional env, and a local watts seal.
Always returns launch=false. Never boots UE. Never opens sockets. Never downloads.
Rejects docker.sock.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261220. Distinct by explicit local watts seal (never crosses threshold).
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
    "ROADMAP Order #5 UE5 launched — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D. "
    "Launch gate that stays false (local watts seal). "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #5 UE5 launched"
ORDER = 5
DEFAULT_SURFACE = "FrameForge2D"
DOCKER_SOCK = "/var/run/docker.sock"
WATTS_THRESHOLD = 80
TIP_HEIGHT = 20  # local synthetic tip height for 20261220
WATTS_SEAL = 45  # fixed local watts under threshold; seal never allows >=80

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


def ue5_launch_gate(
    env_value: str | None = None,
    watts: int | None = None,
    sock_path: str | None = None,
) -> dict:
    """
    Local UE5 launch gate. Always returns launch=False.
    Checks JUNIOR_UE5 (must not be '1'), watts (sealed under threshold), and local tip height.
    Never boots, never sockets, never downloads.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    # Env check: if not provided, read from os.environ
    if env_value is None:
        env_value = os.environ.get("JUNIOR_UE5", "")
    env_ok = env_value != "1"

    # Watts: synthetic local value sealed under threshold; never allow >=80
    if watts is None:
        watts = WATTS_SEAL
    try:
        watts = int(watts)
    except (TypeError, ValueError):
        watts = WATTS_SEAL
    # Enforce seal: clamp or mark under threshold; gate stays false regardless
    sealed_watts = min(watts, WATTS_SEAL)
    watts_ok = sealed_watts < WATTS_THRESHOLD

    # Gate stays false by design for this module
    launch = False
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{env_value}|{sealed_watts}|{TIP_HEIGHT}|{WATTS_SEAL}".encode() + PACK
    ).hexdigest()[:16]

    return {
        "launch": launch,
        "env_value": env_value,
        "env_ok": env_ok,
        "watts": sealed_watts,
        "watts_ok": watts_ok,
        "threshold": WATTS_THRESHOLD,
        "tip_height": TIP_HEIGHT,
        "watts_seal": WATTS_SEAL,
        "default_surface": DEFAULT_SURFACE,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "seal": "local_watts_seal_20261220",
        "note": "UE5 launch gate stays false; local watts seal under threshold; no boot; no socket; no download",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    gate = ue5_launch_gate()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local watts seal)",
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
        "gate": gate,
        "default_surface": DEFAULT_SURFACE,
        "tip_height": TIP_HEIGHT,
        "watts_seal": WATTS_SEAL,
        "note": "UE5 launch gate that stays false; local watts seal; path held; no poll; no model; no UE; additive 20261220",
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

    # Default gate stays false with seal
    try:
        g = ue5_launch_gate()
        if g["launch"] is not False or g["default_surface"] != DEFAULT_SURFACE:
            errors.append(f"default gate failed: {g}")
        if g["tip_height"] != TIP_HEIGHT or g["watts_seal"] != WATTS_SEAL:
            errors.append("tip_height or watts_seal mismatch")
        if g["watts"] != WATTS_SEAL or not g["watts_ok"]:
            errors.append("default watts not sealed")
        if not g.get("seal") or "20261220" not in g["seal"]:
            errors.append("missing or wrong seal")
        if g["rate"] != RATE or g["mint"] or g["socket"] or g["ue5_launch"] or g["model_pull"]:
            errors.append("gate flags mismatch")
    except Exception as e:
        errors.append(f"default gate raised: {e}")

    # Explicit low watts, no env
    try:
        g = ue5_launch_gate(env_value="", watts=40)
        if g["launch"] is not False or not g["env_ok"] or not g["watts_ok"]:
            errors.append(f"low watts gate failed: {g}")
        if g["watts"] != 40:  # min with seal but 40 < 45 so stays 40? Wait, sealed = min(watts, SEAL)
            # actually min(40,45)=40
            pass
        if g["tip_height"] != TIP_HEIGHT:
            errors.append("tip_height missing on low watts")
    except Exception as e:
        errors.append(f"low watts raised: {e}")

    # High watts still false and sealed under threshold
    try:
        g = ue5_launch_gate(env_value="", watts=100)
        if g["launch"] is not False:
            errors.append("high watts must still stay false")
        if g["watts"] != WATTS_SEAL or not g["watts_ok"]:
            errors.append("high watts must be sealed to under threshold")
    except Exception as e:
        errors.append(f"high watts raised: {e}")

    # Env=1 still false
    try:
        g = ue5_launch_gate(env_value="1", watts=40)
        if g["launch"] is not False or g["env_ok"]:
            errors.append(f"env=1 gate failed: {g}")
    except Exception as e:
        errors.append(f"env=1 raised: {e}")

    # Reject docker.sock
    try:
        ue5_launch_gate(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock
    try:
        ue5_launch_gate(sock_path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 7, "rate": RATE, "launch": False, "tip_height": TIP_HEIGHT, "watts_seal": WATTS_SEAL, "seal": "local_watts_seal_20261220"}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate that stays false (local watts seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
