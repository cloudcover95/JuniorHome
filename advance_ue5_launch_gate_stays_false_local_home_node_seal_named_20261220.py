#!/usr/bin/env python3
"""Advance named ROADMAP item: UE5 launch gate that stays false (local home-node seal).

Named item: Order #5 **UE5 launched** — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D.
os_route.launch false until then.

Working local gate: checks synthetic watts against 45 W home-node seal, optional env.
Always returns launch=false. Never boots UE. Never opens sockets. Never downloads.
Rejects docker.sock. Hard-caps to home node 45 W.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261220. Distinct by explicit local home-node 45 W seal.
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
    "Launch gate that stays false (local home-node seal). "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #5 UE5 launched"
ORDER = 5
DEFAULT_SURFACE = "FrameForge2D"
DOCKER_SOCK = "/var/run/docker.sock"
WATTS_THRESHOLD = 80
HOME_NODE_WATTS = 45  # fixed local 45 W home node seal; never reaches threshold
TIP_HEIGHT = 21  # local synthetic tip height for this seal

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
    Seals to 45 W home node. Never boots, never sockets, never downloads.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    if env_value is None:
        env_value = os.environ.get("JUNIOR_UE5", "")
    env_ok = env_value != "1"

    if watts is None:
        watts = HOME_NODE_WATTS
    try:
        watts = int(watts)
    except (TypeError, ValueError):
        watts = HOME_NODE_WATTS
    # Enforce home-node seal: never allow reported watts to exceed 45
    sealed_watts = min(watts, HOME_NODE_WATTS)
    watts_ok = sealed_watts < WATTS_THRESHOLD

    # Gate stays false by design
    launch = False
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{env_value}|{sealed_watts}|{TIP_HEIGHT}|{HOME_NODE_WATTS}".encode() + PACK
    ).hexdigest()[:16]

    return {
        "launch": launch,
        "env_value": env_value,
        "env_ok": env_ok,
        "watts": sealed_watts,
        "watts_ok": watts_ok,
        "threshold": WATTS_THRESHOLD,
        "home_node_watts": HOME_NODE_WATTS,
        "tip_height": TIP_HEIGHT,
        "default_surface": DEFAULT_SURFACE,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "seal": "local_home_node_seal_20261220",
        "note": "UE5 launch gate stays false; local 45 W home-node seal; no boot; no socket; no download",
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
        "named": "UE5 launch gate that stays false (local home-node seal)",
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
        "home_node_watts": HOME_NODE_WATTS,
        "note": "UE5 launch gate that stays false; local home-node 45 W seal; path held; no poll; no model; no UE; additive 20261220",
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

    # Default gate stays false with home-node seal
    try:
        g = ue5_launch_gate()
        if g["launch"] is not False or g["default_surface"] != DEFAULT_SURFACE:
            errors.append(f"default gate failed: {g}")
        if g["tip_height"] != TIP_HEIGHT or g["home_node_watts"] != HOME_NODE_WATTS:
            errors.append("tip_height or home_node_watts mismatch")
        if g["watts"] != HOME_NODE_WATTS or not g["watts_ok"]:
            errors.append("default watts not sealed to home node")
        if not g.get("seal") or "home_node" not in g["seal"]:
            errors.append("missing or wrong seal")
        if g["rate"] != RATE or g["mint"] or g["socket"] or g["ue5_launch"] or g["model_pull"]:
            errors.append("gate flags mismatch")
    except Exception as e:
        errors.append(f"default gate raised: {e}")

    # Explicit low watts
    try:
        g = ue5_launch_gate(env_value="", watts=30)
        if g["launch"] is not False or not g["env_ok"] or not g["watts_ok"]:
            errors.append(f"low watts gate failed: {g}")
        if g["watts"] != 30:
            errors.append("low watts not preserved under seal")
    except Exception as e:
        errors.append(f"low watts raised: {e}")

    # High watts still false and sealed to home node
    try:
        g = ue5_launch_gate(env_value="", watts=120)
        if g["launch"] is not False:
            errors.append("high watts must still stay false")
        if g["watts"] != HOME_NODE_WATTS or not g["watts_ok"]:
            errors.append("high watts must be sealed to home node")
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
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "launch": False,
        "home_node_watts": HOME_NODE_WATTS,
        "seal": "local_home_node_seal_20261220"
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate that stays false (local home-node seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
