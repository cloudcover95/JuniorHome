#!/usr/bin/env python3
"""Advance named ROADMAP item: UE5 launch gate that stays false (local FrameForge2D default seal).

Named item: UE5 launched — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D.
os_route.launch false until then. Gate always stays false. No UE boot.
Seals the default surface under local hash. Rejects docker.sock.

Working local gate: always False. Never launches. Never opens sockets.
Hard-rejects docker.sock. Default surface FrameForge2D.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261221. Distinct by explicit local FrameForge2D default seal.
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
    "UE5 launch gate that stays false (local FrameForge2D default seal). "
    "Gate remains false until JUNIOR_UE5=1 and watts>=80. Default FrameForge2D. "
    "Seals default surface from local state only. Rejects docker.sock. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md UE5 launched"
ORDER = 5
DOCKER_SOCK = "/var/run/docker.sock"
WATTS_MIN = 80
ENV_UE5 = "JUNIOR_UE5"
ENV_WATTS = "JUNIOR_WATTS"
DEFAULT_SURFACE = "FrameForge2D"
SEAL_TAG = "local_frameforge2d_default_seal_20261221"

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
    env: dict | None = None,
    sock_path: str | None = None,
) -> dict:
    """
    Local UE5 launch gate. Always stays false. Never launches UE5.
    Rejects docker.sock. Seals default FrameForge2D surface from local state only.
    Never opens sockets.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    env = env if env is not None else os.environ
    ue5_raw = (env.get(ENV_UE5) or "").strip()
    watts_raw = (env.get(ENV_WATTS) or "").strip()
    try:
        watts = float(watts_raw) if watts_raw else 0.0
    except ValueError:
        watts = 0.0
    ue5_set = ue5_raw == "1"
    watts_ok = watts >= WATTS_MIN
    launch = False  # always false; gate stays closed
    default_surface = DEFAULT_SURFACE

    material = f"{launch}|{default_surface}|{ue5_set}|{watts_ok}|frameforge2d_seal".encode() + PACK
    surface_seal = hashlib.sha256(material).hexdigest()[:16]

    return {
        "gated": True,
        "launch": launch,
        "default_surface": default_surface,
        "ue5_set": ue5_set,
        "watts": watts,
        "watts_ok": watts_ok,
        "surface_seal": surface_seal,
        "never_launches": True,
        "ue5_boot": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "seal": SEAL_TAG,
        "note": "UE5 launch gate stays false; local FrameForge2D default seal; no socket; no boot; additive 20261221",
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
        "named": "UE5 launch gate that stays false (local FrameForge2D default seal)",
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
        "seal": SEAL_TAG,
        "note": "UE5 launch gate that stays false; local FrameForge2D default seal; path held; no poll; no model; no UE; additive 20261221",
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

    # Default gate
    try:
        g = ue5_launch_gate()
        if g["launch"] is not False or g["ue5_boot"] is not False or not g["never_launches"]:
            errors.append(f"default gate failed: {g}")
        if g["default_surface"] != DEFAULT_SURFACE:
            errors.append("default surface mismatch")
        if not g["surface_seal"] or len(g["surface_seal"]) != 16:
            errors.append("surface_seal invalid")
        if g.get("seal") != SEAL_TAG:
            errors.append("missing or wrong seal")
        if g["rate"] != RATE or g["mint"] or g["socket"] or g["model_pull"] or g["ue5_launch"]:
            errors.append("gate flags mismatch")
    except Exception as e:
        errors.append(f"default gate raised: {e}")

    # High env still false
    try:
        high = ue5_launch_gate(env={ENV_UE5: "1", ENV_WATTS: "120"})
        if high["launch"] is not False or high["ue5_boot"] is not False:
            errors.append(f"high env should stay false: {high}")
        if not high["watts_ok"] or not high["ue5_set"]:
            errors.append("high env detection failed")
    except Exception as e:
        errors.append(f"high env raised: {e}")

    # Low env
    try:
        low = ue5_launch_gate(env={ENV_UE5: "1", ENV_WATTS: "40"})
        if low["launch"] is not False or low["watts_ok"]:
            errors.append(f"low env should stay false: {low}")
    except Exception as e:
        errors.append(f"low env raised: {e}")

    # Reject docker.sock
    try:
        ue5_launch_gate(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock in path
    try:
        ue5_launch_gate(sock_path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Seal stability
    try:
        g1 = ue5_launch_gate()
        g2 = ue5_launch_gate()
        if g1["surface_seal"] != g2["surface_seal"]:
            errors.append("surface_seal not stable")
    except Exception as e:
        errors.append(f"stability raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "launch": False,
        "default_surface": DEFAULT_SURFACE,
        "seal": SEAL_TAG
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate that stays false (local FrameForge2D default seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
