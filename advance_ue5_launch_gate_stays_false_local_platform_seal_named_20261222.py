#!/usr/bin/env python3
"""Advance named ROADMAP item: UE5 launch gate that stays false (local platform seal).

Named item: UE5 launch gate that stays false.
Working module: local env-watts gate probe with platform seal. Gate remains false.
Never launches UE5. Never downloads. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261222. Distinct by explicit local platform.system + machine seal.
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
WATTS_MIN = 80
ENV_UE5 = "JUNIOR_UE5"
ENV_WATTS = "JUNIOR_WATTS"
ITEM = (
    "UE5 launch gate that stays false. "
    "Local platform seal. Gate remains false until JUNIOR_UE5=1 and watts>=80. "
    "Default FrameForge2D. Never launches. Never downloads. Never opens socket. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, -1, 0, 1, 0, -1)
SOURCE = "UE5 launch gate that stays false"
ORDER = 5
DOCKER_SOCK = "/var/run/docker.sock"
PLATFORM_SEAL_TAG = "local_platform_seal_20261222"
DAY = "2026-12-22"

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


def gate_state(env=None, sock_path: str | None = None) -> dict:
    """
    Local probe only. Gate stays false. Never launches UE5.
    Rejects docker.sock. Local platform seal. No network.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    env = os.environ if env is None else env
    ue5_raw = (env.get(ENV_UE5) or "").strip()
    watts_raw = (env.get(ENV_WATTS) or "").strip()
    try:
        watts = float(watts_raw) if watts_raw else 0.0
    except ValueError:
        watts = 0.0
    ue5_set = ue5_raw == "1"
    watts_ok = watts >= WATTS_MIN
    launch = False  # always false; gate stays closed

    system = platform.system() or "unknown"
    machine = platform.machine() or "unknown"
    # Local seal material: platform + gate state, no network
    material = f"{system}|{machine}|launch=False|watts_min={WATTS_MIN}|platform_seal".encode() + PACK
    platform_seal = hashlib.sha256(material).hexdigest()[:16]

    return {
        "env_ue5": ENV_UE5,
        "env_watts": ENV_WATTS,
        "ue5_set": ue5_set,
        "watts": watts,
        "watts_ok": watts_ok,
        "launch": launch,
        "reason": "gate stays false until JUNIOR_UE5=1 and watts>=80; default FrameForge2D",
        "ue5_boot": False,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "default_surface": "FrameForge2D",
        "system": system,
        "machine": machine,
        "platform_seal": platform_seal,
        "downloaded": False,
        "docker_sock_rejected": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "seal": PLATFORM_SEAL_TAG,
        "note": "UE5 launch gate stays false; local platform seal; no download; no socket; no UE; additive 20261222",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    gate = gate_state()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local platform seal)",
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
        "seal": PLATFORM_SEAL_TAG,
        "note": "UE5 launch gate that stays false with local platform seal; path held; no poll; no model; no UE; additive 20261222",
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

    # Default gate: stays false
    try:
        g = gate_state({})
        if g["launch"] is not False or g["ue5_boot"] is not False:
            errors.append(f"gate should stay false: {g}")
        if not g["platform_seal"] or len(g["platform_seal"]) != 16:
            errors.append("platform_seal invalid")
        if not g["system"] or not g["machine"]:
            errors.append("missing platform fields")
        if g.get("seal") != PLATFORM_SEAL_TAG:
            errors.append("missing or wrong seal")
        if g["rate"] != RATE or g["mint"] or g["socket"] or g["model_pull"] or g["downloaded"]:
            errors.append("gate flags mismatch")
        if g["default_surface"] != "FrameForge2D":
            errors.append("default surface wrong")
        if not g["docker_sock_rejected"]:
            errors.append("docker flag")
    except Exception as e:
        errors.append(f"default gate raised: {e}")

    # Even with high env, gate stays false
    try:
        high = gate_state({ENV_UE5: "1", ENV_WATTS: "120"})
        if high["launch"] is not False or high["ue5_boot"] is not False:
            errors.append("high env should still keep launch false")
        if not high["watts_ok"] or not high["ue5_set"]:
            errors.append("high env detection failed")
    except Exception as e:
        errors.append(f"high env raised: {e}")

    # Low watts
    try:
        low = gate_state({ENV_UE5: "1", ENV_WATTS: "40"})
        if low["launch"] is not False or low["watts_ok"]:
            errors.append("low watts should keep false and not ok")
    except Exception as e:
        errors.append(f"low env raised: {e}")

    # Reject docker.sock
    try:
        gate_state(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock
    try:
        gate_state(sock_path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Seal stability
    try:
        g1 = gate_state()
        g2 = gate_state()
        if g1["platform_seal"] != g2["platform_seal"]:
            errors.append("platform_seal not stable")
    except Exception as e:
        errors.append(f"seal raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 6,
        "rate": RATE,
        "launch": False,
        "seal": PLATFORM_SEAL_TAG,
        "default_surface": "FrameForge2D"
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate that stays false (local platform seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
