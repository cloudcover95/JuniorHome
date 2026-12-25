#!/usr/bin/env python3
"""UE5 launch gate that stays false.

ROADMAP Order #5. Gate evaluates JUNIOR_UE5=1 and watts>=80 but always returns launch=false.
Never boots UE. Additive. Stdlib only.
Rate 0.05. Pool held. mint false. socket false. No model pull.
Hard-rejects docker.sock. Local hour seal only. Does not wrap path.py / chain_record.py / record_block.py.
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
UE5_LAUNCH = False  # stays false
MODEL_PULL = False
BIND = "127.0.0.1"
WATTS_MIN = 80
HOUR_SEAL = "20261225_2011"

_ENC = {0: 0, 1: 1, -1: 2}
TRIT_PACK = (1, 0, -1, 1, 0, -1)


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
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("docker.sock")


def watts() -> int:
    raw = os.environ.get("JUNIOR_WATTS", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def launch_allowed(env_ue5: str | None = None, w: int | None = None) -> bool:
    if env_ue5 is None:
        env_ue5 = os.environ.get("JUNIOR_UE5", "")
    if w is None:
        w = watts()
    return env_ue5 == "1" and w >= WATTS_MIN


def gate(extra_path: str = "") -> dict:
    """Return gate state. Launch always false."""
    ac = anticon()
    if reject_docker_sock(extra_path):
        return {
            "ok": False,
            "launch": False,
            "reason": "docker.sock rejected",
            "anticon": ac,
        }
    allowed = launch_allowed()
    launch = False  # hard stay-false
    body = f"ue5-gate|{HOUR_SEAL}|{RATE}|{POOL}|{allowed}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": ac["ok"] and not launch,
        "launch": launch,
        "allowed_by_conditions": allowed,
        "ue5_env": os.environ.get("JUNIOR_UE5") == "1",
        "watts": watts(),
        "watts_min": WATTS_MIN,
        "default_surface": "FrameForge2D",
        "os_route_launch": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "hour_seal": HOUR_SEAL,
        "tip": tip,
        "anticon": ac,
        "note": "UE5 launch gate stays false; no UE boot; conditions checked only; local seal",
    }


def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon: {ac}")

    # docker.sock reject
    bad = gate("/var/run/docker.sock")
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad}")

    # default: launch false
    old_ue5 = os.environ.pop("JUNIOR_UE5", None)
    old_w = os.environ.pop("JUNIOR_WATTS", None)
    try:
        g0 = gate()
        if g0.get("launch") is not False or not g0.get("ok"):
            errors.append(f"default not false: {g0}")

        # conditions met, still false
        os.environ["JUNIOR_UE5"] = "1"
        os.environ["JUNIOR_WATTS"] = "100"
        g1 = gate()
        if g1.get("launch") is not False or not g1.get("allowed_by_conditions"):
            errors.append(f"conditions not forced false: {g1}")

        # env only
        os.environ["JUNIOR_WATTS"] = "10"
        g2 = gate()
        if g2.get("launch") or g2.get("allowed_by_conditions"):
            errors.append("env only not rejected")

        # watts only
        os.environ.pop("JUNIOR_UE5", None)
        os.environ["JUNIOR_WATTS"] = "200"
        g3 = gate()
        if g3.get("launch") or g3.get("allowed_by_conditions"):
            errors.append("watts only not rejected")

        # determinism
        g4 = gate()
        if g4.get("tip") != g0.get("tip") or g4.get("launch") is not False:
            errors.append("not deterministic or launch flipped")
    finally:
        if old_ue5 is not None:
            os.environ["JUNIOR_UE5"] = old_ue5
        else:
            os.environ.pop("JUNIOR_UE5", None)
        if old_w is not None:
            os.environ["JUNIOR_WATTS"] = old_w
        else:
            os.environ.pop("JUNIOR_WATTS", None)

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1

    sample = gate()
    print(json.dumps({
        "ok": True,
        "selftest": "pass",
        "launch": False,
        "tip": sample["tip"],
        "hour_seal": HOUR_SEAL,
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
    }, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="UE5 launch gate (stays false)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    out = gate()
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
