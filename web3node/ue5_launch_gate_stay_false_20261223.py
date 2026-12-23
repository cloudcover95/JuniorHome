#!/usr/bin/env python3
"""UE5 launch gate that stays false. Additive seal 20261223.

Stays false. Checks conditions (JUNIOR_UE5=1 and watts>=80) but never sets launch true and never boots UE.
Default surface FrameForge2D. os_route.launch remains false.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Rejects docker.sock paths if passed.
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
UE5_LAUNCH = False  # gate stays false
MODEL_PULL = False
BIND = "127.0.0.1"
WATTS_MIN = 80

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


TRIT_PACK = (1, 0, -1, 1, 0, -1)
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
    return "docker.sock" in p or p.endswith("/var/run/docker.sock") or p.endswith("docker.sock")


def watts() -> int:
    """Local watts probe. Never boots. Returns 0 if unknown."""
    raw = os.environ.get("JUNIOR_WATTS", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def launch_allowed(env_ue5: str | None = None, w: int | None = None) -> bool:
    """Gate: true only if JUNIOR_UE5=1 AND watts >= 80. Still never launches."""
    if env_ue5 is None:
        env_ue5 = os.environ.get("JUNIOR_UE5", "")
    if w is None:
        w = watts()
    return env_ue5 == "1" and w >= WATTS_MIN


def gate(extra: str = "") -> dict:
    """Return the gate state. Launch remains false. Rejects docker.sock in extra."""
    ac = anticon()
    if reject_docker_sock(extra):
        return {
            "ok": False,
            "launch": False,
            "reason": "docker.sock rejected",
            "rate": RATE,
            "pool": POOL,
            "mint": MINT,
            "socket": SOCKET,
            "model_pull": MODEL_PULL,
            "anticon": ac,
        }
    allowed = launch_allowed()
    # Hard stay-false: even if conditions met, this module does not set launch true.
    launch = False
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
        "anticon": ac,
        "note": "UE5 launch gate stays false; no UE boot; conditions checked only; additive 20261223",
    }


def selftest() -> dict:
    """Verify gate stays false and correctly evaluates conditions without booting."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "anticon", "reject": ac["reject"]}

    # default: no env, watts 0 -> allowed false, launch false
    old_ue5 = os.environ.pop("JUNIOR_UE5", None)
    old_w = os.environ.pop("JUNIOR_WATTS", None)
    try:
        g0 = gate()
        if g0["launch"] or g0["allowed_by_conditions"] or not g0["ok"]:
            return {"ok": False, "reason": "default not false", "got": g0}

        # conditions met but launch still false
        os.environ["JUNIOR_UE5"] = "1"
        os.environ["JUNIOR_WATTS"] = "100"
        g1 = gate()
        if g1["launch"] or not g1["allowed_by_conditions"] or not g1["ok"]:
            return {"ok": False, "reason": "conditions met but launch not forced false", "got": g1}

        # env only
        os.environ["JUNIOR_WATTS"] = "10"
        g2 = gate()
        if g2["launch"] or g2["allowed_by_conditions"]:
            return {"ok": False, "reason": "env only not rejected"}

        # watts only
        os.environ.pop("JUNIOR_UE5", None)
        os.environ["JUNIOR_WATTS"] = "200"
        g3 = gate()
        if g3["launch"] or g3["allowed_by_conditions"]:
            return {"ok": False, "reason": "watts only not rejected"}

        # docker.sock rejection
        g_bad = gate(extra="/var/run/docker.sock")
        if g_bad.get("ok") or "docker.sock" not in str(g_bad.get("reason", "")):
            return {"ok": False, "reason": "docker.sock not rejected", "got": g_bad}

        tip = hashlib.sha256(
            f"ue5-launch-gate-stay-false-20261223|{RATE}|{POOL}".encode() + PACK
        ).hexdigest()[:16]
        return {
            "ok": True,
            "tip": tip,
            "launch": False,
            "rate": RATE,
            "pool": POOL,
            "mint": MINT,
            "socket": SOCKET,
            "model_pull": False,
            "note": "UE5 launch gate stays false; conditions evaluated; no UE boot; rejects docker.sock; additive 20261223",
        }
    finally:
        if old_ue5 is not None:
            os.environ["JUNIOR_UE5"] = old_ue5
        else:
            os.environ.pop("JUNIOR_UE5", None)
        if old_w is not None:
            os.environ["JUNIOR_WATTS"] = old_w
        else:
            os.environ.pop("JUNIOR_WATTS", None)


def main() -> int:
    ap = argparse.ArgumentParser(description="UE5 launch gate that stays false (additive 20261223)")
    ap.add_argument("--selftest", action="store_true", help="run self-test and exit")
    ap.add_argument("--extra", default="", help="extra string (rejects docker.sock)")
    args = ap.parse_args()
    if args.selftest:
        out = selftest()
        print(json.dumps(out, indent=2))
        return 0 if out["ok"] else 1
    out = gate(args.extra)
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
