#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

Additive advance for ROADMAP #3. Local only.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No docker.sock. No wrappers.
"""
from __future__ import annotations

import hashlib
import json
import sys
from typing import Dict, Any

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
BIND = "127.0.0.1"
PORT = 8767
ITEM = "i2sd 127.0.0.1:8767 receipt"

def anticon() -> Dict[str, Any]:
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
    if PORT != 8767:
        bad.append("port")
    return {"ok": not bad, "reject": bad}

def reject_docker_sock(path: str) -> bool:
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("docker.sock")

def receipt(prev: str = "0" * 16, path: str = "", docker_sock: bool = False) -> Dict[str, Any]:
    """Local receipt for i2sd bind. Rejects docker.sock. Never listens."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "floor", "anticon": ac, "item": ITEM}

    if docker_sock or reject_docker_sock(path):
        return {
            "ok": False,
            "reason": "docker.sock rejected",
            "item": ITEM,
            "bind": f"{BIND}:{PORT}",
        }

    body = f"{prev}|{BIND}:{PORT}|{RATE}|{POOL}".encode()
    tip = hashlib.sha256(body).hexdigest()
    return {
        "ok": True,
        "item": ITEM,
        "bind": f"{BIND}:{PORT}",
        "port": PORT,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "docker_sock": False,
        "tip": tip[:16],
        "anticon": ac,
        "note": "i2sd receipt; path held; no listen; no docker.sock; no model; no UE",
    }

def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon: {ac}")

    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags bad")

    good = receipt()
    if not good.get("ok") or good.get("bind") != "127.0.0.1:8767" or good.get("rate") != 0.05:
        errors.append(f"good receipt failed: {good}")

    bad = receipt(docker_sock=True)
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        errors.append(f"docker_sock not rejected: {bad}")

    bad2 = receipt(path="/var/run/docker.sock")
    if bad2.get("ok"):
        errors.append("path docker.sock not rejected")

    # Determinism
    g2 = receipt()
    if g2.get("tip") != good.get("tip"):
        errors.append("not deterministic")

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "ok": True,
        "selftest": "pass",
        "sample_tip": good["tip"],
        "bind": good["bind"],
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
    }, indent=2))
    return 0

if __name__ == "__main__":
    if "--selftest" in sys.argv or "-t" in sys.argv:
        sys.exit(selftest())
    print(json.dumps(receipt(), indent=2))
    sys.exit(0)
