#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

Additive core function. Local only.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No wrappers on path.py / chain_record.py / record_block.py.
Stdlib only. Local receipt for bind 127.0.0.1:8767. Never listens. Hard-rejects docker.sock.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from typing import Dict, Any

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
ITEM = "i2sd 127.0.0.1:8767 receipt that rejects docker.sock"
SEAL = "20261226_2010"
BIND = "127.0.0.1"
PORT = 8767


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
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("docker.sock") or "/var/run/docker.sock" in p


def local_seal() -> str:
    """Local platform.system + node seal. No network."""
    body = f"{platform.system()}|{platform.node()}|{platform.machine()}|{SEAL}|{os.getpid()}".encode()
    return hashlib.sha256(body).hexdigest()[:16]


def receipt(path: str = "", docker_sock: bool = False) -> Dict[str, Any]:
    """Local i2sd receipt. Never listens. Rejects docker.sock."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "floor", "anticon": ac, "item": ITEM}

    if docker_sock or reject_docker_sock(path):
        return {
            "ok": False,
            "reason": "docker.sock rejected",
            "item": ITEM,
            "bind": BIND,
            "port": PORT,
        }

    seal = local_seal()
    tip = hashlib.sha256(f"{BIND}:{PORT}|{RATE}|{SEAL}|{seal}".encode()).hexdigest()[:16]

    return {
        "ok": True,
        "item": ITEM,
        "bind": BIND,
        "port": PORT,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": seal,
        "hash": tip,
        "note": "i2sd userspace receipt; 127.0.0.1:8767; never listens; docker.sock rejected; path held",
    }


def selftest() -> int:
    """Run checks. Exit 0 on pass. No network. No UE. No listen. No downloads."""
    errors = []

    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags bad")

    # Good receipt
    good = receipt()
    if not good.get("ok") or good.get("bind") != BIND or good.get("port") != PORT:
        errors.append(f"good receipt failed: {good}")

    # Explicit docker_sock
    bad1 = receipt(docker_sock=True)
    if bad1.get("ok") or "docker.sock" not in str(bad1.get("reason", "")):
        errors.append(f"docker_sock flag not rejected: {bad1}")

    # Path with docker.sock
    bad2 = receipt(path="/var/run/docker.sock")
    if bad2.get("ok") or "docker.sock" not in str(bad2.get("reason", "")):
        errors.append(f"docker.sock path not rejected: {bad2}")

    # Seal stable in process
    s1 = local_seal()
    s2 = local_seal()
    if s1 != s2 or len(s1) != 16:
        errors.append("seal not stable")

    # Hash present and distinct from empty
    if not good.get("hash") or len(good["hash"]) != 16:
        errors.append("hash missing")

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "ok": True,
        "selftest": "pass",
        "sample_hash": good["hash"],
        "bind": good["bind"],
        "port": good["port"],
        "seal": good["seal"],
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv or "-t" in sys.argv:
        sys.exit(selftest())
    # Default: emit local receipt (no listen)
    out = receipt()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
