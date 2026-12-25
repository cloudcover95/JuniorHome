#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

Additive core function for ROADMAP #3. Local only.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No wrappers on path.py / chain_record.py / record_block.py.
Stdlib only. Rejects any docker.sock path. Never listens.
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

TRIT_PACK = (1, 0, -1, 1, 0, -1)
_ENC = {0: 0, 1: 1, -1: 2}


def pack_trits(trits) -> bytes:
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


PACKED = pack_trits(TRIT_PACK)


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
    return "docker.sock" in p or p.endswith("docker.sock") or "/var/run/docker.sock" in p


def receipt(prev: str = "0" * 16, path: str = "", docker_sock: bool = False) -> Dict[str, Any]:
    """Produce i2sd receipt. Rejects docker.sock. Local bind only."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "floor", "anticon": ac, "item": ITEM}

    if docker_sock or reject_docker_sock(path) or reject_docker_sock(prev):
        return {
            "ok": False,
            "reason": "docker.sock rejected",
            "item": ITEM,
            "bind": f"{BIND}:{PORT}",
        }

    body = f"{prev}|{BIND}:{PORT}|{RATE}|{POOL}".encode() + PACKED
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
        "hash": tip[:16],
        "full_tip": tip,
        "prev": prev,
        "anticon": ac,
        "trit_pack": list(TRIT_PACK),
        "note": "i2sd 127.0.0.1:8767 receipt; rejects docker.sock; path held; no listen; no model; no UE",
    }


def selftest() -> int:
    """Run checks. Exit 0 on pass. No network. No UE. No downloads."""
    errors = []

    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags bad")

    # Good receipt
    good = receipt()
    if not good.get("ok") or good.get("bind") != "127.0.0.1:8767" or good.get("rate") != 0.05:
        errors.append(f"good receipt failed: {good}")

    # docker.sock rejection
    bad1 = receipt(path="/var/run/docker.sock")
    if bad1.get("ok") or "docker.sock" not in str(bad1.get("reason", "")):
        errors.append(f"path docker.sock not rejected: {bad1}")

    bad2 = receipt(docker_sock=True)
    if bad2.get("ok") or "docker.sock" not in str(bad2.get("reason", "")):
        errors.append(f"flag docker.sock not rejected: {bad2}")

    bad3 = receipt(prev="something/docker.sock")
    if bad3.get("ok"):
        errors.append("prev docker.sock not rejected")

    # Determinism
    g2 = receipt(prev="aabbccdd11223344")
    g3 = receipt(prev="aabbccdd11223344")
    if g2.get("hash") != g3.get("hash") or not g2.get("ok"):
        errors.append("not deterministic")

    # Different prev different hash
    g4 = receipt(prev="different")
    if g4.get("hash") == g2.get("hash"):
        errors.append("hashes not distinct")

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "ok": True,
        "selftest": "pass",
        "sample_hash": good["hash"],
        "bind": good["bind"],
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
    prev = sys.argv[1] if len(sys.argv) > 1 else "0" * 16
    out = receipt(prev=prev)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
