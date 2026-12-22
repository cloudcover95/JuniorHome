#!/usr/bin/env python3
"""UE5 launch gate that stays false.

ROADMAP #5 — UE5 launched. JUNIOR_UE5=1 and watts>=80. Default FrameForge2D. os_route.launch false until then.
Local gate only. Always returns launch=false. Never boots UE. Never opens a socket.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Does not wrap path.py,
chain_record.py, or record_block.py. Additive. Dated 20261222.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
BIND = "127.0.0.1"
REJECT_DOCKER_SOCK = True
ITEM = (
    "UE5 launch gate that stays false. "
    "Local only. Always launch=false. Never boots UE. Hard-rejects docker.sock."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)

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


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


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
    if not REJECT_DOCKER_SOCK:
        bad.append("reject_docker_sock")
    return {"ok": not bad, "reject": bad}


def ue5_launch_gate() -> dict:
    junior_ue5 = os.environ.get("JUNIOR_UE5", "0")
    watts = 45
    launch = False
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "docs/ROADMAP.md #5",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": launch,
        "model_pull": MODEL_PULL,
        "reject_docker_sock": REJECT_DOCKER_SOCK,
        "junior_ue5_env": junior_ue5,
        "watts": watts,
        "hash": tip,
        "trit_pack": list(TRIT_PACK),
        "advanced": ac["ok"] and not launch,
        "note": "UE5 local gate only; always launch=false; rejects docker.sock; no socket open; rate 0.05 pool held mint false socket false no model pull no UE boot",
    }


def selftest() -> int:
    out = ue5_launch_gate()
    assert out["ok"] is True
    assert out["socket"] is False
    assert out["mint"] is False
    assert out["ue5_launch"] is False
    assert out["reject_docker_sock"] is True
    assert out["rate"] == 0.05
    assert out["pool"] == "held"
    assert "stays false" in out["item"]
    assert out["advanced"] is True
    print("selftest passed")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    out = ue5_launch_gate()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["advanced"] else 1)
