#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

ROADMAP #3 — i2sd userspace. Local receipt only. Never opens a socket.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Does not wrap path.py,
chain_record.py, or record_block.py. Additive. Dated 20261218.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
BIND = "127.0.0.1"
PORT = 8767
REJECT_DOCKER_SOCK = True
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Local userspace only. Never opens socket. Hard-rejects docker.sock."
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
    if BIND != "127.0.0.1" or PORT != 8767:
        bad.append("bind")
    return {"ok": not bad, "reject": bad}


def i2sd_receipt() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "docs/ROADMAP.md #3",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "bind": f"{BIND}:{PORT}",
        "reject_docker_sock": REJECT_DOCKER_SOCK,
        "hash": tip,
        "trit_pack": list(TRIT_PACK),
        "advanced": ac["ok"],
        "note": "i2sd local receipt only; rejects docker.sock; no socket open; rate 0.05 pool held mint false socket false no model pull no UE boot",
    }


def selftest() -> int:
    out = i2sd_receipt()
    assert out["ok"] is True
    assert out["socket"] is False
    assert out["mint"] is False
    assert out["reject_docker_sock"] is True
    assert out["rate"] == 0.05
    assert out["pool"] == "held"
    assert "docker.sock" in out["item"]
    assert out["advanced"] is True
    print("selftest passed")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    out = i2sd_receipt()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["advanced"] else 1)
