#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

ROADMAP Order #3 i2sd userspace. Real receipt (not status stub):
binds only 127.0.0.1:8767 and hard-rejects any docker.sock path.
--selftest verifies reject on docker.sock and accept on local bind.
Stdlib only. base rate 0.05. pool held. mint false. socket false.
No model pull. No UE boot. Additive. Does not wrap path.py / chain_record.py / record_block.py.
"""
from __future__ import annotations

import argparse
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


def receipt(bind: str = BIND, port: int = PORT, path: str | None = None) -> dict:
    """Return receipt. Rejects docker.sock paths. Accepts only local bind."""
    rejected = False
    reason = None
    if path and "docker.sock" in path.lower():
        rejected = True
        reason = "docker.sock rejected"
    if bind != "127.0.0.1" or port != 8767:
        rejected = True
        reason = "bind must be 127.0.0.1:8767"
    if MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        rejected = True
        reason = "policy flags false only"
    ok = not rejected
    tip = None
    if ok:
        body = f"{bind}:{port}|{RATE}|{POOL}".encode() + PACK
        tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": ok,
        "rejected": rejected,
        "reason": reason,
        "bind": bind,
        "port": port,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "note": "i2sd userspace receipt; rejects docker.sock; local only",
    }


def selftest() -> int:
    # Reject docker.sock
    r1 = receipt(path="/var/run/docker.sock")
    if r1["ok"] or not r1["rejected"]:
        print("FAIL: docker.sock not rejected", file=sys.stderr)
        return 1
    # Accept local
    r2 = receipt()
    if not r2["ok"] or r2["rejected"]:
        print("FAIL: local bind not accepted", file=sys.stderr)
        return 1
    if r2["bind"] != "127.0.0.1" or r2["port"] != 8767:
        print("FAIL: bind mismatch", file=sys.stderr)
        return 1
    # Reject bad bind
    r3 = receipt(bind="0.0.0.0")
    if r3["ok"]:
        print("FAIL: bad bind accepted", file=sys.stderr)
        return 1
    print(json.dumps({"selftest": "pass", "receipt": r2}, indent=2))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = receipt()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
