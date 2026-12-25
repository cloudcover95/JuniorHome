#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

Working module: i2sd userspace bind 127.0.0.1:8767 receipt.
Local seal. Rejects any docker.sock path. Never opens socket. Never downloads.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261224. Distinct local seal for the hour.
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
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
BIND = "127.0.0.1"
PORT = 8767
ITEM = "i2sd 127.0.0.1:8767 receipt local seal"
SEAL_TAG = "i2sd_8767_local_seal_20261224"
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
    if RATE_POLL:
        bad.append("rate_poll")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if PORT != 8767:
        bad.append("port")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(s: str) -> bool:
    if not s:
        return False
    p = s.lower().replace("\\", "/")
    return "docker.sock" in p


def make_receipt(path: str | None = None) -> dict:
    """Local receipt for i2sd 127.0.0.1:8767. Rejects docker.sock. No socket."""
    result = {
        "ok": False,
        "bind": f"{BIND}:{PORT}",
        "receipt": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "pid": os.getpid(),
        "note": "i2sd userspace receipt; rejects docker.sock; no socket open; no download",
    }
    if path and reject_docker_sock(path):
        result["rejected"] = "docker.sock"
        return result
    if reject_docker_sock(BIND):
        result["rejected"] = "docker.sock"
        return result
    material = f"{BIND}:{PORT}|{SEAL_TAG}|{RATE}|no-socket".encode() + PACK
    result["receipt"] = hashlib.sha256(material).hexdigest()[:16]
    result["ok"] = True
    return result


def advance() -> dict:
    ac = anticon()
    receipt = make_receipt()
    tip = hashlib.sha256(f"{ITEM}|{receipt.get('receipt', '')}|{RATE}".encode() + PACK).hexdigest()[:16] if receipt["ok"] else None
    return {
        "ok": ac["ok"] and receipt["ok"],
        "item": ITEM,
        "seal": SEAL_TAG,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "receipt": receipt,
        "note": "i2sd 8767 receipt advanced; local seal; path held; no model; no UE; additive 20261224",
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
    if MINT is not False or SOCKET is not False or UE5_LAUNCH is not False or MODEL_PULL is not False:
        errors.append("flags not false")

    # Good receipt
    good = make_receipt()
    if not good["ok"] or not good.get("receipt") or len(good["receipt"]) != 16:
        errors.append(f"good receipt failed: {good}")
    if good.get("seal") != SEAL_TAG:
        errors.append("wrong seal")

    # Reject docker.sock
    bad = make_receipt(path="/var/run/docker.sock")
    if bad["ok"] or bad.get("rejected") != "docker.sock":
        errors.append(f"docker.sock not rejected: {bad}")

    # Stability
    r1 = make_receipt()
    r2 = make_receipt()
    if r1["receipt"] != r2["receipt"]:
        errors.append("receipt not stable")

    # Advance
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 6,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "seal": SEAL_TAG,
        "bind": f"{BIND}:{PORT}",
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt local seal (rejects docker.sock)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
