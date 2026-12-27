#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

i2sd receipt for 127.0.0.1:8767. Hard-rejects docker.sock.
Never opens socket. Never listens. Path held.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261227_0310 local receipt seal.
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
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
PORT = 8767
SEAL_TAG = "local_i2sd_8767_receipt_rejects_docker_sock_20261227_0310"
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Never opens socket. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd receipt"
ORDER = 1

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
    if MODEL_PULL:
        bad.append("model_pull")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if PORT != 8767:
        bad.append("port")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def receipt(path: str | None = None) -> dict:
    """i2sd 127.0.0.1:8767 receipt. Rejects docker.sock. Never opens socket."""
    if path and reject_docker(path):
        return {"ok": False, "reject": "docker.sock", "socket": False, "bind": BIND, "port": PORT}
    body = f"i2sd|{BIND}:{PORT}|{SEAL_TAG}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": True,
        "receipt": tip,
        "seal": SEAL_TAG,
        "bind": BIND,
        "port": PORT,
        "socket": False,
        "never_listen": True,
        "note": "i2sd 127.0.0.1:8767 receipt; rejects docker.sock; no socket",
    }


def advance() -> dict:
    ac = anticon()
    sample = receipt()
    tip = sample["receipt"] if ac["ok"] and sample["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and not SOCKET,
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "bind": BIND,
        "port": PORT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_receipt": sample,
        "note": "i2sd 8767 receipt; rejects docker.sock; additive 20261227_0310",
    }


def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac['reject']}")
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT or SOCKET or MODEL_PULL or UE5_LAUNCH:
        errors.append("flags not false")

    r = receipt()
    if not r["ok"] or not r.get("receipt") or r.get("socket") or not r.get("never_listen"):
        errors.append(f"receipt failed: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if r.get("bind") != BIND or r.get("port") != PORT:
        errors.append("wrong bind/port")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    bad = receipt("/var/run/docker.sock")
    if bad.get("ok") or bad.get("reject") != "docker.sock":
        errors.append("docker path not rejected")

    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance failed")

    out2 = advance()
    if out["tip"] != out2["tip"]:
        errors.append("not deterministic")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "bind": BIND,
        "port": PORT,
        "never_listen": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
