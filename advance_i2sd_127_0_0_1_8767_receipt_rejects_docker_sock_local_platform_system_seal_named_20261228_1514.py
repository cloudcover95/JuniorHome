#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.system seal 20261228_1514).

ROADMAP #3 i2sd userspace. Bind 127.0.0.1:8767 only.
Receipt rejects docker.sock. Never opens socket. Never listens.
Local platform.system seal only. Never downloads.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261228_1514 local platform.system seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1:8767"
SEAL_TAG = "local_i2sd_receipt_rejects_docker_sock_platform_system_seal_20261228_1514"
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Userspace only. Never opens socket. Path held. Opt-in AntiCon. "
    "Local platform.system seal only. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "ROADMAP #3 i2sd userspace"
ORDER = 3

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
    if not BIND.startswith("127.0.0.1"):
        bad.append("bind")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def receipt(prev: str = "0" * 16, docker_sock: bool = False) -> dict:
    """i2sd receipt. Rejects docker.sock. Never opens socket. Local system seal."""
    if docker_sock or reject_docker(BIND):
        return {
            "ok": False,
            "why": "docker.sock",
            "item": ITEM,
            "bind": BIND,
            "never_open_socket": True,
            "seal": SEAL_TAG,
        }
    sysname = platform.system() or "unknown"
    body = f"{prev}|{BIND}|{sysname}|{SEAL_TAG}|{RATE}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": True,
        "item": ITEM,
        "bind": BIND,
        "docker_sock": False,
        "rate": RATE,
        "system": sysname,
        "hash": tip,
        "mint": MINT,
        "socket": SOCKET,
        "pool": POOL,
        "never_open_socket": True,
        "seal": SEAL_TAG,
        "note": "i2sd 127.0.0.1:8767 receipt; rejects docker.sock; local platform.system seal; no socket open",
    }


def advance() -> dict:
    ac = anticon()
    sample = receipt()
    tip = sample.get("hash") if ac["ok"] and sample["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.system seal 20261228_1514)",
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
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_receipt": sample,
        "note": "i2sd receipt; rejects docker.sock; local platform.system seal; additive 20261228_1514",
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

    row = receipt()
    if not row["ok"] or row["rate"] != 0.05 or row["bind"] != BIND or not row.get("hash"):
        errors.append(f"good receipt failed: {row}")
    if row.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not row.get("never_open_socket"):
        errors.append("socket flag missing")
    if not row.get("system"):
        errors.append("system not probed")

    bad = receipt(docker_sock=True)
    if bad["ok"] or bad.get("why") != "docker.sock":
        errors.append(f"docker.sock not rejected: {bad}")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("reject_docker failed")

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
        "system": row.get("system"),
        "never_open_socket": True,
        "model_pull": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.system seal 20261228_1514)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
