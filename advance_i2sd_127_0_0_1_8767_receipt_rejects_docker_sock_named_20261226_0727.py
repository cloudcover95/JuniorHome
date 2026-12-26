#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

i2sd userspace receipt. Binds 127.0.0.1:8767. Hard-rejects docker.sock.
Never opens socket. Never listens. Path held. Opt-in AntiCon.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261226_0727 local receipt seal.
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
BIND = "127.0.0.1:8767"
SEAL_TAG = "local_i2sd_8767_receipt_rejects_docker_sock_20261226_0727"
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd userspace receipt"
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
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def receipt(prev: str = "0" * 16, docker_sock: bool = False, sock_path: str | None = None) -> dict:
    """i2sd receipt for 127.0.0.1:8767. Rejects docker.sock. Never opens socket."""
    if docker_sock or (sock_path and reject_docker(sock_path)):
        return {
            "ok": False,
            "why": "docker.sock",
            "item": ITEM,
            "bind": BIND,
            "docker_sock": True,
            "never_listen": True,
            "rate": RATE,
            "mint": MINT,
            "socket": SOCKET,
            "pool": POOL,
        }
    if not BIND.startswith("127.0.0.1"):
        return {"ok": False, "why": "bind", "item": ITEM}
    body = f"{prev}|{BIND}|{SEAL_TAG}|{RATE}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": True,
        "item": ITEM,
        "bind": BIND,
        "docker_sock": False,
        "never_listen": True,
        "rate": RATE,
        "hash": tip,
        "receipt": tip,
        "seal": SEAL_TAG,
        "mint": MINT,
        "socket": SOCKET,
        "pool": POOL,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "note": "i2sd 127.0.0.1:8767 receipt; rejects docker.sock; no socket open",
    }


def advance() -> dict:
    ac = anticon()
    sample = receipt()
    tip = sample.get("receipt") if ac["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and not sample.get("docker_sock", True),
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
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_receipt": sample,
        "note": "i2sd receipt; rejects docker.sock; additive 20261226_0727",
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
    if not row["ok"] or row["bind"] != BIND or row["rate"] != RATE or row.get("docker_sock"):
        errors.append(f"good receipt failed: {row}")
    if not row.get("receipt") or len(row["receipt"]) != 16:
        errors.append("receipt hash missing")
    if row.get("seal") != SEAL_TAG:
        errors.append("wrong seal")

    bad = receipt(docker_sock=True)
    if bad["ok"] or bad.get("why") != "docker.sock":
        errors.append(f"docker_sock not rejected: {bad}")

    bad_path = receipt(sock_path="/var/run/docker.sock")
    if bad_path["ok"] or bad_path.get("why") != "docker.sock":
        errors.append(f"docker.sock path not rejected: {bad_path}")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("reject_docker helper failed")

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
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "bind": BIND,
        "docker_sock_rejected": True,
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
