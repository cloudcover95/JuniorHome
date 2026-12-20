#!/usr/bin/env python3
"""Advance core web3node function: local height pin seal.

Core web3node height pin sealed from rate + trit pack.
Never opens sockets. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261220. Cap 1 file. Distinct from prior rate tip seal by height pin.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
BIND = "127.0.0.1"
ITEM = (
    "core web3node function local height pin seal. "
    "Height pin sealed from rate + trit pack. Path held. Opt-in AntiCon. One trit pack. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "core web3node height pin seal"
ORDER = 0
HEIGHT_PIN = 20261220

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
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if RATE_POLL:
        bad.append("rate_poll")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def rejects_docker_sock(path: str | None) -> bool:
    if not path:
        return False
    raw = str(path).lower()
    return "docker.sock" in raw


def local_height_pin_seal(path: str | None = None, override: int | None = None) -> dict:
    """Seal a local height pin from rate + constants. Never opens sockets."""
    if path and rejects_docker_sock(path):
        return {
            "sealed": False,
            "rejected": "docker.sock_rejected",
            "height": None,
            "note": "docker.sock rejected",
        }
    raw = f"{RATE}|{POOL}|{HEIGHT_PIN}|height_pin".encode() + PACK
    h = hashlib.sha256(raw).digest()
    offset = int.from_bytes(h[:2], "little") % 256
    height = HEIGHT_PIN + offset if override is None else override
    tip = hashlib.sha256(raw + str(height).encode()).hexdigest()[:16]
    return {
        "sealed": True,
        "height": height,
        "tip": tip,
        "offset": offset,
        "rate": RATE,
        "pack": PACK.hex(),
        "note": "local height pin seal; no network; no socket",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    seal = local_height_pin_seal()
    return {
        "ok": ac["ok"] and seal.get("sealed", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "web3node core local height pin seal",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "height_pin_seal": seal,
        "note": "core web3node local height pin seal; path held; no poll; no model; no UE; additive 20261220",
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
    if MINT is not False or SOCKET is not False or MODEL_PULL is not False or UE5_LAUNCH is not False:
        errors.append("flags not false")

    # Normal seal
    r = local_height_pin_seal()
    if not r["sealed"] or r["height"] is None or r["height"] < HEIGHT_PIN or r["rate"] != 0.05:
        errors.append(f"normal seal failed: {r}")

    # Override
    r = local_height_pin_seal(override=100)
    if not r["sealed"] or r["height"] != 100:
        errors.append(f"override failed: {r}")

    # docker.sock reject
    r = local_height_pin_seal(path="/var/run/docker.sock")
    if r["sealed"] or r.get("rejected") != "docker.sock_rejected":
        errors.append(f"docker.sock reject failed: {r}")

    # Partial
    r = local_height_pin_seal(path="/tmp/foo/docker.sock")
    if r["sealed"]:
        errors.append("partial docker.sock not rejected")

    # Deterministic
    r1 = local_height_pin_seal()
    r2 = local_height_pin_seal()
    if r1["height"] != r2["height"] or r1["tip"] != r2["tip"]:
        errors.append("not deterministic")

    # Advance
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "pool": POOL,
        "height_pin": HEIGHT_PIN,
        "socket": False,
        "mint": False
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="web3node core local height pin seal")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
