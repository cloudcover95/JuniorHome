#!/usr/bin/env python3
"""Core web3node function: local height pin that stays local.

Advances a working module for core web3node: compute and pin local chain height
from trit pack without any network, download, or socket. Rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Additive. Dated 20261217. Distinct from prior receipt and height modules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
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
    "core web3node local height pin that stays local. "
    "Compute pin from trit pack. Never opens socket. Rejects docker.sock. "
    "Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "core web3node local height pin"
ORDER = 0
I2SD_PORT = 8767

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


def local_height_pin(seed: str = "genesis", height: int = 0) -> dict:
    """Compute a local height pin. Never network. Rejects docker.sock paths."""
    if "docker.sock" in seed.lower() or "://" in seed:
        return {"ok": False, "rejected": "docker.sock_or_url", "pin": None, "height": height}
    data = f"{seed}|{height}|{RATE}|{POOL}".encode() + PACK
    pin = hashlib.sha256(data).hexdigest()[:16]
    return {
        "ok": True,
        "pin": pin,
        "height": height,
        "seed": seed,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "downloaded": False,
        "note": "local only; no socket; no download; no UE",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(f"{ITEM}|{RATE}|{POOL}".encode() + PACK).hexdigest()[:16] if ac["ok"] else None
    pin0 = local_height_pin("genesis", 0)
    pin1 = local_height_pin(pin0["pin"] or "0", 1)
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "core web3node local height pin",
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
        "height_pins": [pin0, pin1],
        "i2sd_bind": f"127.0.0.1:{I2SD_PORT}",
        "note": "core web3node local height pin that stays local; additive 20261217; distinct from prior receipt modules",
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
    # Genesis pin
    p = local_height_pin("genesis", 0)
    if not p["ok"] or not p["pin"] or p["downloaded"] or p["socket"]:
        errors.append("genesis pin failed")
    # Chain
    p2 = local_height_pin(p["pin"], 1)
    if not p2["ok"] or p2["height"] != 1 or p2["pin"] == p["pin"]:
        errors.append("chain pin failed")
    # Reject docker.sock
    p3 = local_height_pin("/var/run/docker.sock", 0)
    if p3["ok"] or "docker" not in str(p3.get("rejected", "")):
        errors.append("docker.sock reject failed")
    # Reject URL
    p4 = local_height_pin("https://example.com", 0)
    if p4["ok"]:
        errors.append("url reject failed")
    # Deterministic
    p5 = local_height_pin("genesis", 0)
    if p5["pin"] != p["pin"]:
        errors.append("not deterministic")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 7, "rate": RATE, "socket": False, "mint": False}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="core web3node local height pin that stays local")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
