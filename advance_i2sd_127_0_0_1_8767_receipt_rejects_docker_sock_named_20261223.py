#!/usr/bin/env python3
"""Advance i2sd userspace receipt that rejects docker.sock.

ROADMAP Order (do not skip) #3 i2sd userspace — 127.0.0.1:8767. No docker.sock.
Receipt only. Hard-rejects docker.sock. Never opens a socket. Never connects.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No rate poll.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261223. Cap 1 file. Distinct by explicit docker.sock reject receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
NO_DOCKER_SOCK = True
BIND = "127.0.0.1"
PORT = 8767
ITEM = (
    "ROADMAP Order (do not skip) #3 i2sd userspace — 127.0.0.1:8767. "
    "No docker.sock. Receipt rejects docker.sock. Path held. "
    "Opt-in AntiCon. One trit pack. base rate 0.05. pool held. "
    "mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #3 i2sd userspace"
ORDER = 3
I2SD_RECEIPT_SEAL_TAG = "i2sd_docker_sock_reject_20261223"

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
    if not NO_DOCKER_SOCK:
        bad.append("no_docker_sock")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if PORT != 8767:
        bad.append("port")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def i2sd_receipt(path: str | None = None) -> dict:
    """Declarative i2sd receipt. Rejects docker.sock. Never opens a socket.
    Never connects. Bind stays 127.0.0.1:8767. Records seal.
    """
    result = {
        "bind": BIND,
        "port": PORT,
        "accepted": False,
        "rejected": None,
        "socket_opened": False,
        "connected": False,
        "docker_sock_rejected": False,
        "seal": None,
        "note": "i2sd receipt rejects docker.sock; no socket; no connect; path held",
    }
    target = path or f"{BIND}:{PORT}"
    if "docker.sock" in str(target).lower():
        result["rejected"] = "docker.sock_rejected"
        result["docker_sock_rejected"] = True
        result["accepted"] = False
    elif target != f"{BIND}:{PORT}":
        result["rejected"] = "bind_or_port_mismatch"
        result["accepted"] = False
    else:
        result["accepted"] = True
        result["rejected"] = None
    # Seal always recorded on the declared bind/port + tag (never depends on network)
    material = f"{BIND}|{PORT}|{NO_DOCKER_SOCK}|{I2SD_RECEIPT_SEAL_TAG}".encode() + PACK
    result["seal"] = hashlib.sha256(material).hexdigest()[:16]
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    receipt = i2sd_receipt()
    return {
        "ok": ac["ok"],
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
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "no_docker_sock": NO_DOCKER_SOCK,
        "bind": BIND,
        "port": PORT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "i2sd_receipt": receipt,
        "note": "i2sd 127.0.0.1:8767 receipt rejects docker.sock; no socket; no connect; path held; additive 20261223",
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
    if not NO_DOCKER_SOCK or BIND != "127.0.0.1" or PORT != 8767:
        errors.append("bind/port/no_docker_sock flags wrong")

    # Default receipt accepts exact bind
    r = i2sd_receipt()
    if not r["accepted"] or r["rejected"] or r["socket_opened"] or r["connected"] or not r["seal"] or len(r["seal"]) != 16:
        errors.append(f"default receipt failed: {r}")

    # docker.sock path rejects
    r = i2sd_receipt("/var/run/docker.sock")
    if r["accepted"] or r["rejected"] != "docker.sock_rejected" or not r["docker_sock_rejected"] or r["socket_opened"]:
        errors.append(f"docker.sock reject failed: {r}")

    # Wrong bind rejects
    r = i2sd_receipt("0.0.0.0:8767")
    if r["accepted"] or r["rejected"] != "bind_or_port_mismatch" or r["socket_opened"]:
        errors.append(f"wrong bind reject failed: {r}")

    # Seal stability
    r1 = i2sd_receipt()
    r2 = i2sd_receipt()
    if r1["seal"] != r2["seal"] or not r1["seal"]:
        errors.append("seal not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if out["socket"] is not False or out["i2sd_receipt"]["socket_opened"]:
        errors.append("advance did not keep socket false")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "bind": BIND,
        "port": PORT,
        "no_docker_sock": True,
        "seal": I2SD_RECEIPT_SEAL_TAG,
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
