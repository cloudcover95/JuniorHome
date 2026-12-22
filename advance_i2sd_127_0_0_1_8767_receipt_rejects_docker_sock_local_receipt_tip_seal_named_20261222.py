#!/usr/bin/env python3
"""Advance named ROADMAP item: i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local receipt tip seal).

Named item: i2sd userspace 127.0.0.1:8767 receipt.
Working local receipt: computes receipt tip seal and hard-rejects docker.sock.
Never opens a socket. Never downloads. Never boots UE.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261222. Distinct by explicit receipt tip seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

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
PORT = 8767
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Local receipt tip seal. Never opens socket. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd userspace"
ORDER = 3
DOCKER_SOCK = "/var/run/docker.sock"
RECEIPT_TIP_SEAL_TAG = "local_receipt_tip_seal_20261222"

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
    if PORT != 8767:
        bad.append("port")
    if "docker.sock" in str(os.getcwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def rejects_docker_sock(path: str | None) -> bool:
    """Hard reject any path that is or contains docker.sock."""
    if not path:
        return False
    raw = str(path).lower()
    if "docker.sock" in raw:
        return True
    try:
        norm = os.path.normpath(path)
        if "docker.sock" in norm.lower():
            return True
    except Exception:
        pass
    return False


def receipt_tip_seal(sock_path: str | None = None) -> str:
    rejected = rejects_docker_sock(sock_path) if sock_path else False
    material = f"{BIND}:{PORT}|rejected={rejected}|rate={RATE}|pool={POOL}".encode() + PACK
    return hashlib.sha256(material).hexdigest()[:16]


def i2sd_receipt(sock_path: str | None = None) -> dict:
    """
    Local i2sd receipt for 127.0.0.1:8767.
    Computes receipt tip seal. Never opens socket, never downloads.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    rts = receipt_tip_seal(sock_path)
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{rts}".encode() + PACK
    ).hexdigest()[:16]

    return {
        "bind": BIND,
        "port": PORT,
        "receipt_tip_seal": rts,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "seal": RECEIPT_TIP_SEAL_TAG,
        "note": "i2sd 127.0.0.1:8767 receipt; local receipt tip seal; rejects docker.sock; no socket open; no download; no UE; additive 20261222",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    receipt = i2sd_receipt()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local receipt tip seal)",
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
        "receipt": receipt,
        "note": "i2sd receipt rejects docker.sock with local receipt tip seal; path held; no poll; no model; no UE; additive 20261222",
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
    if BIND != "127.0.0.1" or PORT != 8767:
        errors.append("bind/port mismatch")

    # Default receipt
    try:
        r = i2sd_receipt()
        if r["port"] != 8767 or r["bind"] != BIND:
            errors.append(f"default receipt failed: {r}")
        if not r["receipt_tip_seal"] or len(r["receipt_tip_seal"]) != 16:
            errors.append("receipt_tip_seal invalid")
        if r.get("seal") != RECEIPT_TIP_SEAL_TAG:
            errors.append("missing or wrong seal")
        if r["rate"] != RATE or r["mint"] or r["socket"] or r["ue5_launch"] or r["model_pull"]:
            errors.append("receipt flags mismatch")
    except Exception as e:
        errors.append(f"default receipt raised: {e}")

    # Reject docker.sock
    try:
        i2sd_receipt(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock
    try:
        i2sd_receipt(sock_path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Seal stability
    try:
        s1 = receipt_tip_seal()
        s2 = receipt_tip_seal()
        if s1 != s2 or len(s1) != 16:
            errors.append("receipt_tip_seal not stable")
    except Exception as e:
        errors.append(f"seal raised: {e}")

    # Tip present
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 6, "rate": RATE, "seal": RECEIPT_TIP_SEAL_TAG}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local receipt tip seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
