#!/usr/bin/env python3
"""Advance core web3node function: local trit receipt seal.

Core function: seal a local receipt from trit pack + rate constants.
Hard-rejects docker.sock. Never opens sockets. Never downloads. Never boots UE.
Never wraps path.py, chain_record.py, or record_block.py.

Working local seal: synthetic receipt hash from sha256 of constants + packed trits.
Always returns a sealed receipt. Distinct by explicit local trit receipt seal.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Cap 1 file. Dated 20261220.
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
ITEM = (
    "core web3node local trit receipt seal. "
    "Seals receipt from trit pack + rate. Rejects docker.sock. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "web3node core local trit receipt"
ORDER = 0
DOCKER_SOCK = "/var/run/docker.sock"
SEAL_TAG = "local_trit_receipt_20261220"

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


def trit_receipt_seal(
    receipt_override: str | None = None,
    path: str | None = None,
) -> dict:
    """
    Core web3node local trit receipt seal. Never downloads. Never opens socket.
    Seals receipt from constants + trit pack. Rejects docker.sock.
    """
    if path and rejects_docker_sock(path):
        raise ValueError("docker.sock rejected")

    raw = f"{ITEM}|{RATE}|{POOL}|{SEAL_TAG}".encode() + PACK
    h = hashlib.sha256(raw).digest()
    receipt = h.hex()[:32] if receipt_override is None else receipt_override

    tip = hashlib.sha256(raw + receipt.encode()).hexdigest()[:16]

    return {
        "sealed": True,
        "receipt": receipt,
        "seal_tag": SEAL_TAG,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "tip": tip,
        "seal": SEAL_TAG,
        "note": "web3node core local trit receipt seal; no socket; no download; no UE",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    seal = trit_receipt_seal()
    return {
        "ok": ac["ok"] and seal["sealed"],
        "item": ITEM,
        "source": SOURCE,
        "named": "web3node core local trit receipt seal",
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
        "seal": seal,
        "seal_tag": SEAL_TAG,
        "note": "web3node core local trit receipt seal; path held; no poll; no model; no UE; additive 20261220",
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

    # Default seal
    try:
        s = trit_receipt_seal()
        if not s["sealed"] or len(s["receipt"]) != 32:
            errors.append(f"default seal failed: {s}")
        if s["rate"] != RATE or s["mint"] or s["socket"] or s["model_pull"] or s["ue5_launch"]:
            errors.append("seal flags mismatch")
        if not s.get("seal"):
            errors.append("missing seal")
    except Exception as e:
        errors.append(f"default seal raised: {e}")

    # Explicit override
    try:
        s = trit_receipt_seal(receipt_override="deadbeef" * 4)
        if not s["sealed"] or s["receipt"] != "deadbeef" * 4:
            errors.append(f"override failed: {s}")
    except Exception as e:
        errors.append(f"override raised: {e}")

    # Reject docker.sock
    try:
        trit_receipt_seal(path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock in path
    try:
        trit_receipt_seal(path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Deterministic default
    try:
        s1 = trit_receipt_seal()
        s2 = trit_receipt_seal()
        if s1["receipt"] != s2["receipt"] or s1["tip"] != s2["tip"]:
            errors.append("not deterministic")
    except Exception as e:
        errors.append(f"determinism raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 6,
        "rate": RATE,
        "pool": POOL,
        "seal": SEAL_TAG
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="web3node core local trit receipt seal")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
