#!/usr/bin/env python3
"""Advance core web3node function: local rate seal.

Core web3node: local-only rate seal that scores a receipt payload
into a packed trit hash and pins the base rate 0.05 explicitly.
Never opens a socket. Never downloads. Rejects any path containing docker.sock.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261220. Cap 1 file. Distinct from prior seals by explicit rate pin seal.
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
BIND = "127.0.0.1"
ITEM = (
    "core web3node local rate seal. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "web3node core"
ORDER = 0
RATE_PIN = 0.05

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
    if RATE != RATE_PIN:
        bad.append("rate_pin")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def local_rate_seal(payload: dict | None = None, path: str | None = None) -> dict:
    """Compute a local rate seal score for a receipt. Never opens a socket. Never downloads."""
    result = {
        "score": None,
        "sealed": False,
        "rejected": None,
        "downloaded": False,
        "socket_opened": False,
        "rate_pin": RATE_PIN,
        "note": "local rate seal only; no network; no mint",
    }
    if path and "docker.sock" in str(path).lower():
        result["rejected"] = "docker.sock_rejected"
        return result
    if payload is None:
        payload = {"rate": RATE, "pool": POOL, "mint": MINT, "rate_pin": RATE_PIN}
    raw = json.dumps(payload, sort_keys=True).encode()
    h = hashlib.sha256(raw + PACK + str(RATE_PIN).encode()).digest()
    # map first 6 bytes into trits -1/0/1
    trits = []
    for b in h[:6]:
        trits.append(((b % 3) - 1))
    result["score"] = trits
    result["sealed"] = True
    result["pack"] = pack(trits).hex()
    result["tip"] = hashlib.sha256(raw + PACK).hexdigest()[:16]
    return result


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{RATE_PIN}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    score = local_rate_seal()
    return {
        "ok": ac["ok"] and score["sealed"],
        "item": ITEM,
        "source": SOURCE,
        "named": "web3node core local rate seal",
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
        "rate_pin": RATE_PIN,
        "seal_score": score,
        "note": "core web3node local rate seal; path held; no poll; no model; no UE; additive 20261220",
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
    # Normal score with rate pin
    r = local_rate_seal({"ok": True})
    if not r["sealed"] or r["score"] is None or r["downloaded"] or r["socket_opened"] or len(r["score"]) != 6:
        errors.append(f"normal score failed: {r}")
    if r.get("rate_pin") != RATE_PIN:
        errors.append("rate_pin missing")
    # docker.sock reject
    r = local_rate_seal(path="/var/run/docker.sock")
    if r["sealed"] or r["rejected"] != "docker.sock_rejected":
        errors.append(f"docker.sock reject failed: {r}")
    # Deterministic
    r1 = local_rate_seal({"a": 1})
    r2 = local_rate_seal({"a": 1})
    if r1["score"] != r2["score"] or r1["pack"] != r2["pack"]:
        errors.append("not deterministic")
    # Explicit rate pin
    r = local_rate_seal({"rate_pin": RATE_PIN})
    if r["rate_pin"] != RATE_PIN or not r["sealed"]:
        errors.append("rate pin failed")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 6, "rate": RATE, "socket": False, "mint": False, "rate_pin": RATE_PIN}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="web3node core local rate seal")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
