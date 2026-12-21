#!/usr/bin/env python3
"""Advance web3node core local path seal.

Core web3node function: local path seal that hard-rejects non-local paths and docker.sock.
Never opens a socket. Never downloads. Never launches UE.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261221. Cap 1 file. Distinct from prior web3node core seals by path seal.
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
PROBE_ONLY = True
BIND = "127.0.0.1"
ITEM = (
    "web3node core local path seal. Hard-rejects non-local and docker.sock. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. pool held. mint false. socket false. "
    "No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "web3node core local function"
ORDER = 0
DOCKER_SOCK = "/var/run/docker.sock"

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
    if not path:
        return False
    raw = str(path).lower()
    return "docker.sock" in raw


def is_local(path: str | None) -> bool:
    if not path:
        return True  # default local
    raw = str(path)
    return raw.startswith("127.0.0.1") or raw.startswith("/tmp/") or raw.startswith("./")


def local_path_seal(path: str | None = None) -> dict:
    """Compute a local path seal. Never opens socket. Never downloads."""
    result = {
        "seal": None,
        "sealed": False,
        "rejected": None,
        "downloaded": False,
        "socket_opened": False,
        "bind": BIND,
        "note": "local path seal only; rejects non-local and docker.sock; no socket; no network",
    }
    if path and (rejects_docker_sock(path) or not is_local(path)):
        result["rejected"] = "non_local_or_docker_sock_rejected"
        return result
    facts = f"{BIND}|path_seal|{path or 'default'}|probe_only"
    h = hashlib.sha256(facts.encode()).hexdigest()[:8]
    trits = []
    for c in h[:3]:
        v = int(c, 16) % 3 - 1
        trits.append(v)
    result["seal"] = trits
    result["sealed"] = True
    result["pack"] = pack(trits).hex()
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    seal = local_path_seal()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "web3node core local path seal",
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
        "probe_only": PROBE_ONLY,
        "bind": BIND,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "path_seal": seal,
        "note": "web3node core local path seal; rejects docker.sock and non-local; path held; no poll; no model; no UE; additive 20261221",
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
    r = local_path_seal()
    if not r["sealed"] or r["seal"] is None or r["downloaded"] or r["socket_opened"] or len(r["seal"]) != 3:
        errors.append(f"normal seal failed: {r}")
    # docker.sock reject
    r = local_path_seal(path=DOCKER_SOCK)
    if r["sealed"] or r["rejected"] != "non_local_or_docker_sock_rejected":
        errors.append(f"docker.sock reject failed: {r}")
    # non-local reject
    r = local_path_seal(path="0.0.0.0:8765")
    if r["sealed"] or r["rejected"] != "non_local_or_docker_sock_rejected":
        errors.append(f"non-local reject failed: {r}")
    # local ok
    r = local_path_seal(path="127.0.0.1:8767")
    if not r["sealed"]:
        errors.append(f"local path should seal: {r}")
    # Deterministic
    r1 = local_path_seal()
    r2 = local_path_seal()
    if r1["seal"] != r2["seal"] or r1.get("pack") != r2.get("pack"):
        errors.append("not deterministic")
    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 9, "rate": RATE, "socket": False, "mint": False, "bind": BIND}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="web3node core local path seal")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
