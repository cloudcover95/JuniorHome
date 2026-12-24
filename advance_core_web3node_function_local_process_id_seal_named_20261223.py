#!/usr/bin/env python3
"""Advance a core web3node function (local process id seal).

Working core function: local process-id sealed receipt for web3node.
Local only. Never opens sockets. Never downloads. Rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No rate poll.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261223. Cap 1 file. Distinct by explicit local process id seal.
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
PROBE_ONLY = True
NEVER_DOWNLOAD = True
BIND = "127.0.0.1"
ITEM = (
    "core web3node function. Local process id seal. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "core web3node function"
ORDER = 0
PROCESS_SEAL_TAG = "local_process_id_seal_20261223"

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
    if not PROBE_ONLY:
        bad.append("probe_only")
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def core_web3node_function() -> dict:
    """Core local function: seal on process id. Never opens sockets. Never downloads.
    """
    result = {
        "executed": False,
        "pid": None,
        "process_seal": None,
        "downloaded": False,
        "socket_opened": False,
        "rejected": None,
        "seal": PROCESS_SEAL_TAG,
        "note": "core web3node local process id seal; never downloads; never opens sockets",
    }
    try:
        pid = os.getpid()
        result["pid"] = pid
        material = f"{pid}|{PROCESS_SEAL_TAG}".encode() + PACK
        result["process_seal"] = hashlib.sha256(material).hexdigest()[:16]
        result["executed"] = True
    except Exception as e:
        result["rejected"] = f"core_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    core = core_web3node_function()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "core web3node function (local process id seal)",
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
        "never_download": NEVER_DOWNLOAD,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "core": core,
        "note": "core web3node function local process id seal; path held; no poll; no model; no UE; additive 20261223",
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
    if not PROBE_ONLY or not NEVER_DOWNLOAD:
        errors.append("probe flags not true")

    # Core
    c = core_web3node_function()
    if not c["executed"] or c["downloaded"] or c["socket_opened"] or c["pid"] is None:
        errors.append(f"core failed: {c}")
    if not c.get("process_seal") or len(c["process_seal"]) != 16:
        errors.append(f"process seal missing: {c}")
    if c.get("seal") != PROCESS_SEAL_TAG:
        errors.append("wrong seal tag")

    # Stability
    c1 = core_web3node_function()
    c2 = core_web3node_function()
    if c1["process_seal"] != c2["process_seal"] or c1["pid"] != c2["pid"]:
        errors.append("core not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if out["core"]["pid"] is None:
        errors.append("advance core missing")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 5,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "seal": PROCESS_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="core web3node function (local process id seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
