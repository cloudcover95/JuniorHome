#!/usr/bin/env python3
"""Advance core web3node function (local platform.machine seal 20261227_0621).

ROADMAP: core web3node function. Local platform.machine seal.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Never downloads. Probe only.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261227_0621. Distinct by local platform.machine seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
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
NEVER_DOWNLOAD = True
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP core web3node function. "
    "Local platform.machine seal. Rate 0.05. Pool held. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md core web3node"
ORDER = 1
SEAL_TAG = "local_platform_machine_seal_20261227_0621"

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
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def probe_platform_machine() -> dict:
    """Probe local platform.machine. Never downloads. Never opens socket.
    Seals on platform.machine().
    """
    result = {
        "probed": False,
        "machine": None,
        "mint": MINT,
        "socket_opened": False,
        "downloaded": False,
        "machine_seal": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "core web3node local platform.machine seal; no mint; no socket; never downloads",
    }
    try:
        machine = platform.machine()
        if not machine or not isinstance(machine, str):
            result["rejected"] = "machine_unavailable"
        else:
            result["probed"] = True
            result["machine"] = machine
            material = f"machine|{machine}|{SEAL_TAG}|no-mint".encode() + PACK
            result["machine_seal"] = hashlib.sha256(material).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    probe = probe_platform_machine()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "core web3node function (local platform.machine seal 20261227_0621)",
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
        "web3node_probe": probe,
        "note": "core web3node function local platform.machine seal; path held; no poll; no model; no UE; additive 20261227_0621",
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

    # Probe
    r = probe_platform_machine()
    if not r["probed"] or r["socket_opened"] or r["downloaded"] or r["mint"]:
        errors.append(f"probe failed: {r}")
    if not r.get("machine_seal") or len(r["machine_seal"]) != 16:
        errors.append(f"machine seal missing: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if not isinstance(r.get("machine"), str) or len(r["machine"]) < 1:
        errors.append("machine not sealed correctly")

    # Stability
    r1 = probe_platform_machine()
    r2 = probe_platform_machine()
    if r1["machine_seal"] != r2["machine_seal"]:
        errors.append("machine_seal not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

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
        "pool": POOL,
        "seal": SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="core web3node function (local platform.machine seal 20261227_0621)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
