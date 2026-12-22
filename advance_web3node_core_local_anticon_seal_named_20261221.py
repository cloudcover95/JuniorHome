#!/usr/bin/env python3
"""Advance named ROADMAP item: core web3node function (local anticon seal).

Named item: core web3node function.
Working function: local anticon seal on tip material. Never opens network. Never downloads. Never boots UE. Never mints. Never sockets.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261221. Distinct by explicit local anticon seal from prior web3node cores.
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
    "core web3node function. "
    "Local anticon seal. Never opens network. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "web3node core"
ORDER = 5
DOCKER_SOCK = "/var/run/docker.sock"
ANTICON_SEAL_TAG = "local_anticon_seal_20261221"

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


def core_web3node_anticon(material: str | None = None) -> dict:
    """
    Core web3node function. Local anticon seal on tip material.
    Never downloads. Never opens socket. Rejects docker.sock paths.
    """
    if material is None:
        material = f"{ITEM}|{RATE}|{POOL}|{BIND}"

    if rejects_docker_sock(material):
        raise ValueError("docker.sock rejected")

    ac = anticon()
    tip_material = material.encode() + PACK
    tip = hashlib.sha256(tip_material).hexdigest()[:16] if ac["ok"] else None
    anticon_seal = hashlib.sha256(tip_material + b"|anticon").hexdigest()[:16] if ac["ok"] else None

    return {
        "tip": tip,
        "anticon_seal": anticon_seal,
        "anticon_ok": ac["ok"],
        "downloaded": False,
        "network_opened": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": ANTICON_SEAL_TAG,
        "note": "core web3node function local anticon seal; additive 20261221",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    probe = core_web3node_anticon()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "core web3node function (local anticon seal)",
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
        "probe": probe,
        "seal": ANTICON_SEAL_TAG,
        "note": "web3node core with local anticon seal; path held; no poll; no model; no UE; additive 20261221",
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

    # Valid core function
    try:
        p = core_web3node_anticon()
        if not p["anticon_ok"]:
            errors.append("anticon not ok on valid")
        if not p["tip"] or len(p["tip"]) != 16:
            errors.append("tip invalid")
        if not p["anticon_seal"] or len(p["anticon_seal"]) != 16:
            errors.append("anticon_seal invalid")
        if p["downloaded"] or p["network_opened"]:
            errors.append("probe claims download or network")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["ue5_launch"] or p["model_pull"]:
            errors.append("probe flags mismatch")
        if p.get("seal") != ANTICON_SEAL_TAG:
            errors.append("missing or wrong seal")
    except Exception as e:
        errors.append(f"valid core raised: {e}")

    # docker.sock reject
    try:
        core_web3node_anticon(material="/var/run/docker.sock")
        errors.append("docker.sock should have raised")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on docker.sock: {e}")

    # Seal stability
    try:
        p1 = core_web3node_anticon()
        p2 = core_web3node_anticon()
        if p1["tip"] != p2["tip"] or p1["anticon_seal"] != p2["anticon_seal"]:
            errors.append("seals not stable")
    except Exception as e:
        errors.append(f"stability raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 4,
        "rate": RATE,
        "downloaded": False,
        "seal": ANTICON_SEAL_TAG
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="core web3node function (local anticon seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
