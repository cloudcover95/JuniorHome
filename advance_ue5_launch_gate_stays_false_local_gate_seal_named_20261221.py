#!/usr/bin/env python3
"""Advance named ROADMAP item: UE5 launch gate that stays false (local gate seal).

Named item: UE5 launch gate that stays false.
Working local gate: always returns false. Never boots UE. Never downloads. Never opens socket.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261221. Distinct by explicit local gate seal.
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
    "UE5 launch gate that stays false. "
    "Local gate seal. Always false. Never boots UE. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate"
ORDER = 5
DOCKER_SOCK = "/var/run/docker.sock"
GATE_SEAL_TAG = "local_gate_seal_20261221"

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


def ue5_launch_gate(sock_path: str | None = None) -> dict:
    """
    Local UE5 launch gate. Always stays false. Never boots UE.
    Rejects docker.sock. No download, no socket.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    # Gate is hard-coded false; seal confirms it
    material = f"ue5_launch=false|gate_stays_false".encode() + PACK
    gate_seal = hashlib.sha256(material).hexdigest()[:16]

    return {
        "gate": False,
        "ue5_launch": False,
        "gate_seal": gate_seal,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "downloaded": False,
        "booted": False,
        "seal": GATE_SEAL_TAG,
        "note": "UE5 launch gate stays false; local gate seal; no boot; no download; no UE; additive 20261221",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    gate = ue5_launch_gate()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local gate seal)",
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
        "gate": gate,
        "seal": GATE_SEAL_TAG,
        "note": "UE5 launch gate stays false with local gate seal; path held; no poll; no model; no UE; additive 20261221",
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

    # Default gate stays false
    try:
        g = ue5_launch_gate()
        if g["gate"] is not False or g["ue5_launch"] is not False or g["booted"] is not False:
            errors.append(f"gate not false: {g}")
        if not g["gate_seal"] or len(g["gate_seal"]) != 16:
            errors.append("gate_seal invalid")
        if g.get("seal") != GATE_SEAL_TAG:
            errors.append("missing or wrong seal")
        if g["rate"] != RATE or g["mint"] or g["socket"] or g["model_pull"] or g["downloaded"]:
            errors.append("gate flags mismatch")
    except Exception as e:
        errors.append(f"default gate raised: {e}")

    # Reject docker.sock
    try:
        ue5_launch_gate(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock
    try:
        ue5_launch_gate(sock_path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Seal stability
    try:
        g1 = ue5_launch_gate()
        g2 = ue5_launch_gate()
        if g1["gate_seal"] != g2["gate_seal"]:
            errors.append("gate_seal not stable")
    except Exception as e:
        errors.append(f"seal raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 5, "rate": RATE, "seal": GATE_SEAL_TAG, "gate": False}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate that stays false (local gate seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
