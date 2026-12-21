#!/usr/bin/env python3
"""Advance named ROADMAP item: UE5 launch gate that stays false (local no-boot tip seal).

Named item: UE5 launch gate that stays false.
Working local gate: computes a no-boot tip seal from fixed flags and roster.
Never boots UE. Never opens sockets. Never downloads. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261221. Distinct by explicit no_boot_tip seal.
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
    "Local no-boot tip seal. Never boots UE. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate"
ORDER = 5
ROSTER = ("Vesper", "Quill", "Relay", "Forge")
DOCKER_SOCK = "/var/run/docker.sock"
NO_BOOT_TIP_TAG = "local_no_boot_tip_seal_20261221"
HOME_NODE_WATTS = 45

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


def no_boot_tip_seal() -> str:
    material = (
        f"UE5_LAUNCH={UE5_LAUNCH}|HOME_NODE_WATTS={HOME_NODE_WATTS}|"
        + "|".join(ROSTER)
    ).encode() + PACK
    return hashlib.sha256(material).hexdigest()[:16]


def ue5_launch_gate(sock_path: str | None = None) -> dict:
    """
    Local UE5 launch gate that stays false.
    Computes no-boot tip seal. Never boots, never sockets, never downloads.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    nbt = no_boot_tip_seal()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{nbt}|{UE5_LAUNCH}".encode() + PACK
    ).hexdigest()[:16]

    return {
        "ue5_launch": UE5_LAUNCH,
        "home_node_watts": HOME_NODE_WATTS,
        "roster": list(ROSTER),
        "no_boot_tip_seal": nbt,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "seal": NO_BOOT_TIP_TAG,
        "note": "UE5 launch gate stays false; local no-boot tip seal; no boot; no socket; no download; additive 20261221",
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
        "named": "UE5 launch gate that stays false (local no-boot tip seal)",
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
        "roster": list(ROSTER),
        "note": "UE5 launch gate stays false with local no-boot tip seal; path held; no poll; no model; no UE; additive 20261221",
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

    # Default gate
    try:
        g = ue5_launch_gate()
        if g["ue5_launch"] is not False or g["home_node_watts"] != HOME_NODE_WATTS:
            errors.append(f"default gate failed: {g}")
        if not g["no_boot_tip_seal"] or len(g["no_boot_tip_seal"]) != 16:
            errors.append("no_boot_tip_seal invalid")
        if set(g["roster"]) != set(ROSTER):
            errors.append("roster mismatch")
        if g.get("seal") != NO_BOOT_TIP_TAG:
            errors.append("seal mismatch")
        if g["rate"] != RATE or g["mint"] or g["socket"] or g["model_pull"]:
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
        s1 = no_boot_tip_seal()
        s2 = no_boot_tip_seal()
        if s1 != s2 or len(s1) != 16:
            errors.append("no_boot_tip_seal not stable")
    except Exception as e:
        errors.append(f"seal raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 5, "rate": RATE, "seal": NO_BOOT_TIP_TAG}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate that stays false (local no-boot tip seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
