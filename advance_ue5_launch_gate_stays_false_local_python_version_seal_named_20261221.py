#!/usr/bin/env python3
"""Advance named ROADMAP item: UE5 launch gate that stays false (local python version seal).

Named item: Order #5 **UE5** — launch gate stays false.
Working gate: local python version + implementation bits. Never boots UE. Never downloads. Never opens sockets.
Never pulls models. Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261221. Cap 1 file. Gate stays false. Distinct from prior UE5 gates by explicit python version seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP Order #5 UE5 — launch gate that stays false. "
    "Local python version seal (version+implementation+machine). Never boots UE. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #5 UE5"
ORDER = 5
DOCKER_SOCK = "/var/run/docker.sock"
PY_VER_SEAL_TAG = "local_python_version_seal_20261221"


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
    """Launch gate that stays false. Local python version seal. Never boots. Never downloads. Rejects docker.sock."""
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    py_ver = platform.python_version() or "unknown"
    impl = platform.python_implementation() or "unknown"
    machine = platform.machine() or "unknown"
    # Local seal material: python version + implementation only, no network, no boot
    material = f"{py_ver}|{impl}|{machine}|py_ver_seal".encode() + PACK
    py_ver_seal = hashlib.sha256(material).hexdigest()[:16]
    # Gate stays false
    return {
        "launch_gate": False,
        "ue_booted": False,
        "downloaded": False,
        "python_version": py_ver,
        "implementation": impl,
        "machine": machine,
        "py_ver_seal": py_ver_seal,
        "docker_sock_rejected": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": PY_VER_SEAL_TAG,
        "note": "UE5 launch gate stays false; local python version seal; no boot; no download; additive 20261221",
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
        "named": "UE5 launch gate that stays false (local python version seal)",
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
        "seal": PY_VER_SEAL_TAG,
        "note": "UE5 launch gate stays false with local python version seal; path held; no poll; no model; no UE; additive 20261221",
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

    # Reject docker.sock
    try:
        ue5_launch_gate(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Valid gate
    try:
        g = ue5_launch_gate()
        if g["launch_gate"] or g["ue_booted"] or g["downloaded"]:
            errors.append(f"gate flags failed: {g}")
        if not g["py_ver_seal"] or len(g["py_ver_seal"]) != 16:
            errors.append("py_ver_seal invalid")
        if not g["python_version"] or not g["implementation"] or not g["machine"]:
            errors.append("missing python/version fields")
        if g["rate"] != RATE or g["mint"] or g["socket"] or g["ue5_launch"] or g["model_pull"]:
            errors.append("gate flags mismatch")
        if not g["docker_sock_rejected"]:
            errors.append("docker flag")
        if g.get("seal") != PY_VER_SEAL_TAG:
            errors.append("missing or wrong seal")
    except Exception as e:
        errors.append(f"valid gate raised: {e}")

    # Partial docker.sock still rejects
    try:
        ue5_launch_gate(sock_path="/tmp/docker.sock.backup")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Seal stability
    try:
        g1 = ue5_launch_gate()
        g2 = ue5_launch_gate()
        if g1["py_ver_seal"] != g2["py_ver_seal"]:
            errors.append("py_ver_seal not stable")
    except Exception as e:
        errors.append(f"stability raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 5,
        "rate": RATE,
        "ue_booted": False,
        "downloaded": False,
        "seal": PY_VER_SEAL_TAG
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UE5 launch gate that stays false (local python version seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
