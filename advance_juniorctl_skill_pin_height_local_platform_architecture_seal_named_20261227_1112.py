#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local platform.architecture seal 20261227_1112).

ROADMAP: juniorctl skill-pin height. Local platform.architecture seal only.
Pins height locally. Never downloads. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261227_1112 local platform.architecture seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
SEAL_TAG = "local_juniorctl_skill_pin_height_architecture_seal_20261227_1112"
ITEM = (
    "juniorctl skill-pin height. Local platform.architecture seal only. "
    "Never external pin. Never downloads. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #1 juniorctl skill-pin height"
ORDER = 1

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
    if MODEL_PULL:
        bad.append("model_pull")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def skill_pin_height(sock_path: str | None = None) -> dict:
    """Local juniorctl skill-pin height. Pins height. Never downloads. Never boots.
    Rejects docker.sock. No socket. No model pull. Local platform.architecture seal.
    """
    if sock_path and reject_docker(sock_path):
        return {"ok": False, "reject": "docker.sock", "height": None, "seal": SEAL_TAG}
    arch = platform.architecture()
    arch_str = f"{arch[0]}|{arch[1]}" if arch else "unknown"
    body = f"skill-pin-height|{arch_str}|{SEAL_TAG}|no-socket".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    # Local height pin: derived from seal, never external
    height = int(tip[:8], 16) % 10000  # bounded local height
    return {
        "ok": True,
        "height": height,
        "architecture": arch_str,
        "receipt": tip,
        "seal": SEAL_TAG,
        "never_download": True,
        "socket_opened": False,
        "note": "juniorctl skill-pin height; local platform.architecture seal; rejects docker.sock",
    }


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    pin = skill_pin_height()
    tip = pin["receipt"] if ac["ok"] and pin["ok"] else None
    return {
        "ok": ac["ok"] and pin["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local platform.architecture seal 20261227_1112)",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "bind": BIND,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "skill_pin": pin,
        "note": "juniorctl skill-pin height; local platform.architecture seal; additive 20261227_1112",
    }


def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac['reject']}")
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT or SOCKET or MODEL_PULL or UE5_LAUNCH:
        errors.append("flags not false")

    p = skill_pin_height()
    if not p["ok"] or not p.get("receipt") or p.get("socket_opened"):
        errors.append(f"pin failed: {p}")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not p.get("architecture"):
        errors.append("architecture not probed")
    if not isinstance(p.get("height"), int):
        errors.append("height not pinned")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    bad = skill_pin_height(sock_path="/var/run/docker.sock")
    if bad.get("ok") or bad.get("reject") != "docker.sock":
        errors.append("docker.sock path not rejected")

    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance failed")

    out2 = advance()
    if out["tip"] != out2["tip"]:
        errors.append("not deterministic")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "architecture": p["architecture"],
        "height": p["height"],
        "never_download": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local platform.architecture seal 20261227_1112)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
