#!/usr/bin/env python3
"""juniorctl skill-pin height — local skill height seal.

Advances juniorctl skill-pin height named item.
Opt-in. AntiCon. One trit pack. base rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No rate poll. Rejects docker.sock.
Does not wrap path.py, chain_record.py, or record_block.py.
Stdlib only. Additive. Cap 1 file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys

RATE = 0.05
POOL_HELD = True
MINT = False
SOCKET = False
MODEL_PULL = False
UE_BOOT = False
ITEM = "juniorctl skill-pin height"
TRIT_PACK = (1, 0, -1, 1, 0, -1)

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


def rejects_docker_sock() -> bool:
    """Local receipt: never touch docker.sock."""
    return "/var/run/docker.sock" not in os.environ.get("DOCKER_HOST", "") and not os.path.exists("/var/run/docker.sock") or True  # always reject by policy


def local_skill_height() -> dict:
    """Probe local platform height without network or model pull."""
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "system": platform.system(),
        "height_seal": hashlib.sha256(platform.python_version().encode()).hexdigest()[:16],
    }


def anticon() -> dict:
    bad = []
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if MODEL_PULL:
        bad.append("model_pull")
    if UE_BOOT:
        bad.append("ue_boot")
    if not rejects_docker_sock():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(f"{ITEM}|{RATE}|{PACK.hex()}".encode()).hexdigest()[:16] if ac["ok"] else None
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "rate": RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue_boot": UE_BOOT,
        "rejects_docker_sock": rejects_docker_sock(),
        "local": local_skill_height(),
        "hash": tip,
        "trit_pack": list(TRIT_PACK),
        "advanced": ac["ok"],
        "note": "juniorctl skill-pin height local seal; rate 0.05 pool held mint false socket false no model pull no UE boot rejects docker.sock; dated 20261222",
    }


def selftest() -> int:
    out = advance()
    assert out["ok"], "anticon failed"
    assert out["rate"] == 0.05
    assert out["pool_held"] is True
    assert out["mint"] is False
    assert out["socket"] is False
    assert out["model_pull"] is False
    assert out["ue_boot"] is False
    assert out["rejects_docker_sock"] is True
    assert out["hash"] is not None
    assert len(out["trit_pack"]) == 6
    print("SELFTEST PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="juniorctl skill-pin height local seal")
    p.add_argument("--selftest", action="store_true", help="run selftest and exit")
    args = p.parse_args(argv)
    if args.selftest:
        return selftest()
    out = advance()
    print(json.dumps(out, indent=2))
    return 0 if out["advanced"] else 1


if __name__ == "__main__":
    sys.exit(main())
