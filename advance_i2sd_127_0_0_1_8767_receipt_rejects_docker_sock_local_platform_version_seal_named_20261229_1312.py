#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.version seal 20261229_1312).

i2sd userspace receipt. 127.0.0.1:8767. Hard-rejects docker.sock.
Local platform.version seal only. Never downloads. Never opens socket. Never boots UE.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261229_1312 local platform.version seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1:8767"
SEAL_TAG = "local_i2sd_receipt_platform_version_seal_20261229_1312"
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. Local platform.version seal only. "
    "Never downloads. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd 127.0.0.1:8767 receipt that rejects docker.sock"
ORDER = 3
NEVER_DOWNLOAD = True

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
    if not BIND.startswith("127.0.0.1"):
        bad.append("bind")
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def receipt(prev: str = "0" * 16, docker_sock: bool = False) -> dict:
    """i2sd receipt. Rejects docker.sock. Local platform.version seal. Never downloads."""
    if docker_sock or reject_docker(str(Path.cwd())):
        return {"ok": False, "why": "docker.sock", "item": ITEM}
    if not BIND.startswith("127.0.0.1"):
        return {"ok": False, "why": "bind", "item": ITEM}
    version = platform.version() or "unknown"
    body = f"i2sd|{prev}|{BIND}|{version}|{SEAL_TAG}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": True,
        "item": ITEM,
        "bind": BIND,
        "docker_sock": False,
        "platform_version": version,
        "rate": RATE,
        "receipt": tip,
        "seal": SEAL_TAG,
        "mint": MINT,
        "socket": SOCKET,
        "pool": POOL,
        "never_downloaded": True,
        "note": "i2sd receipt; local platform.version seal; rejects docker.sock",
    }


def advance() -> dict:
    ac = anticon()
    sample = receipt()
    tip = sample.get("receipt") if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False) and sample.get("never_downloaded", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.version seal 20261229_1312)",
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
        "never_download": NEVER_DOWNLOAD,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_receipt": sample,
        "note": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock; local platform.version seal; additive 20261229_1312",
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
    if not NEVER_DOWNLOAD:
        errors.append("never_download not true")

    r = receipt()
    if not r["ok"] or r.get("docker_sock") or not r.get("never_downloaded"):
        errors.append(f"receipt failed: {r}")
    if not r.get("receipt") or len(r["receipt"]) != 16:
        errors.append("receipt missing")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if r.get("bind") != BIND:
        errors.append("wrong bind")
    if not r.get("platform_version"):
        errors.append("platform_version not probed")

    bad = receipt(docker_sock=True)
    if bad.get("ok") or bad.get("why") != "docker.sock":
        errors.append("docker.sock not rejected")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("reject_docker helper failed")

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
        "checks": 10,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "model_pull": False,
        "never_download": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "bind": r["bind"],
        "platform_version": r["platform_version"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.version seal 20261229_1312)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
