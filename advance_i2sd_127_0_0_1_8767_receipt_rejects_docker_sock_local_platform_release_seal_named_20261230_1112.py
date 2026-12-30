#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.release seal 20261230_1112).

i2sd userspace receipt only. 127.0.0.1:8767. Hard-rejects docker.sock.
Local platform.release seal. Never opens socket. Never downloads.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261230_1112 local platform.release seal.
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
SEAL_TAG = "local_i2sd_8767_receipt_rejects_docker_sock_platform_release_seal_20261230_1112"
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. Local platform.release seal only. "
    "Never opens socket. Never downloads. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd 127.0.0.1:8767 receipt"
ORDER = 3
NEVER_DOWNLOAD = True
RECEIPT_ONLY = True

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
    if not RECEIPT_ONLY:
        bad.append("receipt_only")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def receipt(prev: str = "0" * 16, docker_sock: bool = False) -> dict:
    """i2sd receipt for 127.0.0.1:8767. Rejects docker.sock. Local platform.release seal. Never opens socket."""
    if docker_sock:
        return {"ok": False, "why": "docker.sock", "item": ITEM, "seal": SEAL_TAG}
    if not BIND.startswith("127.0.0.1"):
        return {"ok": False, "why": "bind", "item": ITEM}
    try:
        rel = platform.release() or "unknown"
        if not isinstance(rel, str) or not rel:
            return {"ok": False, "why": "release_unavailable", "item": ITEM}
        body = f"receipt|{prev}|{BIND}|{rel}|{SEAL_TAG}|no-sock".encode() + PACK
        tip = hashlib.sha256(body).hexdigest()[:16]
        return {
            "ok": True,
            "item": ITEM,
            "bind": BIND,
            "docker_sock": False,
            "rate": RATE,
            "hash": tip,
            "mint": MINT,
            "socket": SOCKET,
            "pool": POOL,
            "platform_release": rel,
            "seal": SEAL_TAG,
            "never_downloaded": True,
            "socket_opened": False,
            "note": "i2sd 127.0.0.1:8767 receipt; local platform.release seal; rejects docker.sock",
        }
    except Exception as e:
        return {"ok": False, "why": f"receipt_error:{type(e).__name__}", "item": ITEM}


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = receipt()
    tip = sample.get("hash") if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False) and not sample.get("docker_sock", True),
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.release seal 20261230_1112)",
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
        "receipt_only": RECEIPT_ONLY,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_receipt": sample,
        "note": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock; local platform.release seal; additive 20261230_1112",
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
    if not NEVER_DOWNLOAD or not RECEIPT_ONLY:
        errors.append("receipt flags not true")

    r = receipt()
    if not r["ok"] or r.get("docker_sock") or not r.get("never_downloaded") or r.get("socket_opened"):
        errors.append(f"receipt failed: {r}")
    if not r.get("hash") or len(r["hash"]) != 16:
        errors.append("hash missing")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not r.get("platform_release"):
        errors.append("platform_release not probed")
    if r.get("bind") != BIND:
        errors.append("bind mismatch")

    bad = receipt(docker_sock=True)
    if bad.get("ok") or bad.get("why") != "docker.sock":
        errors.append("docker.sock not rejected")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("reject_docker helper failed")

    out = advance()
    if not out["ok"] or not out["tip"] or out["sample_receipt"].get("docker_sock"):
        errors.append("advance failed")

    out2 = advance()
    if out["tip"] != out2["tip"]:
        errors.append("not deterministic")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "model_pull": False,
        "never_download": True,
        "receipt_only": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "platform_release": r["platform_release"],
        "bind": BIND,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.release seal 20261230_1112)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
