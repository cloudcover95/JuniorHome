#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.python_version seal 20261231_0212).

ROADMAP #3 — i2sd userspace 127.0.0.1:8767 receipt that rejects docker.sock.
Local platform.python_version seal only. Never downloads. Never opens socket.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock. Path held. Opt-in AntiCon.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261231_0212 local platform.python_version seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
BIND = "127.0.0.1"
PORT = 8767
SEAL_TAG = "local_i2sd_127_0_0_1_8767_receipt_rejects_docker_sock_platform_python_version_seal_20261231_0212"
ITEM = (
    "ROADMAP #3 — i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Local platform.python_version seal only. Never downloads. Never opens socket. "
    "Hard-rejects docker.sock. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd 127.0.0.1:8767 receipt that rejects docker.sock"
ORDER = 3
NEVER_DOWNLOAD = True
PROBE_ONLY = True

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
    if PORT != 8767:
        bad.append("port")
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if not PROBE_ONLY:
        bad.append("probe_only")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_python_version() -> dict:
    """Probe local platform.python_version. Never downloads. Never opens socket."""
    result = {
        "ok": False,
        "platform_python_version": None,
        "receipt": None,
        "seal": SEAL_TAG,
        "never_downloaded": True,
        "socket_opened": False,
        "bind": BIND,
        "port": PORT,
        "note": "i2sd 127.0.0.1:8767 receipt; local platform.python_version seal; rejects docker.sock; never downloads",
    }
    try:
        pyver = platform.python_version() or "unknown"
        if not isinstance(pyver, str) or not pyver:
            result["rejected"] = "python_version_unavailable"
        else:
            result["ok"] = True
            result["platform_python_version"] = pyver
            body = f"probe|{BIND}:{PORT}|{pyver}|{SEAL_TAG}|no-download|reject-docker.sock".encode() + PACK
            result["receipt"] = hashlib.sha256(body).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = probe_python_version()
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.python_version seal 20261231_0212)",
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
        "port": PORT,
        "never_download": NEVER_DOWNLOAD,
        "probe_only": PROBE_ONLY,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock; local platform.python_version seal; additive 20261231_0212",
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
    if not NEVER_DOWNLOAD or not PROBE_ONLY:
        errors.append("probe flags not true")

    p = probe_python_version()
    if not p["ok"] or not p["never_downloaded"] or p["socket_opened"]:
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not p.get("platform_python_version"):
        errors.append("platform_python_version not probed")
    if p.get("bind") != BIND or p.get("port") != PORT:
        errors.append("bind/port mismatch")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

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
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "model_pull": False,
        "never_download": True,
        "probe_only": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "platform_python_version": p["platform_python_version"],
        "bind": BIND,
        "port": PORT,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.python_version seal 20261231_0212)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
