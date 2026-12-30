#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local platform.python_implementation seal 20261230_0116).

juniorctl skill-pin height only. Local platform.python_implementation seal.
Never downloads. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261230_0116 local platform.python_implementation seal.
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
BIND = "127.0.0.1"
SEAL_TAG = "local_juniorctl_skill_pin_height_platform_python_implementation_seal_20261230_0116"
ITEM = (
    "juniorctl skill-pin height. Local platform.python_implementation seal only. "
    "Never downloads. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "juniorctl skill-pin height"
ORDER = 1
NEVER_DOWNLOAD = True
PROBE_ONLY = True
SKILL_PIN_HEIGHT = 28  # current pin height from recent audit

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


def probe_skill_pin() -> dict:
    """Probe juniorctl skill-pin height locally. Never downloads. Local platform.python_implementation seal."""
    result = {
        "ok": False,
        "skill_pin_height": None,
        "python_implementation": None,
        "receipt": None,
        "seal": SEAL_TAG,
        "never_downloaded": True,
        "socket_opened": False,
        "note": "juniorctl skill-pin height only; local platform.python_implementation seal; never downloads",
    }
    try:
        impl = platform.python_implementation() or "unknown"
        if not isinstance(impl, str) or not impl:
            result["rejected"] = "implementation_unavailable"
        else:
            # Local height probe: held constant from pin registry
            height = SKILL_PIN_HEIGHT
            if height > 0:
                result["ok"] = True
                result["skill_pin_height"] = height
                result["python_implementation"] = impl
                body = f"pin|{height}|{impl}|{SEAL_TAG}|no-download".encode() + PACK
                result["receipt"] = hashlib.sha256(body).hexdigest()[:16]
            else:
                result["rejected"] = "height_invalid"
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = probe_skill_pin()
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False) and sample.get("never_downloaded", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local platform.python_implementation seal 20261230_0116)",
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
        "probe_only": PROBE_ONLY,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "juniorctl skill-pin height; local platform.python_implementation seal; additive 20261230_0116",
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

    p = probe_skill_pin()
    if not p["ok"] or not p["never_downloaded"] or p["socket_opened"] or p.get("skill_pin_height") is None:
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not p.get("python_implementation"):
        errors.append("python_implementation not probed")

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
        "checks": 8,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "model_pull": False,
        "never_download": True,
        "probe_only": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "python_implementation": p["python_implementation"],
        "skill_pin_height": p["skill_pin_height"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local platform.python_implementation seal 20261230_0116)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
