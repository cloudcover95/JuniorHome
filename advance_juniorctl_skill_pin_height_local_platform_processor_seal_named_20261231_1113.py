#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local platform.processor seal 20261231_1113).

ROADMAP: juniorctl skill-pin height. Local platform.processor seal.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261231_1113 local platform.processor seal.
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
SEAL_TAG = "local_juniorctl_skill_pin_height_platform_processor_seal_20261231_1113"
ITEM = (
    "juniorctl skill-pin height. Local platform.processor seal only. "
    "Never downloads. Never opens socket. Hard-rejects docker.sock. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "juniorctl skill-pin height"
ORDER = 2
PROBE_ONLY = True
SKILL_PIN_HEIGHT = True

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
    if not PROBE_ONLY:
        bad.append("probe_only")
    if not SKILL_PIN_HEIGHT:
        bad.append("skill_pin_height")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_skill_pin_height(path: str | None = None) -> dict:
    """Probe juniorctl skill-pin height. Local platform.processor seal. Never downloads."""
    result = {
        "ok": False,
        "height": None,
        "receipt": None,
        "seal": SEAL_TAG,
        "never_downloaded": True,
        "socket_opened": False,
        "note": "juniorctl skill-pin height; local platform.processor seal; never downloads",
    }
    try:
        proc = platform.processor() or "unknown"
        if path and reject_docker(path):
            result["rejected"] = "docker.sock"
            return result
        # Deterministic height from processor seal
        body_base = f"pin|{proc}|{SEAL_TAG}|no-download".encode() + PACK
        h = hashlib.sha256(body_base).hexdigest()
        height = int(h[:8], 16) % 10000  # bounded local height
        result["ok"] = True
        result["height"] = height
        result["platform_processor"] = proc
        result["receipt"] = h[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = probe_skill_pin_height()
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local platform.processor seal 20261231_1113)",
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
        "probe_only": PROBE_ONLY,
        "skill_pin_height": SKILL_PIN_HEIGHT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "juniorctl skill-pin height; local platform.processor seal; additive 20261231_1113",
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
    if not PROBE_ONLY or not SKILL_PIN_HEIGHT:
        errors.append("probe flags not true")

    p = probe_skill_pin_height()
    if not p["ok"] or not p["never_downloaded"] or p["socket_opened"]:
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if p.get("height") is None or not isinstance(p["height"], int):
        errors.append("height not probed")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    bad_p = probe_skill_pin_height("/var/run/docker.sock")
    if bad_p.get("rejected") != "docker.sock":
        errors.append("docker path not rejected")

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
        "probe_only": True,
        "skill_pin_height": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "height": p.get("height"),
        "platform_processor": p.get("platform_processor"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local platform.processor seal 20261231_1113)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
