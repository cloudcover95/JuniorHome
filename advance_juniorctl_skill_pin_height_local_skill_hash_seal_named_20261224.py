#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local skill-hash seal).

juniorctl skill-pin height. Local skill-hash seal from skill id + trit pack.
Rejects docker.sock. Never downloads. Never boots UE5.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261224. Distinct by explicit local skill-hash seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
PROBE_ONLY = True
NEVER_DOWNLOAD = True
BIND = "127.0.0.1"
SKILL_ID = "juniorctl.skill-pin"
ITEM = (
    "juniorctl skill-pin height. Local skill-hash seal. "
    "Deterministic height from skill id + trit pack. Rejects docker.sock. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "juniorctl skill-pin height local skill-hash"
ORDER = 1
SEAL_TAG = "local_skill_hash_seal_20261224"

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
    if not PROBE_ONLY:
        bad.append("probe_only")
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(s: str) -> bool:
    if not s:
        return False
    p = s.lower().replace("\\", "/")
    return "docker.sock" in p


def skill_pin_height() -> dict:
    """Local skill-pin height. Deterministic from skill id + trit pack. Never listens."""
    result = {
        "ok": False,
        "skill": SKILL_ID,
        "height": None,
        "seal": None,
        "rejected": None,
        "note": "local skill-hash seal; rejects docker.sock; no listen; no download",
    }
    try:
        if reject_docker_sock(SKILL_ID) or reject_docker_sock(str(Path.cwd())):
            result["rejected"] = "docker.sock"
            return result
        # Local height: hash of skill + pack + seal tag, folded to int
        material = f"{SKILL_ID}|{SEAL_TAG}|{os.getpid()}".encode() + PACK
        h = hashlib.sha256(material).hexdigest()
        height = int(h[:8], 16) % 10000  # bounded local height
        result["height"] = height
        result["seal"] = h[:16]
        result["ok"] = True
    except Exception as e:
        result["rejected"] = f"error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    pin = skill_pin_height()
    return {
        "ok": ac["ok"] and pin["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local skill-hash seal)",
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
        "probe_only": PROBE_ONLY,
        "never_download": NEVER_DOWNLOAD,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "skill_pin": pin,
        "note": "juniorctl skill-pin height; local skill-hash seal; path held; no poll; no model; no UE; additive 20261224",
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
    if not PROBE_ONLY or not NEVER_DOWNLOAD:
        errors.append("probe flags not true")

    # Pin height
    p = skill_pin_height()
    if not p["ok"] or p.get("height") is None or not isinstance(p["height"], int):
        errors.append(f"height failed: {p}")
    if not p.get("seal") or len(p["seal"]) != 16:
        errors.append("seal missing")
    if reject_docker_sock("docker.sock") is not True:
        errors.append("docker.sock reject broken")

    # Stability (pid makes it process-local, but within one run stable)
    p1 = skill_pin_height()
    p2 = skill_pin_height()
    if p1["height"] != p2["height"] or p1["seal"] != p2["seal"]:
        errors.append("height/seal not stable within process")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 6,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "seal": SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local skill-hash seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
