#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local tip height seal).

juniorctl skill-pin height. Local deterministic height and tip seal from skill id + trit pack.
Rejects docker.sock. Never downloads. Never boots UE5.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261224. Distinct by explicit local tip height seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
PORT = 0  # no listen
ITEM = (
    "juniorctl skill-pin height. Local tip height seal. "
    "Deterministic height and tip from skill id + trit pack. Rejects docker.sock. "
    "Never downloads. Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "juniorctl skill-pin height local tip height seal"
ORDER = 1
SEAL_TAG = "local_skill_pin_tip_height_seal_20261224"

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
    if PORT != 0:
        bad.append("port")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(s: str) -> bool:
    if not s:
        return False
    p = s.lower().replace("\\", "/")
    return "docker.sock" in p


def skill_pin_height(skill_id: str, extra: str = "") -> dict:
    """Compute pinned height and tip seal for a juniorctl skill. Local, deterministic, no network."""
    result = {
        "ok": False,
        "skill_id": skill_id,
        "height": None,
        "tip": None,
        "tip_height_seal": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "juniorctl skill-pin height; local tip height seal; rejects docker.sock; no download; no UE",
    }
    try:
        if reject_docker_sock(skill_id) or reject_docker_sock(extra):
            result["rejected"] = "docker.sock"
            return result
        body = f"{skill_id}|{RATE}|{POOL}|{extra}|{SEAL_TAG}".encode() + PACK
        tip = hashlib.sha256(body).hexdigest()
        height = int(tip[:8], 16)
        if height == 0:
            height = 1
        tip_seal = hashlib.sha256(tip.encode() + PACK).hexdigest()[:16]
        result["ok"] = True
        result["height"] = height
        result["tip"] = tip[:16]
        result["tip_height_seal"] = tip_seal
    except Exception as e:
        result["rejected"] = f"error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    sample = skill_pin_height("vesper")
    return {
        "ok": ac["ok"] and sample["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local tip height seal)",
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
        "sample_height": sample,
        "note": "juniorctl skill-pin height; local tip height seal; path held; no poll; no model; no UE; additive 20261224",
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

    # Height
    h = skill_pin_height("vesper")
    if not h["ok"] or not isinstance(h.get("height"), int) or h["height"] <= 0:
        errors.append(f"height failed: {h}")
    if not h.get("tip_height_seal") or len(h["tip_height_seal"]) != 16:
        errors.append(f"tip height seal missing: {h}")
    if h.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if reject_docker_sock("docker.sock") is not True:
        errors.append("docker.sock reject broken")

    # Rejection
    bad = skill_pin_height("/var/run/docker.sock")
    if bad.get("ok") or bad.get("rejected") != "docker.sock":
        errors.append(f"docker.sock not rejected: {bad}")

    # Determinism
    h1 = skill_pin_height("quill", "extra")
    h2 = skill_pin_height("quill", "extra")
    if h1["height"] != h2["height"] or h1["tip"] != h2["tip"] or h1["tip_height_seal"] != h2["tip_height_seal"]:
        errors.append("not deterministic")

    # Distinct
    h3 = skill_pin_height("relay")
    if h3["height"] == h1["height"]:
        errors.append("heights not distinct")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "seal": SEAL_TAG,
        "sample_height": h["height"],
        "sample_tip_seal": h["tip_height_seal"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local tip height seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
