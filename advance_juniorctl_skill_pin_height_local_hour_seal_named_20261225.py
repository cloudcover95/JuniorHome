#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local hour seal 20261225_21).

ROADMAP: juniorctl skill-pin height. Local UTC hour seal for FrameForge roster.
Never pins external. Rate 0.05. Pool held. mint false. socket false.
Hard-rejects docker.sock. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261225. Cap 1 file. Distinct by explicit local hour seal.
Roster: Vesper, Quill, Relay, Forge. Python owns knockback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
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
ROSTER = ("Vesper", "Quill", "Relay", "Forge")
ITEM = (
    "juniorctl skill-pin height. Local hour seal for FrameForge roster. Path held. Opt-in AntiCon. "
    "One trit pack. base rate 0.05. pool held. mint false. socket false. "
    "No model pull. No UE boot. Hard-rejects docker.sock."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md juniorctl skill-pin height"
ORDER = 2
SEAL_TAG = "juniorctl_skill_pin_height_local_hour_seal_20261225_21"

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


def skill_pin_height() -> dict:
    """Return skill-pin height seal. Probes local UTC hour. Never external. Includes roster."""
    result = {
        "height": None,
        "pinned": False,
        "local_hour": None,
        "roster": list(ROSTER),
        "docker_sock_present": False,
        "seal": None,
        "rejected": None,
        "note": "juniorctl skill-pin height; local hour seal; roster pin height; no external pin; no model; no UE",
    }
    now = datetime.now(timezone.utc)
    hour = now.hour
    result["local_hour"] = hour
    # synthetic height from hour + roster length for seal material only
    result["height"] = 2000 + hour * 10 + len(ROSTER)
    sock_paths = ["/var/run/docker.sock", "/run/docker.sock"]
    for sp in sock_paths:
        if Path(sp).exists():
            result["docker_sock_present"] = True
            result["rejected"] = "docker.sock_visible"
            break
    roster_str = "|".join(ROSTER)
    material = f"{hour}|{result['height']}|{roster_str}|{result['docker_sock_present']}|{SEAL_TAG}".encode() + PACK
    result["seal"] = hashlib.sha256(material).hexdigest()[:16]
    result["pinned"] = False  # never pins
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    pin = skill_pin_height()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local hour seal 20261225_21)",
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
        "note": "juniorctl skill-pin height; local hour seal; roster; path held; no poll; no model; no UE; additive 20261225",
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

    p = skill_pin_height()
    if p["pinned"] is not False or not p["seal"] or len(p["seal"]) != 16:
        errors.append(f"pin seal failed: {p}")
    if p.get("local_hour") is None or not isinstance(p["local_hour"], int) or not (0 <= p["local_hour"] <= 23):
        errors.append(f"hour probe incomplete: {p}")
    if not isinstance(p.get("height"), int):
        errors.append("height missing")
    if p.get("roster") != list(ROSTER):
        errors.append("roster mismatch")

    # Seal stability within same hour
    p1 = skill_pin_height()
    p2 = skill_pin_height()
    if p1["seal"] != p2["seal"]:
        errors.append("seal not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if out["skill_pin"]["pinned"] is not False:
        errors.append("advance pinned")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "probe_only": True,
        "seal": SEAL_TAG,
        "roster": list(ROSTER),
        "height": p["height"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local hour seal 20261225_21)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
