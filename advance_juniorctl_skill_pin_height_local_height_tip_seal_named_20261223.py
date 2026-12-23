#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local height tip seal).

ROADMAP Order (do not skip) #1 T13+ — juniorctl skill-pin height.
Overnight owns this. Additive, stdlib only.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No docker.sock. No wrappers on path.py / chain_record.py / record_block.py.
Dated 20261223. Cap 1 file. Distinct by explicit local height tip seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Iterable, List, Tuple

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
BIND = "127.0.0.1"
PORT = 0  # no listen
ITEM = (
    "ROADMAP Order (do not skip) #1 T13+ — juniorctl skill-pin height. "
    "Overnight owns this. Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. "
    "No model pull. No UE boot."
)
TRIT_PACK: Tuple[int, ...] = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #1 T13+"
ORDER = 1
PIN_SEAL_TAG = "local_height_tip_seal_20261223_1428"

_ENC = {0: 0, 1: 1, -1: 2}


def pack_trits(trits: Iterable[int]) -> bytes:
    """Pack trits into bytes. Stdlib only. No external deps."""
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


PACKED = pack_trits(TRIT_PACK)


def anticon() -> dict:
    """Shared legal floor. Rejects mint / socket / UE / model pull / non-loopback / docker.sock."""
    bad: List[str] = []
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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if PORT != 0:
        bad.append("port")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    """True if the path looks like docker.sock. Must reject."""
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("/var/run/docker.sock") or p.endswith("docker.sock")


def skill_pin_height(skill_id: str, extra: str = "") -> dict:
    """Compute pinned height for a juniorctl skill.

    Height is a positive int derived from sha256 of skill_id + trit pack + rate + seal.
    Deterministic, local, no network, no download, no UE.
    """
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "height": None, "anticon": ac, "reason": "floor"}

    if reject_docker_sock(skill_id) or reject_docker_sock(extra):
        return {
            "ok": False,
            "height": None,
            "reason": "docker.sock rejected",
            "skill_id": skill_id,
        }

    body = f"{skill_id}|{RATE}|{POOL}|{extra}|{PIN_SEAL_TAG}".encode() + PACKED
    tip = hashlib.sha256(body).hexdigest()
    # Height: first 8 hex chars as int, always positive, pinned.
    height = int(tip[:8], 16)
    if height == 0:
        height = 1  # never zero

    return {
        "ok": True,
        "skill_id": skill_id,
        "height": height,
        "tip": tip[:16],
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "bind": BIND,
        "anticon": ac,
        "trit_pack": list(TRIT_PACK),
        "seal": PIN_SEAL_TAG,
        "note": "juniorctl skill-pin height; T13+; path held; no model; no UE; no docker.sock; local height tip seal",
    }


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACKED
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    sample = skill_pin_height("vesper")
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local height tip seal)",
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
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_height": sample.get("height"),
        "sample_tip": sample.get("tip"),
        "seal": PIN_SEAL_TAG,
        "note": "juniorctl skill-pin height; local height tip seal; path held; no poll; no model; no UE; additive 20261223",
    }


def selftest() -> int:
    """Run local checks. Exit 0 on pass. No network. No UE. No downloads."""
    errors = []

    # Floor
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    # Constants
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags not false")

    # Trit pack
    try:
        p = pack_trits(TRIT_PACK)
        if not p:
            errors.append("empty pack")
    except Exception as e:
        errors.append(f"pack failed: {e}")

    # Height computation
    h1 = skill_pin_height("vesper")
    if not h1.get("ok") or not isinstance(h1.get("height"), int) or h1["height"] <= 0:
        errors.append(f"bad height for vesper: {h1}")
    if h1.get("seal") != PIN_SEAL_TAG:
        errors.append("seal tag missing")

    h2 = skill_pin_height("quill", "extra")
    if not h2.get("ok") or h2.get("height") == h1.get("height"):
        errors.append("heights not distinct or failed")

    # docker.sock rejection
    bad = skill_pin_height("/var/run/docker.sock")
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad}")

    bad2 = skill_pin_height("ok", extra="docker.sock")
    if bad2.get("ok"):
        errors.append("extra docker.sock not rejected")

    # Determinism
    h3 = skill_pin_height("vesper")
    if h3.get("height") != h1.get("height") or h3.get("tip") != h1.get("tip"):
        errors.append("not deterministic")

    # No UE
    if any(r.get("ue5_launch") for r in (h1, h2)):
        errors.append("ue5_launch not false")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "selftest": "PASS",
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "sample_height": h1["height"],
        "seal": PIN_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height (local height tip seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
