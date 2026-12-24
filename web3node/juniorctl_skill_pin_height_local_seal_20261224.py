#!/usr/bin/env python3
"""juniorctl skill-pin height with local seal.

Advances working module: juniorctl skill-pin height.
Computes deterministic pinned height from skill id + trit pack + rate.
Rejects docker.sock. Local seal via sha256 tip. Never downloads. No UE boot.
Rate 0.05. Pool held. mint false. socket false.
Stdlib only. Additive. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261224. Distinct from prior skill-pin files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Iterable, List, Tuple

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
BIND = "127.0.0.1"
PORT = 0

TRIT_PACK: Tuple[int, ...] = (1, 0, -1, 1, 0, -1)

_ENC = {0: 0, 1: 1, -1: 2}


def pack_trits(trits: Iterable[int]) -> bytes:
    """Pack trits into bytes. Stdlib only."""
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
    """Shared legal floor. Rejects mint / socket / UE / model pull / non-loopback."""
    bad: List[str] = []
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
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
    """Compute pinned height for a juniorctl skill with local seal.

    Height is a positive int derived from sha256 of skill_id + trit pack + rate.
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

    body = f"{skill_id}|{RATE}|{POOL}|{extra}|local-seal".encode() + PACKED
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
        "seal": "local",
        "note": "juniorctl skill-pin height local seal; T13+; path held; no model; no UE; no docker.sock; 20261224",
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

    # Seal present
    if h1.get("seal") != "local":
        errors.append("seal missing")

    # No UE
    if any(r.get("ue5_launch") for r in (h1, h2)):
        errors.append("ue5_launch not false")

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "ok": True,
        "selftest": "pass",
        "sample_height": h1["height"],
        "sample_tip": h1["tip"],
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
        "seal": "local",
        "dated": "20261224",
    }, indent=2))
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv or "-t" in sys.argv:
        sys.exit(selftest())
    # Default: compute for argv skill or "default"
    skill = sys.argv[1] if len(sys.argv) > 1 else "default"
    out = skill_pin_height(skill)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
