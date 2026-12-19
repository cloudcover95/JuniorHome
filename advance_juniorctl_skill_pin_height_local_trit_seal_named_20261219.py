#!/usr/bin/env python3
"""Advance named item: juniorctl skill-pin height (local trit seal).

Named item: juniorctl skill-pin height for FrameForge roster (Vesper, Quill, Relay, Forge).
Local trit seal from shared legal floor + roster hash. Never opens sockets.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261219. Cap 1 file. Distinct from prior pin modules by trit seal.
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
BIND = "127.0.0.1"
ITEM = (
    "juniorctl skill-pin height. "
    "FrameForge roster Vesper Quill Relay Forge. Shared legal floor. "
    "Local trit seal. Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "juniorctl skill-pin"
ORDER = 0
ROSTER = ("Vesper", "Quill", "Relay", "Forge")
LEGAL_FLOOR = "shared legal floor FrameForge roster"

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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def rejects_docker_sock(path: str | None) -> bool:
    if not path:
        return False
    raw = str(path).lower()
    return "docker.sock" in raw


def local_trit_seal(roster: tuple | None = None, path: str | None = None) -> dict:
    """Compute local trit seal for skill-pin height. Never opens socket. Never downloads."""
    result = {
        "score": None,
        "sealed": False,
        "rejected": None,
        "downloaded": False,
        "socket_opened": False,
        "roster": list(ROSTER),
        "note": "local trit seal only; no network; no mint",
    }
    if path and rejects_docker_sock(path):
        result["rejected"] = "docker.sock_rejected"
        return result
    if roster is None:
        roster = ROSTER
    raw = json.dumps({"roster": list(roster), "legal": LEGAL_FLOOR, "rate": RATE}, sort_keys=True).encode()
    h = hashlib.sha256(raw + PACK + LEGAL_FLOOR.encode()).digest()
    trits = [((b % 3) - 1) for b in h[:6]]
    result["score"] = trits
    result["sealed"] = True
    result["pack"] = pack(trits).hex()
    result["tip"] = hashlib.sha256(raw + PACK).hexdigest()[:16]
    result["height"] = len(roster)
    return result


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{LEGAL_FLOOR}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    seal = local_trit_seal()
    return {
        "ok": ac["ok"] and seal["sealed"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height local trit seal",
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
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "roster": list(ROSTER),
        "legal_floor": LEGAL_FLOOR,
        "seal": seal,
        "note": "juniorctl skill-pin height; local trit seal; path held; no poll; no model; no UE; additive 20261219",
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
    # Normal seal
    r = local_trit_seal()
    if not r["sealed"] or r["score"] is None or r["downloaded"] or r["socket_opened"] or len(r["score"]) != 6:
        errors.append(f"normal seal failed: {r}")
    if r.get("height") != 4 or r.get("roster") != list(ROSTER):
        errors.append("roster height mismatch")
    # docker.sock reject
    r = local_trit_seal(path="/var/run/docker.sock")
    if r["sealed"] or r["rejected"] != "docker.sock_rejected":
        errors.append(f"docker.sock reject failed: {r}")
    # Deterministic
    r1 = local_trit_seal(ROSTER)
    r2 = local_trit_seal(ROSTER)
    if r1["score"] != r2["score"] or r1["pack"] != r2["pack"]:
        errors.append("not deterministic")
    # Custom roster still seals
    r = local_trit_seal(("Vesper", "Quill"))
    if not r["sealed"] or r["height"] != 2:
        errors.append("custom roster failed")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 6, "rate": RATE, "socket": False, "mint": False, "roster": list(ROSTER)}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="juniorctl skill-pin height local trit seal")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
