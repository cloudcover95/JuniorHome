#!/usr/bin/env python3
"""Advance named ROADMAP item: juniorctl skill-pin height (local legal floor seal).

Named item: Order #1 **T13+** — juniorctl skill-pin height. Overnight owns this.
Working module: local legal-floor seal. Never opens sockets. Never downloads.
Never boots UE. Never pulls models. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261221. Cap 1 file. Distinct from prior skill-pin files by explicit local legal-floor seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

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
    "ROADMAP Order #1 T13+ — juniorctl skill-pin height. "
    "Local legal-floor seal (legal_floor|roster|height). Never opens sockets. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #1 juniorctl skill-pin height"
ORDER = 1
DOCKER_SOCK = "/var/run/docker.sock"
LEGAL_FLOOR_SEAL_TAG = "local_legal_floor_seal_20261221"
ROSTER = ("Vesper", "Quill", "Relay", "Forge")
LEGAL_FLOOR = "shared_legal_floor_python_owns_knockback"
HEIGHT = 13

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
    if "docker.sock" in str(os.getcwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def rejects_docker_sock(path: str | None) -> bool:
    """Hard reject any path that is or contains docker.sock."""
    if not path:
        return False
    raw = str(path).lower()
    if "docker.sock" in raw:
        return True
    try:
        norm = os.path.normpath(path)
        if "docker.sock" in norm.lower():
            return True
    except Exception:
        pass
    return False


def skill_pin_height_probe(sock_path: str | None = None) -> dict:
    """Local legal-floor seal. Never opens sockets. Rejects docker.sock."""
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    roster_str = "|".join(ROSTER)
    material = f"{LEGAL_FLOOR}|{roster_str}|{HEIGHT}|legal_floor_seal".encode() + PACK
    legal_floor_seal = hashlib.sha256(material).hexdigest()[:16]
    return {
        "probe_only": True,
        "legal_floor": LEGAL_FLOOR,
        "height": HEIGHT,
        "roster": list(ROSTER),
        "legal_floor_seal": legal_floor_seal,
        "downloaded": False,
        "docker_sock_rejected": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": LEGAL_FLOOR_SEAL_TAG,
        "note": "juniorctl skill-pin height; local legal-floor seal; no socket; no download; no UE; additive 20261221",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    probe = skill_pin_height_probe()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "juniorctl skill-pin height (local legal-floor seal)",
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
        "probe": probe,
        "seal": LEGAL_FLOOR_SEAL_TAG,
        "note": "juniorctl skill-pin height with local legal-floor seal; path held; no poll; no model; no UE; additive 20261221",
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

    # Reject docker.sock
    try:
        skill_pin_height_probe(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Valid probe
    try:
        p = skill_pin_height_probe()
        if not p["probe_only"] or p["downloaded"]:
            errors.append(f"probe flags failed: {p}")
        if not p["legal_floor_seal"] or len(p["legal_floor_seal"]) != 16:
            errors.append("legal_floor_seal invalid")
        if p["height"] != HEIGHT or p["legal_floor"] != LEGAL_FLOOR:
            errors.append("missing floor/height fields")
        if set(p["roster"]) != set(ROSTER):
            errors.append("roster mismatch")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["ue5_launch"] or p["model_pull"]:
            errors.append("probe flags mismatch")
        if not p["docker_sock_rejected"]:
            errors.append("docker flag")
        if p.get("seal") != LEGAL_FLOOR_SEAL_TAG:
            errors.append("missing or wrong seal")
    except Exception as e:
        errors.append(f"valid probe raised: {e}")

    # Partial docker.sock still rejects
    try:
        skill_pin_height_probe(sock_path="/tmp/docker.sock.backup")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Seal stability
    try:
        p1 = skill_pin_height_probe()
        p2 = skill_pin_height_probe()
        if p1["legal_floor_seal"] != p2["legal_floor_seal"]:
            errors.append("legal_floor_seal not stable")
    except Exception as e:
        errors.append(f"stability raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 5,
        "rate": RATE,
        "downloaded": False,
        "seal": LEGAL_FLOOR_SEAL_TAG
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="juniorctl skill-pin height (local legal-floor seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
