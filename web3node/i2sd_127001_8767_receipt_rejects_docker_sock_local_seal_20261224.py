#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock with local seal.

Advances working module: i2sd 127.0.0.1:8767 receipt that rejects docker.sock.
Builds a deterministic local receipt for the loopback bind. Hard-rejects any docker.sock path.
Never opens the socket. Never downloads. No UE boot.
Rate 0.05. Pool held. mint false. socket false.
Stdlib only. Additive. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261224. Distinct from prior i2sd files this hour.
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
PORT = 8767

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
    """Shared legal floor. Rejects mint / socket / UE / model pull / non-loopback / wrong port."""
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
    if PORT != 8767:
        bad.append("port")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    """True if the path looks like docker.sock. Must reject."""
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("/var/run/docker.sock") or p.endswith("docker.sock")


def i2sd_receipt(extra: str = "") -> dict:
    """Build local receipt for i2sd 127.0.0.1:8767. Rejects docker.sock.

    Receipt is a sha256 tip of bind+port+rate+trit pack. Deterministic, local, no network.
    """
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "receipt": None, "anticon": ac, "reason": "floor"}

    if reject_docker_sock(extra):
        return {
            "ok": False,
            "receipt": None,
            "reason": "docker.sock rejected",
            "extra": extra,
        }

    body = f"{BIND}|{PORT}|{RATE}|{POOL}|{extra}|local-seal".encode() + PACKED
    tip = hashlib.sha256(body).hexdigest()
    receipt = tip[:16]

    return {
        "ok": True,
        "bind": BIND,
        "port": PORT,
        "receipt": receipt,
        "tip": tip[:32],
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "anticon": ac,
        "trit_pack": list(TRIT_PACK),
        "seal": "local",
        "note": "i2sd 127.0.0.1:8767 receipt rejects docker.sock; local seal; path held; no model; no UE; 20261224",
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
    if BIND != "127.0.0.1" or PORT != 8767:
        errors.append("bind/port wrong")

    # Trit pack
    try:
        p = pack_trits(TRIT_PACK)
        if not p:
            errors.append("empty pack")
    except Exception as e:
        errors.append(f"pack failed: {e}")

    # Receipt
    r1 = i2sd_receipt()
    if not r1.get("ok") or not r1.get("receipt") or len(r1["receipt"]) != 16:
        errors.append(f"bad receipt: {r1}")

    r2 = i2sd_receipt("extra")
    if not r2.get("ok") or r2.get("receipt") == r1.get("receipt"):
        errors.append("receipts not distinct or failed")

    # docker.sock rejection
    bad = i2sd_receipt("/var/run/docker.sock")
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad}")

    bad2 = i2sd_receipt("ok")  # should pass
    if not bad2.get("ok"):
        errors.append("clean extra failed")

    # Determinism
    r3 = i2sd_receipt()
    if r3.get("receipt") != r1.get("receipt") or r3.get("tip") != r1.get("tip"):
        errors.append("not deterministic")

    # Seal present
    if r1.get("seal") != "local":
        errors.append("seal missing")

    # No UE
    if any(r.get("ue5_launch") for r in (r1, r2)):
        errors.append("ue5_launch not false")

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "ok": True,
        "selftest": "pass",
        "sample_receipt": r1["receipt"],
        "sample_tip": r1["tip"],
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
        "seal": "local",
        "dated": "20261224",
        "bind": BIND,
        "port": PORT,
    }, indent=2))
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv or "-t" in sys.argv:
        sys.exit(selftest())
    extra = sys.argv[1] if len(sys.argv) > 1 else ""
    out = i2sd_receipt(extra)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
