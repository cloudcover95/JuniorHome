#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

ROADMAP: i2sd local receipt on loopback :8767.
Emits a deterministic receipt hash from bind+port+trit+rate.
Rejects any path containing docker.sock. Never binds, never listens,
never downloads, never boots UE5.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path/chain/record.
Dated 20261223. Distinct by explicit local port receipt seal.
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
OPT_IN = True
ANTICON = True
NO_DOCKER_SOCK = True
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Local port receipt seal. Path held. Opt-in AntiCon. "
    "One trit pack. base rate 0.05. pool held. mint false. socket false. "
    "No model pull. No UE boot."
)
TRIT_PACK: Tuple[int, ...] = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md i2sd 127.0.0.1:8767"
ORDER = 2
PORT_RECEIPT_SEAL_TAG = "i2sd_local_port_receipt_seal_20261223_1717"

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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if PORT != 8767:
        bad.append("port")
    if not NO_DOCKER_SOCK:
        bad.append("no_docker_sock")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    """True if the path looks like docker.sock. Must reject."""
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("/var/run/docker.sock") or p.endswith("docker.sock")


def i2sd_receipt(extra: str = "") -> dict:
    """Emit deterministic local receipt for i2sd 127.0.0.1:8767.

    Receipt is sha256 of bind|port|rate|seal|extra + trit pack.
    Rejects docker.sock in extra. Never opens a socket. Never downloads.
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

    body = f"{BIND}|{PORT}|{RATE}|{POOL}|{PORT_RECEIPT_SEAL_TAG}|{extra}".encode() + PACKED
    receipt = hashlib.sha256(body).hexdigest()
    return {
        "ok": True,
        "bind": BIND,
        "port": PORT,
        "receipt": receipt[:16],
        "full": receipt,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "anticon": ac,
        "trit_pack": list(TRIT_PACK),
        "seal_tag": PORT_RECEIPT_SEAL_TAG,
        "note": "i2sd 127.0.0.1:8767 receipt; rejects docker.sock; no socket open; path held; additive 20261223",
    }


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACKED
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    sample = i2sd_receipt()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt rejects docker.sock",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "no_docker_sock": NO_DOCKER_SOCK,
        "bind": BIND,
        "port": PORT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_receipt": sample.get("receipt"),
        "seal_tag": PORT_RECEIPT_SEAL_TAG,
        "note": "i2sd local port receipt seal; rejects docker.sock; additive 20261223; no socket; no UE",
    }


def selftest() -> int:
    """Run local checks. Exit 0 on pass. No network. No UE. No downloads. No socket."""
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
    if not NO_DOCKER_SOCK or BIND != "127.0.0.1" or PORT != 8767:
        errors.append("bind/port/no_docker_sock wrong")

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

    bad2 = i2sd_receipt("docker.sock")
    if bad2.get("ok"):
        errors.append("docker.sock not rejected")

    # Determinism
    r3 = i2sd_receipt()
    if r3.get("receipt") != r1.get("receipt"):
        errors.append("not deterministic")

    # Seal presence
    if r1.get("seal_tag") != PORT_RECEIPT_SEAL_TAG:
        errors.append("seal_tag missing or wrong")

    # Advance tip
    adv = advance()
    if not adv["ok"] or not adv["tip"] or not adv["sample_receipt"]:
        errors.append("advance failed")
    if adv["socket"] is not False or adv["ue5_launch"] is not False:
        errors.append("advance flags not held false")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "selftest": "PASS",
        "checks": 9,
        "sample_receipt": r1["receipt"],
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
        "seal_tag": PORT_RECEIPT_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local port receipt seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args, rest = parser.parse_known_args()
    if args.selftest:
        sys.exit(selftest())
    extra = rest[0] if rest else ""
    out = i2sd_receipt(extra)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
