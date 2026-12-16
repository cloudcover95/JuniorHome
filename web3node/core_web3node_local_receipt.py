#!/usr/bin/env python3
"""Core web3node local receipt.

Core function for JuniorHome web3node. Computes a deterministic local receipt
from a trit pack + sha256. Usable by juniorctl skill-pin, i2sd, or other held paths.

Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No docker.sock. No wrappers on path.py / chain_record.py / record_block.py.

Local only. Never downloads. Never launches. Additive.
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
PORT = 8767  # conceptual i2sd bind, never actually opens

# One trit pack, same as other held path slices.
TRIT_PACK: Tuple[int, ...] = (1, 0, -1, 1, 0, -1)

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
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    """True if the path looks like docker.sock. Must reject."""
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("/var/run/docker.sock") or p.endswith("docker.sock")


def local_receipt(key: str, extra: str = "") -> dict:
    """Compute deterministic local receipt from key + trit pack.

    Receipt is a 16-hex tip derived from sha256 of key + trit pack + rate + pool.
    Deterministic, local, no network, no download, no UE.
    """
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "receipt": None, "anticon": ac, "reason": "floor"}

    if reject_docker_sock(key) or reject_docker_sock(extra):
        return {
            "ok": False,
            "receipt": None,
            "reason": "docker.sock rejected",
            "key": key,
            "extra": extra,
        }

    body = f"{key}|{extra}|{RATE}|{POOL}".encode() + PACKED
    tip = hashlib.sha256(body).hexdigest()[:16]
    # Height-like positive int from first 8 hex chars for compatibility
    height = int(tip[:8], 16) % (2**31 - 1) or 1

    return {
        "ok": True,
        "receipt": tip,
        "height": height,
        "key": key,
        "extra": extra,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": False,
        "model_pull": False,
        "bind": BIND,
        "port": PORT,
        "anticon": ac,
        "trit_pack": list(TRIT_PACK),
        "note": "core web3node local receipt; deterministic; rejects docker.sock; additive",
    }


def selftest() -> dict:
    """Self-test: constants, pack, receipt computation, docker reject, determinism."""
    # Constants
    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        return {"ok": False, "reason": "constants"}

    # Trit pack
    try:
        p = pack_trits(TRIT_PACK)
        if not p:
            return {"ok": False, "reason": "empty pack"}
    except Exception as e:
        return {"ok": False, "reason": f"pack failed: {e}"}

    # Receipt computation
    r1 = local_receipt("vesper")
    if not r1.get("ok") or not r1.get("receipt") or len(r1["receipt"]) != 16:
        return {"ok": False, "reason": "bad receipt for vesper", "got": r1}

    r2 = local_receipt("quill", "extra")
    if not r2.get("ok") or r2.get("receipt") == r1.get("receipt"):
        return {"ok": False, "reason": "receipts not distinct or failed"}

    # docker.sock rejection
    bad = local_receipt("/var/run/docker.sock")
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        return {"ok": False, "reason": "docker.sock not rejected", "got": bad}

    bad2 = local_receipt("ok", extra="docker.sock")
    if bad2.get("ok"):
        return {"ok": False, "reason": "extra docker.sock not rejected"}

    # Determinism
    r3 = local_receipt("vesper")
    if r3.get("receipt") != r1.get("receipt") or r3.get("height") != r1.get("height"):
        return {"ok": False, "reason": "not deterministic"}

    # No UE
    if any(r.get("ue5_launch") for r in (r1, r2)):
        return {"ok": False, "reason": "ue5_launch not false"}

    tip = hashlib.sha256(
        f"core-web3node-local-receipt|{RATE}|{POOL}".encode() + PACKED
    ).hexdigest()[:16]
    return {
        "ok": True,
        "tip": tip,
        "sample_receipt": r1["receipt"],
        "sample_height": r1["height"],
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": False,
        "model_pull": False,
        "note": "core web3node local receipt; deterministic local; rejects docker.sock; additive 20261216",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Core web3node local receipt")
    ap.add_argument("--selftest", action="store_true", help="run self-test and exit")
    ap.add_argument("key", nargs="?", default="default", help="key for receipt")
    ap.add_argument("--extra", default="", help="extra string")
    args = ap.parse_args()
    if args.selftest:
        out = selftest()
        print(json.dumps(out, indent=2))
        return 0 if out["ok"] else 1
    out = local_receipt(args.key, args.extra)
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
