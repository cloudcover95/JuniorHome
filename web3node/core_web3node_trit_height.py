#!/usr/bin/env python3
"""Core web3node trit height.

Core function for JuniorHome web3node. Computes a deterministic local height
from a trit pack + sha256. Usable by juniorctl skill-pin or other held paths.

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
PORT = 0  # no listen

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
    if PORT != 0:
        bad.append("port")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    """True if the path looks like docker.sock. Must reject."""
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("/var/run/docker.sock") or p.endswith("docker.sock")


def trit_height(key: str, extra: str = "") -> dict:
    """Compute deterministic local height from key + trit pack.

    Height is a positive int derived from sha256 of key + trit pack + rate.
    Deterministic, local, no network, no download, no UE.
    """
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "height": None, "anticon": ac, "reason": "floor"}

    if reject_docker_sock(key) or reject_docker_sock(extra):
        return {
            "ok": False,
            "height": None,
            "reason": "docker.sock rejected",
            "key": key,
        }

    body = f"{key}|{RATE}|{POOL}|{extra}".encode() + PACKED
    tip = hashlib.sha256(body).hexdigest()
    # Height: first 8 hex chars as int, always positive, pinned.
    height = int(tip[:8], 16)
    if height == 0:
        height = 1  # never zero

    return {
        "ok": True,
        "key": key,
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
        "note": "core web3node trit height; path held; no model; no UE; no docker.sock; additive",
    }


def selftest() -> dict:
    """Verify height computation, docker.sock rejection, determinism, floor."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "anticon", "reject": ac["reject"]}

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

    # Height computation
    h1 = trit_height("vesper")
    if not h1.get("ok") or not isinstance(h1.get("height"), int) or h1["height"] <= 0:
        return {"ok": False, "reason": "bad height for vesper", "got": h1}

    h2 = trit_height("quill", "extra")
    if not h2.get("ok") or h2.get("height") == h1.get("height"):
        return {"ok": False, "reason": "heights not distinct or failed"}

    # docker.sock rejection
    bad = trit_height("/var/run/docker.sock")
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        return {"ok": False, "reason": "docker.sock not rejected", "got": bad}

    bad2 = trit_height("ok", extra="docker.sock")
    if bad2.get("ok"):
        return {"ok": False, "reason": "extra docker.sock not rejected"}

    # Determinism
    h3 = trit_height("vesper")
    if h3.get("height") != h1.get("height") or h3.get("tip") != h1.get("tip"):
        return {"ok": False, "reason": "not deterministic"}

    # No UE
    if any(r.get("ue5_launch") for r in (h1, h2)):
        return {"ok": False, "reason": "ue5_launch not false"}

    tip = hashlib.sha256(
        f"core-web3node-trit-height|{RATE}|{POOL}".encode() + PACKED
    ).hexdigest()[:16]
    return {
        "ok": True,
        "tip": tip,
        "sample_height": h1["height"],
        "sample_tip": h1["tip"],
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": False,
        "model_pull": False,
        "note": "core web3node trit height; deterministic local; rejects docker.sock; additive 20261216",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Core web3node trit height")
    ap.add_argument("--selftest", action="store_true", help="run self-test and exit")
    ap.add_argument("key", nargs="?", default="default", help="key for height")
    ap.add_argument("--extra", default="", help="extra string")
    args = ap.parse_args()
    if args.selftest:
        out = selftest()
        print(json.dumps(out, indent=2))
        return 0 if out["ok"] else 1
    out = trit_height(args.key, args.extra)
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
