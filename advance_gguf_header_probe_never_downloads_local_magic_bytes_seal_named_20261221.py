#!/usr/bin/env python3
"""Advance named ROADMAP item: GGUF header probe that never downloads (local magic bytes seal).

Named item: GGUF header probe that never downloads.
Working probe: verifies local synthetic magic bytes only. Never opens network. Never downloads. Never boots UE.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261221. Distinct by explicit local magic bytes seal from prior probes.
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
    "GGUF header probe that never downloads. "
    "Local magic bytes seal. Never opens network. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "GGUF header probe"
ORDER = 4
DOCKER_SOCK = "/var/run/docker.sock"
MAGIC_BYTES_SEAL_TAG = "local_magic_bytes_seal_20261221"
GGUF_MAGIC = b"GGUF"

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


def probe_gguf_magic(header: bytes | None = None) -> dict:
    """
    Local GGUF header probe. Checks magic bytes only.
    Never downloads. Never opens socket. Rejects docker.sock paths.
    """
    if header is None:
        header = GGUF_MAGIC + b"\x00\x00\x00\x01"  # synthetic local header, version 1

    if len(header) < 4:
        raise ValueError("header too short")

    magic = header[:4]
    is_gguf = magic == GGUF_MAGIC

    material = f"{magic.hex()}|is_gguf={is_gguf}|magic_bytes_seal".encode() + PACK
    magic_seal = hashlib.sha256(material).hexdigest()[:16]

    return {
        "magic": magic.decode("ascii", errors="replace"),
        "is_gguf": is_gguf,
        "magic_seal": magic_seal,
        "downloaded": False,
        "network_opened": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": MAGIC_BYTES_SEAL_TAG,
        "note": "GGUF header probe never downloads; local magic bytes seal; additive 20261221",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    probe = probe_gguf_magic()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe that never downloads (local magic bytes seal)",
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
        "seal": MAGIC_BYTES_SEAL_TAG,
        "note": "GGUF probe with local magic bytes seal; path held; no poll; no model; no UE; additive 20261221",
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

    # Valid synthetic probe
    try:
        p = probe_gguf_magic()
        if not p["is_gguf"]:
            errors.append("synthetic header not recognized as GGUF")
        if p["downloaded"] or p["network_opened"]:
            errors.append("probe claims download or network")
        if not p["magic_seal"] or len(p["magic_seal"]) != 16:
            errors.append("magic_seal invalid")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["ue5_launch"] or p["model_pull"]:
            errors.append("probe flags mismatch")
        if p.get("seal") != MAGIC_BYTES_SEAL_TAG:
            errors.append("missing or wrong seal")
    except Exception as e:
        errors.append(f"valid probe raised: {e}")

    # Non-GGUF magic
    try:
        p = probe_gguf_magic(header=b"NOTG" + b"\x00" * 4)
        if p["is_gguf"]:
            errors.append("non-GGUF should not be is_gguf")
    except Exception as e:
        errors.append(f"non-gguf probe raised: {e}")

    # Short header
    try:
        probe_gguf_magic(header=b"GG")
        errors.append("short header should have raised")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on short: {e}")

    # Seal stability
    try:
        p1 = probe_gguf_magic()
        p2 = probe_gguf_magic()
        if p1["magic_seal"] != p2["magic_seal"]:
            errors.append("magic_seal not stable")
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
        "seal": MAGIC_BYTES_SEAL_TAG
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe that never downloads (local magic bytes seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
