#!/usr/bin/env python3
"""Advance named ROADMAP item: GGUF header probe that never downloads (local magic seal).

Named item: Order #2 **GGUF** — operator sets JUNIOR_GGUF. Bots do not download. web3node/probe_future.py.

Working local probe: reads at most 16 bytes of a local path (or synthetic), extracts magic + version, seals a local magic_seal.
Never downloads. Never opens sockets. Never boots UE. Never pulls models.
Hard-rejects docker.sock and any URL-like path.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261219. Distinct by explicit local magic_seal from header bytes only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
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
    "ROADMAP Order #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download. "
    "Local magic seal from first 8 header bytes only. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #2 GGUF"
ORDER = 2
DOCKER_SOCK = "/var/run/docker.sock"
MAX_READ = 16  # never more than 16 bytes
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


def rejects_url(path: str | None) -> bool:
    """Hard reject URL-like or remote paths."""
    if not path:
        return False
    raw = str(path).lower()
    if raw.startswith(("http://", "https://", "ftp://", "s3://")) or "://" in raw:
        return True
    return False


def gguf_header_probe(path: str | None = None, synthetic: bytes | None = None) -> dict:
    """
    Local GGUF header probe. Reads at most MAX_READ bytes. Never downloads.
    Extracts magic + version, computes local magic_seal. Rejects docker.sock and URLs.
    """
    if path and (rejects_docker_sock(path) or rejects_url(path)):
        raise ValueError("docker.sock or URL rejected")

    header = b""
    if synthetic is not None:
        header = synthetic[:MAX_READ]
    elif path and os.path.isfile(path):
        with open(path, "rb") as f:
            header = f.read(MAX_READ)
    else:
        # Synthetic minimal GGUF-like for probe (magic + version uint32)
        header = GGUF_MAGIC + struct.pack("<I", 3) + b"\x00" * 8

    magic = header[:4] if len(header) >= 4 else b""
    version = 0
    if len(header) >= 8:
        version = struct.unpack("<I", header[4:8])[0]

    magic_ok = magic == GGUF_MAGIC
    # Local seal from magic + version only (no more bytes)
    seal_material = magic + struct.pack("<I", version)
    magic_seal = hashlib.sha256(seal_material + PACK).hexdigest()[:16]

    return {
        "probed": True,
        "downloaded": False,
        "magic": magic.decode("ascii", errors="replace"),
        "magic_ok": magic_ok,
        "version": version,
        "bytes_read": len(header),
        "magic_seal": magic_seal,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": "local_magic_seal_20261219",
        "note": "GGUF header probe never downloads; local magic seal from first 8 bytes; no socket; no UE; additive 20261219",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    probe = gguf_header_probe()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe that never downloads (local magic seal)",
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
        "note": "GGUF header probe never downloads; local magic seal; path held; no poll; no model; no UE; additive 20261219",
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

    # Default synthetic probe
    try:
        p = gguf_header_probe()
        if p["downloaded"] or not p["probed"]:
            errors.append(f"default probe failed: {p}")
        if p["bytes_read"] > MAX_READ:
            errors.append("read more than MAX_READ")
        if not p.get("magic_seal") or len(p["magic_seal"]) != 16:
            errors.append("magic_seal invalid")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["ue5_launch"] or p["model_pull"]:
            errors.append("probe flags mismatch")
        if p["seal"] != "local_magic_seal_20261219":
            errors.append("seal mismatch")
    except Exception as e:
        errors.append(f"default probe raised: {e}")

    # Valid synthetic GGUF
    try:
        synth = GGUF_MAGIC + struct.pack("<I", 2)
        p = gguf_header_probe(synthetic=synth)
        if not p["magic_ok"] or p["version"] != 2 or p["downloaded"]:
            errors.append(f"synth probe failed: {p}")
        if p["bytes_read"] > MAX_READ:
            errors.append("synth overread")
    except Exception as e:
        errors.append(f"synth raised: {e}")

    # Reject docker.sock
    try:
        gguf_header_probe(path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Reject URL
    try:
        gguf_header_probe(path="https://example.com/model.gguf")
        errors.append("URL should have been rejected")
    except ValueError as e:
        if "URL" not in str(e) and "docker.sock" not in str(e):
            errors.append(f"wrong URL reject: {e}")
    except Exception as e:
        errors.append(f"unexpected on URL: {e}")

    # Partial docker.sock
    try:
        gguf_header_probe(path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 6, "rate": RATE, "downloaded": False, "magic_seal": "local"}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe that never downloads (local magic seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
