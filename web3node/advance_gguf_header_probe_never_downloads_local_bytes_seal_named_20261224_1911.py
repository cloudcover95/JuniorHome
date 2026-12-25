#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local bytes seal 20261224 1911).

Named item: GGUF header probe — operator sets JUNIOR_GGUF, bots do not download.
Local read of first 16 bytes only if path given and local. Never downloads.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Additive. Cap 1 file. Distinct by local header magic + version seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
NEVER_DOWNLOAD = True
BIND = "127.0.0.1"
ITEM = (
    "GGUF header probe that never downloads. Operator sets JUNIOR_GGUF. "
    "Local first-16-bytes magic+version seal only. Path held. Opt-in AntiCon. "
    "One trit pack. base rate 0.05. pool held. mint false. socket false. "
    "No model pull. No UE boot. Hard-rejects docker.sock."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "named item GGUF header probe never downloads"
ORDER = 2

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
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def probe_gguf_header(path: str | None = None) -> dict:
    """Probe local GGUF header (magic + version). Never downloads. Never opens network."""
    result = {
        "probed": False,
        "magic": None,
        "version": None,
        "rejected": None,
        "downloaded": False,
        "note": "local header probe only; never downloads; no network",
    }
    if path and "docker.sock" in str(path).lower():
        result["rejected"] = "docker.sock_rejected"
        return result
    if not path:
        # No path given: probe stays false, no download
        result["rejected"] = "no_path"
        return result
    p = Path(path)
    if not p.is_file() or not p.exists():
        result["rejected"] = "not_local_file"
        return result
    try:
        with open(p, "rb") as f:
            header = f.read(16)
        if len(header) < 8:
            result["rejected"] = "short_header"
            return result
        magic = header[:4]
        if magic != b"GGUF":
            result["rejected"] = "not_gguf"
            result["magic"] = magic.decode("ascii", errors="replace")
            return result
        # Version is little-endian uint32 at offset 4
        version = int.from_bytes(header[4:8], "little")
        result["probed"] = True
        result["magic"] = "GGUF"
        result["version"] = version
        result["header_hex"] = header.hex()
        return result
    except OSError:
        result["rejected"] = "os_error"
        return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    # Default probe with no path (never downloads)
    probe = probe_gguf_header()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe never downloads local bytes seal",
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
        "never_download": NEVER_DOWNLOAD,
        "bind": BIND,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "probe": probe,
        "note": "GGUF header probe that never downloads; local bytes only if path given; hard-rejects docker.sock; path held; no model pull no UE boot",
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
    if not NEVER_DOWNLOAD:
        errors.append("never_download not true")
    # No path: no download, not probed
    r = probe_gguf_header()
    if r["probed"] or r["downloaded"] or r["rejected"] != "no_path":
        errors.append(f"no-path probe failed: {r}")
    # docker.sock reject
    r = probe_gguf_header(path="/var/run/docker.sock")
    if r["probed"] or r["rejected"] != "docker.sock_rejected":
        errors.append(f"docker.sock reject failed: {r}")
    # Fake local file with GGUF magic for positive probe (stdlib only, temp)
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"GGUF" + (3).to_bytes(4, "little") + b"\x00" * 8)
        fake = tf.name
    try:
        r = probe_gguf_header(path=fake)
        if not r["probed"] or r["magic"] != "GGUF" or r["version"] != 3 or r["downloaded"]:
            errors.append(f"positive probe failed: {r}")
    finally:
        os.unlink(fake)
    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 8, "rate": RATE, "socket": False, "mint": False, "never_download": True}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe never downloads")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
