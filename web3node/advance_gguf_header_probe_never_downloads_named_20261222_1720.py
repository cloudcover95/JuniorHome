#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads.

ROADMAP Order (do not skip) #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download.
Local header magic + version probe only. Never downloads. Never launches.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Additive. Stdlib only.
Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261222 1720. Cap 1 file. Distinct from prior probes by header seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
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
PROBE_ONLY = True
FROM_AUTOMATIONS = True
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP Order (do not skip) #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download. "
    "Local header probe. Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #2 GGUF"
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
    if not PROBE_ONLY:
        bad.append("probe_only")
    if not FROM_AUTOMATIONS:
        bad.append("from_automations")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def probe_gguf_header(path: str | None = None) -> dict:
    """Probe GGUF header magic and version. Never downloads. Never opens network."""
    result = {
        "magic": None,
        "version": None,
        "probed": False,
        "rejected": None,
        "downloaded": False,
        "launched": False,
        "note": "local header bytes only; no download; no launch",
    }
    if not path:
        path = os.environ.get("JUNIOR_GGUF")
    if path and "docker.sock" in str(path).lower():
        result["rejected"] = "docker.sock_rejected"
        return result
    if not path or not Path(path).is_file():
        result["rejected"] = "no_local_gguf"
        return result
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                result["rejected"] = "bad_magic"
                return result
            ver_bytes = f.read(4)
            if len(ver_bytes) < 4:
                result["rejected"] = "short_header"
                return result
            version = struct.unpack("<I", ver_bytes)[0]
            result["magic"] = magic.decode("ascii")
            result["version"] = version
            result["probed"] = True
    except Exception as e:
        result["rejected"] = f"read_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    header = probe_gguf_header()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe never downloads",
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
        "probe_only": PROBE_ONLY,
        "from_automations": FROM_AUTOMATIONS,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "gguf_header": header,
        "note": "GGUF header probe only; never downloads; path held; no poll; no model; no UE; additive 20261222 1720",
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
    if not PROBE_ONLY or not FROM_AUTOMATIONS:
        errors.append("probe flags not true")
    # No path -> reject
    r = probe_gguf_header(path=None)
    if r["probed"] or r["rejected"] != "no_local_gguf":
        errors.append(f"no path failed: {r}")
    # docker.sock reject
    r = probe_gguf_header(path="/var/run/docker.sock")
    if r["probed"] or r["rejected"] != "docker.sock_rejected":
        errors.append(f"docker.sock reject failed: {r}")
    # Fake valid header
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"GGUF" + struct.pack("<I", 3))
        fake = tf.name
    try:
        r = probe_gguf_header(path=fake)
        if not r["probed"] or r["magic"] != "GGUF" or r["version"] != 3 or r["downloaded"] or r["launched"]:
            errors.append(f"valid header failed: {r}")
    finally:
        os.unlink(fake)
    # Bad magic
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"XXXX" + struct.pack("<I", 1))
        bad = tf.name
    try:
        r = probe_gguf_header(path=bad)
        if r["probed"] or r["rejected"] != "bad_magic":
            errors.append(f"bad magic failed: {r}")
    finally:
        os.unlink(bad)
    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 8, "rate": RATE, "socket": False, "mint": False, "probe_only": True, "downloaded": False}, indent=2))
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
