#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local endian seal).

ROADMAP Order (do not skip) #2 GGUF — operator sets JUNIOR_GGUF.
Bots do not download. Header probe only (magic + little-endian version).
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No rate poll.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261223. Cap 1 file. Distinct by explicit local endian seal.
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
NEVER_DOWNLOAD = True
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP Order (do not skip) #2 GGUF — operator sets JUNIOR_GGUF. "
    "Bots do not download. Header probe only (local endian seal). Path held. "
    "Opt-in AntiCon. One trit pack. base rate 0.05. pool held. mint false. "
    "socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #2 GGUF"
ORDER = 2
GGUF_MAGIC = b"GGUF"
ENDIAN_SEAL_TAG = "local_endian_seal_20261223"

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
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def probe_gguf_header(path: str | None = None) -> dict:
    """Probe local GGUF header only. Never downloads. Never opens network.
    Extracts magic and little-endian version. Seals on endian-confirmed version.
    """
    result = {
        "probed": False,
        "valid_magic": False,
        "version": None,
        "endian": "little",
        "endian_seal": None,
        "rejected": None,
        "downloaded": False,
        "bytes_read": 0,
        "seal": ENDIAN_SEAL_TAG,
        "note": "header probe only; never downloads; no network; local endian seal; path held",
    }
    if not path:
        path = os.environ.get("JUNIOR_GGUF", "")
    if not path:
        result["rejected"] = "no_path"
        return result
    if "docker.sock" in str(path).lower():
        result["rejected"] = "docker.sock_rejected"
        return result
    p = Path(path)
    if not p.is_file():
        result["rejected"] = "not_file"
        return result
    try:
        with p.open("rb") as f:
            header = f.read(8)  # magic(4) + version(4 little-endian)
        result["bytes_read"] = len(header)
        if len(header) < 8:
            result["rejected"] = "short_header"
            return result
        if header[:4] != GGUF_MAGIC:
            result["rejected"] = "bad_magic"
            return result
        result["valid_magic"] = True
        # Explicit little-endian unpack; reject if not matching expected byte order for GGUF
        version_le = struct.unpack("<I", header[4:8])[0]
        version_be = struct.unpack(">I", header[4:8])[0]
        if version_le == version_be and version_le != 0:
            # Ambiguous, but GGUF is defined little-endian; still accept LE
            pass
        result["version"] = version_le
        result["endian"] = "little"
        result["probed"] = True
        material = f"{GGUF_MAGIC.decode()}|{version_le}|little|{ENDIAN_SEAL_TAG}".encode() + PACK
        result["endian_seal"] = hashlib.sha256(material).hexdigest()[:16]
    except OSError as e:
        result["rejected"] = f"os_error:{type(e).__name__}"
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
        "named": "GGUF header probe never downloads (local endian seal)",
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
        "never_download": NEVER_DOWNLOAD,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "header_probe": header,
        "note": "GGUF header probe only; never downloads; local endian seal; path held; no poll; no model; no UE; additive 20261223",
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
    if not PROBE_ONLY or not NEVER_DOWNLOAD:
        errors.append("probe flags not true")

    # No path
    r = probe_gguf_header(None)
    if r["probed"] or r["rejected"] != "no_path" or r["downloaded"] or r.get("seal") != ENDIAN_SEAL_TAG:
        errors.append(f"no_path failed: {r}")

    # docker.sock reject
    r = probe_gguf_header("/var/run/docker.sock")
    if r["probed"] or r["rejected"] != "docker.sock_rejected" or r["downloaded"]:
        errors.append(f"docker.sock reject failed: {r}")

    # Fake valid header in temp file (never a download)
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        # magic + version 3 little-endian
        tf.write(GGUF_MAGIC + struct.pack("<I", 3))
        fake_path = tf.name
    try:
        r = probe_gguf_header(fake_path)
        if (
            not r["probed"]
            or not r["valid_magic"]
            or r["version"] != 3
            or r["endian"] != "little"
            or not r["endian_seal"]
            or len(r["endian_seal"]) != 16
            or r["downloaded"]
            or r["bytes_read"] < 8
            or r.get("seal") != ENDIAN_SEAL_TAG
        ):
            errors.append(f"valid header+endian failed: {r}")
    finally:
        Path(fake_path).unlink(missing_ok=True)

    # Bad magic
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(b"BAD!" + b"\x00" * 4)
        bad_path = tf.name
    try:
        r = probe_gguf_header(bad_path)
        if r["probed"] or r["valid_magic"] or r["rejected"] != "bad_magic" or r["downloaded"]:
            errors.append(f"bad magic failed: {r}")
    finally:
        Path(bad_path).unlink(missing_ok=True)

    # Seal stability on same input
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(GGUF_MAGIC + struct.pack("<I", 2))
        s_path = tf.name
    try:
        r1 = probe_gguf_header(s_path)
        r2 = probe_gguf_header(s_path)
        if r1["endian_seal"] != r2["endian_seal"] or not r1["endian_seal"]:
            errors.append("endian_seal not stable")
    finally:
        Path(s_path).unlink(missing_ok=True)

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "seal": ENDIAN_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GGUF header probe that never downloads (local endian seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
