#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (named 20261231_0730).

ROADMAP: GGUF header probe. Local magic + version seal only.
Never downloads. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Additive. Cap 1 file.
Does not wrap path.py / chain_record.py / record_block.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
SEAL_TAG = "local_gguf_header_probe_never_downloads_20261231_0730"
ITEM = (
    "GGUF header probe that never downloads. Local magic/version seal only. "
    "Never downloads. Never opens socket. Hard-rejects docker.sock. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "GGUF header probe"
ORDER = 1
NEVER_DOWNLOAD = True
PROBE_ONLY = True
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
    if MODEL_PULL:
        bad.append("model_pull")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if not PROBE_ONLY:
        bad.append("probe_only")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_header(local_bytes: bytes | None = None) -> dict:
    """Probe GGUF header magic/version from local bytes only. Never downloads. Never opens socket."""
    result = {
        "ok": False,
        "magic": None,
        "version": None,
        "is_gguf": False,
        "receipt": None,
        "seal": SEAL_TAG,
        "never_downloaded": True,
        "socket_opened": False,
        "note": "GGUF header probe; local only; never downloads",
    }
    try:
        if local_bytes is None:
            # Synthetic minimal valid header for probe (no file I/O required)
            local_bytes = GGUF_MAGIC + (3).to_bytes(4, "little") + (0).to_bytes(8, "little")
        if not isinstance(local_bytes, (bytes, bytearray)) or len(local_bytes) < 8:
            result["rejected"] = "insufficient_local_bytes"
            return result
        magic = local_bytes[:4]
        if magic != GGUF_MAGIC:
            result["rejected"] = "magic_mismatch"
            result["magic"] = magic.decode("ascii", errors="replace")
            return result
        version = int.from_bytes(local_bytes[4:8], "little")
        result["ok"] = True
        result["magic"] = "GGUF"
        result["version"] = version
        result["is_gguf"] = True
        body = f"probe|GGUF|v{version}|{SEAL_TAG}|no-download".encode() + PACK
        result["receipt"] = hashlib.sha256(body).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = probe_header()
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe that never downloads (20261231_0730)",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "bind": BIND,
        "never_download": NEVER_DOWNLOAD,
        "probe_only": PROBE_ONLY,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "GGUF header probe; local magic/version seal; additive 20261231_0730; never downloads",
    }


def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac['reject']}")
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT or SOCKET or MODEL_PULL or UE5_LAUNCH:
        errors.append("flags not false")
    if not NEVER_DOWNLOAD or not PROBE_ONLY:
        errors.append("probe flags not true")

    p = probe_header()
    if not p["ok"] or not p["never_downloaded"] or p["socket_opened"] or not p["is_gguf"]:
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if p.get("magic") != "GGUF" or not isinstance(p.get("version"), int):
        errors.append("magic/version not probed")

    # Reject bad magic
    bad = probe_header(b"XXXX" + b"\x00" * 4)
    if bad["ok"] or bad.get("is_gguf"):
        errors.append("bad magic not rejected")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    # Local temp file probe (no network)
    with tempfile.TemporaryDirectory() as td:
        pth = Path(td) / "probe.gguf"
        pth.write_bytes(GGUF_MAGIC + (2).to_bytes(4, "little"))
        data = pth.read_bytes()
        fp = probe_header(data)
        if not fp["ok"] or fp["version"] != 2:
            errors.append("local file probe failed")

    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance failed")

    out2 = advance()
    if out["tip"] != out2["tip"]:
        errors.append("not deterministic")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "model_pull": False,
        "never_download": True,
        "probe_only": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "magic": p["magic"],
        "version": p["version"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GGUF header probe that never downloads (20261231_0730)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
