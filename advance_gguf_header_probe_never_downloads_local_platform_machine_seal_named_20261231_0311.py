#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local platform.machine seal 20261231_0311).

ROADMAP: GGUF header probe that never downloads. Local platform.machine seal.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Never downloads. Probe only.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261231_0311 local platform.machine seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import struct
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
SEAL_TAG = "local_gguf_header_probe_never_downloads_platform_machine_seal_20261231_0311"
ITEM = (
    "GGUF header probe that never downloads. Local platform.machine seal only. "
    "Never downloads. Never opens socket. Hard-rejects docker.sock. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "GGUF header probe that never downloads"
ORDER = 1
NEVER_DOWNLOAD = True
PROBE_ONLY = True
MAGIC = b"GGUF"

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


def probe_machine() -> dict:
    """Probe local platform.machine. Never downloads. Never opens socket."""
    result = {
        "ok": False,
        "platform_machine": None,
        "receipt": None,
        "seal": SEAL_TAG,
        "never_downloaded": True,
        "socket_opened": False,
        "note": "GGUF header probe never downloads; local platform.machine seal",
    }
    try:
        mach = platform.machine() or "unknown"
        if not isinstance(mach, str) or not mach:
            result["rejected"] = "machine_unavailable"
        else:
            result["ok"] = True
            result["platform_machine"] = mach
            body = f"probe|{mach}|{SEAL_TAG}|no-download".encode() + PACK
            result["receipt"] = hashlib.sha256(body).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def probe_header_local(path: str | Path | None = None) -> dict:
    """Read only GGUF magic + version from a local file. Never downloads."""
    if path is None:
        path = os.environ.get("JUNIOR_GGUF", "")
    p = Path(path) if path else None
    result = {
        "ok": False,
        "magic": None,
        "version": None,
        "path": str(p) if p else None,
        "exists": False,
        "never_downloaded": True,
        "socket_opened": False,
        "download": False,
    }
    if reject_docker(str(p) if p else ""):
        result["rejected"] = "docker.sock"
        return result
    if not p or not p.is_file():
        result["reason"] = "no local file"
        return result
    result["exists"] = True
    try:
        with p.open("rb") as f:
            magic = f.read(4)
            if magic != MAGIC:
                result["reason"] = "bad magic"
                result["magic"] = magic.decode("ascii", errors="replace")
                return result
            result["magic"] = "GGUF"
            ver_bytes = f.read(4)
            if len(ver_bytes) < 4:
                result["reason"] = "truncated"
                return result
            version = struct.unpack("<I", ver_bytes)[0]
            result["version"] = version
            result["ok"] = True
            result["reason"] = "header only"
    except OSError as e:
        result["reason"] = str(e)
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = probe_machine()
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe that never downloads (local platform.machine seal 20261231_0311)",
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
        "note": "GGUF header probe never downloads; local platform.machine seal; additive 20261231_0311",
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

    p = probe_machine()
    if not p["ok"] or not p["never_downloaded"] or p["socket_opened"]:
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not p.get("platform_machine"):
        errors.append("platform_machine not probed")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    # synthetic local header probe
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(MAGIC + struct.pack("<I", 3) + b"\x00" * 8)
        good = tf.name
    try:
        good_res = probe_header_local(good)
        if not good_res["ok"] or good_res["version"] != 3 or good_res["download"]:
            errors.append(f"good header failed: {good_res}")
        bad_res = probe_header_local("/var/run/docker.sock")
        if bad_res.get("ok") or "docker" not in str(bad_res.get("rejected", "")):
            errors.append("docker.sock path not rejected in header probe")
    finally:
        Path(good).unlink(missing_ok=True)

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
        "platform_machine": p["platform_machine"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GGUF header probe that never downloads (local platform.machine seal 20261231_0311)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
