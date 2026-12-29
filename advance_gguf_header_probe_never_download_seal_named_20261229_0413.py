#!/usr/bin/env python3
"""Advance GGUF header probe (never downloads, 20261229_0413).

GGUF header probe only. Reads first 24 bytes of a local path or synthetic header.
Never downloads. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261229_0413 GGUF header probe seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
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
SEAL_TAG = "local_gguf_header_probe_never_download_seal_20261229_0413"
ITEM = (
    "GGUF header probe. Local first-24-bytes only. "
    "Never downloads. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "GGUF header probe only"
ORDER = 1
NEVER_DOWNLOAD = True
PROBE_ONLY = True
GGUF_MAGIC = b"GGUF"
HEADER_LEN = 24  # magic(4) + version(4) + n_tensors(8) + n_kv(8)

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


def probe_header(data: bytes | None = None, path: str | None = None) -> dict:
    """Probe GGUF header. Local only. Never downloads. Rejects docker.sock."""
    result = {
        "ok": False,
        "magic": None,
        "version": None,
        "n_tensors": None,
        "n_kv": None,
        "receipt": None,
        "seal": SEAL_TAG,
        "never_downloaded": True,
        "socket_opened": False,
        "note": "GGUF header probe only; never downloads; first 24 bytes",
    }
    if path and reject_docker(path):
        result["rejected"] = "docker.sock"
        return result
    try:
        if data is None:
            if path is None:
                result["rejected"] = "no_source"
                return result
            p = Path(path)
            if not p.is_file() or p.stat().st_size < HEADER_LEN:
                result["rejected"] = "file_too_small_or_missing"
                return result
            with open(p, "rb") as f:
                data = f.read(HEADER_LEN)
        if len(data) < HEADER_LEN:
            result["rejected"] = "short_header"
            return result
        magic = data[:4]
        if magic != GGUF_MAGIC:
            result["rejected"] = f"bad_magic:{magic!r}"
            return result
        version, n_tensors, n_kv = struct.unpack("<IQQ", data[4:HEADER_LEN])
        if version < 2 or version > 3:
            result["rejected"] = f"bad_version:{version}"
            return result
        result["ok"] = True
        result["magic"] = magic.decode("ascii")
        result["version"] = version
        result["n_tensors"] = n_tensors
        result["n_kv"] = n_kv
        body = f"probe|{version}|{n_tensors}|{n_kv}|{SEAL_TAG}|no-download".encode() + PACK
        result["receipt"] = hashlib.sha256(body).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    # synthetic valid header for advance sample
    synth = GGUF_MAGIC + struct.pack("<IQQ", 3, 1, 1)
    sample = probe_header(data=synth)
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False),
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe (never download seal 20261229_0413)",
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
        "note": "GGUF header probe only; never downloads; additive 20261229_0413",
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

    # valid synthetic
    synth = GGUF_MAGIC + struct.pack("<IQQ", 3, 42, 7)
    p = probe_header(data=synth)
    if not p["ok"] or p["version"] != 3 or p["n_tensors"] != 42 or p["n_kv"] != 7 or not p["never_downloaded"] or p["socket_opened"]:
        errors.append(f"valid probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")

    # bad magic
    bad_magic = b"XXXX" + synth[4:]
    pb = probe_header(data=bad_magic)
    if pb["ok"] or "bad_magic" not in str(pb.get("rejected", "")):
        errors.append("bad magic not rejected")

    # docker reject
    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")
    pd = probe_header(path="/var/run/docker.sock")
    if pd.get("rejected") != "docker.sock":
        errors.append("path docker not rejected")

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
        "sample_version": p["version"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GGUF header probe (never download seal 20261229_0413)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
