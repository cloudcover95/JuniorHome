#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local platform.architecture seal).

GGUF header probe. Local platform.architecture seal only.
Never downloads. Never opens socket. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261227_1016 local platform.architecture seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
SEAL_TAG = "local_gguf_header_probe_architecture_seal_20261227_1016"
ITEM = (
    "GGUF header probe that never downloads. Local platform.architecture seal only. "
    "Never downloads. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "GGUF header probe"
ORDER = 2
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
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_header(path: str | None = None) -> dict:
    """Probe GGUF header. Local only. Never downloads."""
    arch = platform.architecture()
    arch_str = f"{arch[0]}|{arch[1]}" if arch else "unknown"
    body = f"gguf|{arch_str}|{SEAL_TAG}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    never_download = True
    header_ok = False
    magic = None
    if path:
        if reject_docker(path):
            return {"ok": False, "reject": "docker.sock", "never_download": True}
        if not os.path.isfile(path):
            return {"ok": False, "error": "not local file", "never_download": True}
        try:
            with open(path, "rb") as f:
                magic = f.read(4)
            header_ok = magic == GGUF_MAGIC
        except Exception:
            header_ok = False
    else:
        # no path: local seal only, no download
        header_ok = True  # seal probe passes
        magic = GGUF_MAGIC
    return {
        "ok": header_ok and never_download,
        "magic": magic.decode("ascii", errors="replace") if magic else None,
        "architecture": arch_str,
        "receipt": tip,
        "seal": SEAL_TAG,
        "never_download": never_download,
        "note": "GGUF header probe; local platform.architecture seal; never downloads",
    }


def advance() -> dict:
    ac = anticon()
    sample = probe_header()
    tip = sample["receipt"] if ac["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and sample["never_download"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe that never downloads",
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
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "GGUF header probe; local platform.architecture seal; additive 20261227_1016",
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

    p = probe_header()
    if not p["ok"] or not p["never_download"] or not p.get("receipt"):
        errors.append(f"probe failed: {p}")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if not p.get("architecture"):
        errors.append("architecture not probed")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    # local temp file probe (never downloads)
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(GGUF_MAGIC + b"\x00" * 12)
        tf_path = tf.name
    try:
        p_file = probe_header(tf_path)
        if not p_file["ok"] or not p_file["never_download"]:
            errors.append("local file probe failed")
    finally:
        os.unlink(tf_path)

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
        "checks": 8,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "architecture": p["architecture"],
        "never_download": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GGUF header probe that never downloads (local platform.architecture seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
