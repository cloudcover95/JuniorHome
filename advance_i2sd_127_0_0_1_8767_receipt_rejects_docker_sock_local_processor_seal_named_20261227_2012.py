#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.processor seal 20261227_2012).

i2sd loopback receipt on 127.0.0.1:8767. Hard-rejects docker.sock.
Never opens socket for real. Never downloads. Never boots UE5.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261227_2012 local platform.processor seal.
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
PORT = 8767
SEAL_TAG = "local_i2sd_receipt_processor_seal_20261227_2012"
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. Local platform.processor seal only. "
    "Never opens real socket. Never downloads. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd 127.0.0.1:8767 receipt"
ORDER = 1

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
    if PORT != 8767:
        bad.append("port")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_receipt(path: str | None = None) -> dict:
    """i2sd receipt probe. Local only. Rejects docker.sock. Never opens socket."""
    processor = platform.processor() or platform.machine() or "unknown"
    body = f"i2sd|{BIND}:{PORT}|{processor}|{SEAL_TAG}".encode() + PACK
    tip = hashlib.sha256(body).hexdigest()[:16]
    never_socket = True
    receipt_ok = False
    if path:
        if reject_docker(path):
            return {"ok": False, "reject": "docker.sock", "never_socket": True}
        if not os.path.isfile(path):
            return {"ok": False, "error": "not local file", "never_socket": True}
        try:
            with open(path, "r") as f:
                content = f.read(64)
            receipt_ok = "i2sd" in content.lower() or "8767" in content
        except Exception:
            receipt_ok = False
    else:
        # no path: local seal only, no socket
        receipt_ok = True
    return {
        "ok": receipt_ok and never_socket,
        "bind": BIND,
        "port": PORT,
        "processor": processor,
        "receipt": tip,
        "seal": SEAL_TAG,
        "never_socket": never_socket,
        "note": "i2sd 127.0.0.1:8767 receipt; local platform.processor seal; rejects docker.sock; never opens socket",
    }


def advance() -> dict:
    ac = anticon()
    sample = probe_receipt()
    tip = sample["receipt"] if ac["ok"] else None
    return {
        "ok": ac["ok"] and sample["ok"] and sample["never_socket"],
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock",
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
        "port": PORT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_probe": sample,
        "note": "i2sd receipt; local platform.processor seal; additive 20261227_2012",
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

    p = probe_receipt()
    if not p["ok"] or not p["never_socket"] or not p.get("receipt"):
        errors.append(f"probe failed: {p}")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal")
    if p.get("bind") != BIND or p.get("port") != PORT:
        errors.append("bind/port mismatch")
    if not p.get("processor"):
        errors.append("processor not probed")

    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    # local temp file probe (never sockets)
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as tf:
        tf.write("i2sd receipt 127.0.0.1:8767\n")
        tf_path = tf.name
    try:
        p_file = probe_receipt(tf_path)
        if not p_file["ok"] or not p_file["never_socket"]:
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
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "processor": p["processor"],
        "never_socket": True,
        "bind": BIND,
        "port": PORT,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.processor seal 20261227_2012)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
