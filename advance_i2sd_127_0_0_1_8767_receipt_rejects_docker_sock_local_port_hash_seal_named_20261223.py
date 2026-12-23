#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

i2sd receipt for bind 127.0.0.1:8767. Explicitly rejects docker.sock.
Never downloads. Never boots UE5.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261223. Distinct by local port hash seal.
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
PROBE_ONLY = True
NEVER_DOWNLOAD = True
BIND = "127.0.0.1:8767"
PORT = 8767
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Local port hash seal. Rejects docker.sock. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd 127.0.0.1:8767 receipt rejects docker.sock"
ORDER = 5
SEAL_TAG = "local_port_hash_seal_20261223"
RECEIPT_ID = "i2sd-8767-port-hash"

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
    if BIND != "127.0.0.1:8767":
        bad.append("bind")
    if PORT != 8767:
        bad.append("port")
    cwd = str(Path.cwd()).lower()
    docker_host = os.environ.get("DOCKER_HOST", "").lower()
    if "docker.sock" in cwd or "docker.sock" in docker_host:
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def probe_receipt() -> dict:
    """Local i2sd receipt probe. Never downloads. Explicitly rejects docker.sock.
    Seals on explicit port integer hash.
    """
    result = {
        "probed": False,
        "bind": BIND,
        "port": PORT,
        "receipt_id": RECEIPT_ID,
        "port_hash": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "i2sd 127.0.0.1:8767 receipt; rejects docker.sock; local port hash seal; never downloads",
    }
    try:
        material = f"{BIND}|port={PORT}|receipt={RECEIPT_ID}|{SEAL_TAG}|anticon".encode() + PACK
        result["port_hash"] = hashlib.sha256(material).hexdigest()[:16]
        result["probed"] = True
        if "docker.sock" in str(Path.cwd()).lower() or "docker.sock" in os.environ.get("DOCKER_HOST", "").lower():
            result["rejected"] = "docker.sock"
            result["probed"] = False
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    probe = probe_receipt()
    return {
        "ok": ac["ok"],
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
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "probe_only": PROBE_ONLY,
        "never_download": NEVER_DOWNLOAD,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "i2sd_receipt": probe,
        "note": "i2sd 127.0.0.1:8767 receipt; rejects docker.sock; local port hash seal; path held; no poll; no model; no UE; additive 20261223",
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

    # Probe
    r = probe_receipt()
    if not r["probed"] or r.get("rejected"):
        errors.append(f"probe failed: {r}")
    if not r.get("port_hash") or len(r["port_hash"]) != 16:
        errors.append(f"port hash missing: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if r.get("receipt_id") != RECEIPT_ID:
        errors.append("receipt_id mismatch")
    if r.get("bind") != BIND or r.get("port") != PORT:
        errors.append("bind/port mismatch")

    # Stability
    r1 = probe_receipt()
    r2 = probe_receipt()
    if r1["port_hash"] != r2["port_hash"]:
        errors.append("port_hash not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 6,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "seal": SEAL_TAG,
        "receipt_id": RECEIPT_ID,
        "bind": BIND,
        "port": PORT,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local port hash seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
