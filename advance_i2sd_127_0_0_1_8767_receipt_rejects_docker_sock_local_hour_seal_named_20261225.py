#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local hour seal).

i2sd local receipt for bind 127.0.0.1:8767. Hard-rejects docker.sock.
Never listens. Never opens socket. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261225_1716. Distinct by explicit local hour seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
BIND = "127.0.0.1"
PORT = 8767
ITEM = (
    "i2sd 127.0.0.1:8767 receipt that rejects docker.sock. Local hour seal. "
    "Never listens. Never opens socket. Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "i2sd 127.0.0.1:8767 receipt local hour seal"
ORDER = 1
SEAL_TAG = "local_i2sd_hour_seal_20261225_1716"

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
    if PORT != 8767:
        bad.append("port")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def make_receipt(docker_sock: bool = False) -> dict:
    """Generate local i2sd receipt for 127.0.0.1:8767. Rejects docker.sock. Never listens."""
    result = {
        "ok": False,
        "bind": BIND,
        "port": PORT,
        "receipt": None,
        "seal": SEAL_TAG,
        "rejected": None,
        "listened": False,
        "note": "i2sd receipt only; rejects docker.sock; never listens; no socket; local hour seal",
    }
    if docker_sock or "docker.sock" in str(Path.cwd()).lower():
        result["rejected"] = "docker.sock_rejected"
        return result
    try:
        body = f"{BIND}:{PORT}|{SEAL_TAG}".encode() + PACK
        tip = hashlib.sha256(body).hexdigest()
        result["receipt"] = tip[:16]
        result["ok"] = True
    except Exception as e:
        result["rejected"] = f"error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    sample = make_receipt()
    return {
        "ok": ac["ok"] and sample["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local hour seal)",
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
        "bind": BIND,
        "port": PORT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_receipt": sample,
        "note": "i2sd 127.0.0.1:8767 receipt; local hour seal; rejects docker.sock; path held; no poll; no model; no UE; additive 20261225_1716",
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

    # Good receipt
    r = make_receipt()
    if not r["ok"] or r.get("rejected") or r.get("listened") or not r.get("receipt") or len(r["receipt"]) != 16:
        errors.append(f"good receipt failed: {r}")
    if r.get("seal") != SEAL_TAG or r.get("bind") != BIND or r.get("port") != PORT:
        errors.append("seal/bind/port mismatch")

    # docker.sock reject
    r_bad = make_receipt(docker_sock=True)
    if r_bad["ok"] or r_bad.get("rejected") != "docker.sock_rejected" or r_bad.get("listened"):
        errors.append(f"docker.sock reject failed: {r_bad}")

    # Determinism
    r1 = make_receipt()
    r2 = make_receipt()
    if r1["receipt"] != r2["receipt"]:
        errors.append("not deterministic")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 5,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "seal": SEAL_TAG,
        "sample_receipt": r["receipt"],
        "bind": BIND,
        "port": PORT,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local hour seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
