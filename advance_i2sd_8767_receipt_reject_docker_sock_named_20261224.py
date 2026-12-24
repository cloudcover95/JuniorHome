#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

ROADMAP #3: i2sd userspace — 127.0.0.1:8767. No docker.sock.
Local receipt seal only. Never binds live. Never opens socket.
Hard-rejects any path containing docker.sock. Rate 0.05. Pool held.
mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261224. Distinct by local receipt seal rejecting docker.sock.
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
ITEM = (
    "ROADMAP #3 i2sd userspace — 127.0.0.1:8767 receipt. "
    "Rejects docker.sock. Userspace only. Path held. Opt-in AntiCon. "
    "One trit pack. base rate 0.05. pool held. mint false. socket false. "
    "No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #3 i2sd userspace"
ORDER = 3
RECEIPT_SEAL_TAG = "i2sd_8767_receipt_reject_docker_sock_20261224"
DOCKER_SOCK_MARKERS = ("docker.sock", "/var/run/docker.sock", "/run/docker.sock")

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


def rejects_docker_sock(path_str: str | None = None) -> bool:
    """True if the given path (or cwd) contains a docker.sock marker. No open, no connect."""
    check = (path_str or str(Path.cwd())).lower()
    return any(m in check for m in DOCKER_SOCK_MARKERS)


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
    if not BIND.startswith("127.0.0.1"):
        bad.append("bind")
    if rejects_docker_sock():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def i2sd_receipt() -> dict:
    """Local receipt for i2sd 127.0.0.1:8767. Never binds. Never opens socket.
    Rejects docker.sock presence. Seals on bind + reject flag.
    """
    result = {
        "bind": BIND,
        "receipt_issued": False,
        "socket_opened": False,
        "bound": False,
        "docker_sock_rejected": False,
        "seal": None,
        "rejected": None,
        "note": "i2sd 127.0.0.1:8767 receipt; rejects docker.sock; no bind; no socket",
    }
    if rejects_docker_sock():
        result["docker_sock_rejected"] = True
        result["rejected"] = "docker.sock_present"
        return result
    # Receipt is local-only; never actually binds or opens
    result["receipt_issued"] = True
    result["socket_opened"] = False
    result["bound"] = False
    material = f"{BIND}|{result['docker_sock_rejected']}|{RECEIPT_SEAL_TAG}".encode() + PACK
    result["seal"] = hashlib.sha256(material).hexdigest()[:16]
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    receipt = i2sd_receipt()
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
        "bind": BIND,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "i2sd_receipt": receipt,
        "note": "i2sd 127.0.0.1:8767 receipt rejects docker.sock; no socket; no bind; path held; additive 20261224",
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
    if BIND != "127.0.0.1:8767":
        errors.append("bind not 127.0.0.1:8767")

    # Receipt
    r = i2sd_receipt()
    if not r["receipt_issued"] or r["socket_opened"] or r["bound"] or r["docker_sock_rejected"]:
        errors.append(f"receipt failed: {r}")
    if not r.get("seal") or len(r["seal"]) != 16:
        errors.append(f"seal missing: {r}")

    # Explicit docker.sock reject
    if not rejects_docker_sock("/var/run/docker.sock"):
        errors.append("failed to reject docker.sock path")
    if not rejects_docker_sock("something/docker.sock"):
        errors.append("failed to reject docker.sock marker")

    # Seal stability
    r1 = i2sd_receipt()
    r2 = i2sd_receipt()
    if r1["seal"] != r2["seal"]:
        errors.append("seal not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if out["socket"] is not False or out["i2sd_receipt"]["socket_opened"]:
        errors.append("socket not held false")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "bind": BIND,
        "probe_only": True,
        "seal": RECEIPT_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
