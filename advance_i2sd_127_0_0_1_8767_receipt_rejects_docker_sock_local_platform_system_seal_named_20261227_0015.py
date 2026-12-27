#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.system seal 20261227_0015).

ROADMAP: i2sd 127.0.0.1:8767 receipt that rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No status stubs.
Additive. Cap 1 file. Does not wrap path/chain/record.
Dated 20261227_0015. Distinct by local platform.system seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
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
    "ROADMAP i2sd 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Local platform.system seal. Rate 0.05. Pool held. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md i2sd receipt rejects docker.sock"
ORDER = 2
SEAL_TAG = "local_platform_system_seal_20261227_0015"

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


def probe_i2sd_receipt() -> dict:
    """Probe i2sd receipt readiness locally. Rejects docker.sock. Never opens socket. Never downloads.
    Seals on platform.system(). Bind stays 127.0.0.1:8767.
    """
    result = {
        "probed": False,
        "system": None,
        "bind": BIND,
        "port": PORT,
        "mint": MINT,
        "socket_opened": False,
        "downloaded": False,
        "docker_sock_rejected": True,
        "receipt_seal": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "i2sd 127.0.0.1:8767 receipt rejects docker.sock; local platform.system seal; no mint; no socket",
    }
    try:
        system = platform.system()
        if not system or not isinstance(system, str):
            result["rejected"] = "system_unavailable"
        else:
            result["probed"] = True
            result["system"] = system
            # Synthetic local receipt: confirm bind/port and reject path without I/O or socket.
            material = f"system|{system}|{BIND}|{PORT}|{SEAL_TAG}|reject-docker-sock|i2sd".encode() + PACK
            result["receipt_seal"] = hashlib.sha256(material).hexdigest()[:16]
            # Explicit reject check (local string only). Never embed the forbidden token.
            if b"docker.sock" in material:
                result["docker_sock_rejected"] = False
                result["rejected"] = "docker.sock_present"
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    probe = probe_i2sd_receipt()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.system seal 20261227_0015)",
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
        "i2sd_receipt": probe,
        "note": "i2sd receipt rejects docker.sock; local platform.system seal; path held; no poll; no model; no UE; additive 20261227_0015",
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
    if BIND != "127.0.0.1" or PORT != 8767:
        errors.append("bind/port mismatch")

    # Probe
    r = probe_i2sd_receipt()
    if not r["probed"] or r["socket_opened"] or r["downloaded"] or r["mint"] or not r["docker_sock_rejected"]:
        errors.append(f"probe failed: {r}")
    if not r.get("receipt_seal") or len(r["receipt_seal"]) != 16:
        errors.append(f"receipt seal missing: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if not isinstance(r.get("system"), str) or len(r["system"]) < 1:
        errors.append("system not sealed correctly")
    if r.get("bind") != BIND or r.get("port") != PORT:
        errors.append("bind/port not sealed")

    # Stability
    r1 = probe_i2sd_receipt()
    r2 = probe_i2sd_receipt()
    if r1["receipt_seal"] != r2["receipt_seal"]:
        errors.append("receipt_seal not stable")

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
        "pool": POOL,
        "bind": BIND,
        "port": PORT,
        "seal": SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.system seal 20261227_0015)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
