#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local binary absent seal).

ROADMAP: UE5 launch gate stays false. Local binary absent seal.
Never launches UE5. Rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib. Selftest passes.
Additive. Cap 1 file. Does not wrap path/chain/record.
Dated 20261224. Distinct by explicit local binary absent seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import shutil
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
    "ROADMAP UE5 launch gate that stays false. "
    "Local binary absent seal. Never launches UE5. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md UE5 launch gate"
ORDER = 5
SEAL_TAG = "local_binary_absent_seal_20261224"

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


def probe_ue5_gate() -> dict:
    """Probe local for UE5 binary absence. Never launches. Never downloads.
    Seals on binary absent.
    """
    result = {
        "probed": False,
        "ue5_binary_present": False,
        "launch": False,
        "downloaded": False,
        "binary_seal": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "gate stays false; never launches UE5; local binary absent seal",
    }
    try:
        # Check common UE5 binary names without launching
        candidates = ["UnrealEditor", "UE5Editor", "UnrealEngine"]
        present = any(shutil.which(c) is not None for c in candidates)
        result["ue5_binary_present"] = present
        result["launch"] = False  # always false
        result["probed"] = True
        if present:
            result["rejected"] = "ue5_binary_found"
            # still seal but note
        material = f"absent|{present}|{SEAL_TAG}|no-launch".encode() + PACK
        result["binary_seal"] = hashlib.sha256(material).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    probe = probe_ue5_gate()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local binary absent seal)",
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
        "ue5_probe": probe,
        "note": "UE5 launch gate stays false; binary absent seal; path held; no poll; no model; no UE; additive 20261224",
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
    r = probe_ue5_gate()
    if not r["probed"] or r["launch"] or r["downloaded"]:
        errors.append(f"probe failed: {r}")
    if not r.get("binary_seal") or len(r["binary_seal"]) != 16:
        errors.append(f"binary seal missing: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if r["launch"] is not False:
        errors.append("launch not false")

    # Stability
    r1 = probe_ue5_gate()
    r2 = probe_ue5_gate()
    if r1["binary_seal"] != r2["binary_seal"]:
        errors.append("binary_seal not stable")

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
        "ue5_launch": False,
        "seal": SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local binary absent seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
