#!/usr/bin/env python3
"""Advance Asahi MLX probe that stays probe-only (local machine processor seal).

ROADMAP #4: probe only from automations. Local machine + processor seal.
Never imports mlx. Never downloads. Rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib. Selftest passes.
Additive. Cap 1 file. Does not wrap path/chain/record.
Dated 20261224. Distinct by explicit local machine processor seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import platform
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
    "ROADMAP #4 Asahi MLX probe only from automations. "
    "Local machine processor seal. Never imports mlx. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #4 Asahi MLX"
ORDER = 4
MACHINE_PROC_SEAL_TAG = "local_machine_processor_seal_20261224"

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


def probe_asahi_mlx() -> dict:
    """Probe local python for Asahi/MLX readiness. Never imports mlx. Never downloads.
    Seals on platform.machine + processor.
    """
    result = {
        "probed": False,
        "platform": None,
        "machine": None,
        "processor": None,
        "mlx_imported": False,
        "downloaded": False,
        "machine_proc_seal": None,
        "rejected": None,
        "seal": MACHINE_PROC_SEAL_TAG,
        "note": "probe only; never imports mlx; never downloads; local machine processor seal",
    }
    try:
        plat = sys.platform
        machine = platform.machine() or "unknown"
        proc = platform.processor() or "unknown"
        result["platform"] = plat
        result["machine"] = machine
        result["processor"] = proc
        result["probed"] = True
        # Never import mlx
        if "mlx" in sys.modules:
            result["mlx_imported"] = True
            result["rejected"] = "mlx_imported"
            return result
        material = f"{plat}|{machine}|{proc}|{MACHINE_PROC_SEAL_TAG}".encode() + PACK
        result["machine_proc_seal"] = hashlib.sha256(material).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    probe = probe_asahi_mlx()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "Asahi MLX probe only (local machine processor seal)",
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
        "mlx_probe": probe,
        "note": "Asahi MLX probe only; never imports mlx; machine processor seal; path held; no poll; no model; no UE; additive 20261224",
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
    r = probe_asahi_mlx()
    if not r["probed"] or r["downloaded"] or r["mlx_imported"]:
        errors.append(f"probe failed: {r}")
    if not r.get("machine") or not r.get("machine_proc_seal") or len(r["machine_proc_seal"]) != 16:
        errors.append(f"machine_proc seal missing: {r}")
    if r.get("seal") != MACHINE_PROC_SEAL_TAG:
        errors.append("wrong seal tag")

    # Stability
    r1 = probe_asahi_mlx()
    r2 = probe_asahi_mlx()
    if r1["machine_proc_seal"] != r2["machine_proc_seal"]:
        errors.append("machine_proc_seal not stable")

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
        "seal": MACHINE_PROC_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Asahi MLX probe that stays probe-only (local machine processor seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
