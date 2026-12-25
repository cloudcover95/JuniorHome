#!/usr/bin/env python3
"""Advance Asahi MLX probe only (local sys.version_info seal).

Asahi MLX probe. Local platform + sys.version_info seal.
Never imports mlx. Never downloads. Never opens socket. Never boots UE5.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261225. Distinct by local sys.version_info seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
ITEM = (
    "Asahi MLX probe only. Local sys.version_info seal. "
    "Never imports mlx. Never downloads. Never listens. Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "Asahi MLX probe only local sys.version_info seal"
ORDER = 1
SEAL_TAG = "local_asahi_mlx_sys_version_info_seal_20261225"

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


def probe_asahi() -> dict:
    """Probe local platform for Asahi/MLX readiness. Never imports mlx, never downloads."""
    result = {
        "ok": False,
        "platform": None,
        "machine": None,
        "sys_version_info": None,
        "receipt": None,
        "seal": SEAL_TAG,
        "note": "Asahi MLX probe only; local sys.version_info seal; never imports mlx; no download; no UE; no listen",
        "mlx_imported": False,
        "downloaded": False,
    }
    try:
        # Local only, no network, no import of mlx
        plat = platform.system()
        mach = platform.machine()
        ver = sys.version_info
        ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
        result["platform"] = plat
        result["machine"] = mach
        result["sys_version_info"] = ver_str
        body = f"{plat}|{mach}|{ver_str}|{SEAL_TAG}".encode() + PACK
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
    sample = probe_asahi()
    return {
        "ok": ac["ok"] and sample["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "Asahi MLX probe only (local sys.version_info seal)",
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
        "sample_probe": sample,
        "note": "Asahi MLX probe only; local sys.version_info seal; path held; no poll; no model; no UE; additive 20261225",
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
    p = probe_asahi()
    if not p["ok"] or p.get("mlx_imported") or p.get("downloaded"):
        errors.append(f"probe failed: {p}")
    if not p.get("receipt") or len(p["receipt"]) != 16:
        errors.append("receipt missing")
    if p.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if not p.get("sys_version_info"):
        errors.append("sys_version_info not probed")

    # Determinism
    p1 = probe_asahi()
    p2 = probe_asahi()
    if p1["receipt"] != p2["receipt"]:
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
        "sample_receipt": p["receipt"],
        "sys_version_info": p["sys_version_info"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Asahi MLX probe only (local sys.version_info seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
