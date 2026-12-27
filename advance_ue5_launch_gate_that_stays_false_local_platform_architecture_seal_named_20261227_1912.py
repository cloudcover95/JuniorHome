#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform.architecture seal 20261227_1912).

ROADMAP: UE5 launch gate. Local platform.architecture seal. Always launch=false.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Never downloads. Probe only. Never boots.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261227_1912. Distinct by local platform.architecture seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys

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
NEVER_BOOT = True
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP UE5 launch gate that stays false. "
    "Local platform.architecture seal. Rate 0.05. Pool held. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md UE5 launch gate"
ORDER = 1
SEAL_TAG = "local_platform_architecture_seal_20261227_1912"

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
    if not NEVER_BOOT:
        bad.append("never_boot")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def probe_platform_architecture() -> dict:
    """Probe local platform.architecture. Never downloads. Never opens socket. Never boots UE5.
    Seals on platform.architecture(). Always reports launch=false.
    """
    result = {
        "probed": False,
        "architecture": None,
        "mint": MINT,
        "socket_opened": False,
        "downloaded": False,
        "booted": False,
        "ue5_launch": False,
        "architecture_seal": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "UE5 launch gate local platform.architecture seal; always false; no mint; no socket; never boots; never downloads",
    }
    try:
        arch = platform.architecture()
        if not arch or not isinstance(arch, tuple) or len(arch) < 1:
            result["rejected"] = "architecture_unavailable"
        else:
            arch_str = f"{arch[0]}|{arch[1]}" if len(arch) > 1 else str(arch[0])
            result["probed"] = True
            result["architecture"] = arch_str
            material = f"architecture|{arch_str}|{SEAL_TAG}|launch-false|no-boot".encode() + PACK
            result["architecture_seal"] = hashlib.sha256(material).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    probe = probe_platform_architecture()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local platform.architecture seal 20261227_1912)",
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
        "never_boot": NEVER_BOOT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "ue5_probe": probe,
        "note": "UE5 launch gate that stays false local platform.architecture seal; path held; no poll; no model; no UE boot; additive 20261227_1912",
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
    if not PROBE_ONLY or not NEVER_DOWNLOAD or not NEVER_BOOT:
        errors.append("probe flags not true")

    # Probe
    r = probe_platform_architecture()
    if not r["probed"] or r["socket_opened"] or r["downloaded"] or r["booted"] or r["mint"] or r["ue5_launch"]:
        errors.append(f"probe failed: {r}")
    if not r.get("architecture_seal") or len(r["architecture_seal"]) != 16:
        errors.append(f"architecture seal missing: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")
    if not isinstance(r.get("architecture"), str) or len(r["architecture"]) < 1:
        errors.append("architecture not sealed correctly")

    # Stability
    r1 = probe_platform_architecture()
    r2 = probe_platform_architecture()
    if r1["architecture_seal"] != r2["architecture_seal"]:
        errors.append("architecture_seal not stable")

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
        "ue5_launch": False,
        "never_download": True,
        "never_boot": True,
        "probe_only": True,
        "pool": POOL,
        "seal": SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local platform.architecture seal 20261227_1912)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
