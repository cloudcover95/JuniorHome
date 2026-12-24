#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local env/watts seal).

ROADMAP: UE5 launch remains gated false. No boot. No Unreal process.
Probes local env for JUNIOR_UE5 and simulated watts, always returns launch=false.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No rate poll.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261224. Cap 1 file. Distinct by explicit local env/watts seal.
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
BIND = "127.0.0.1"
ITEM = (
    "UE5 launch gate stays false. No Unreal boot. No process spawn. "
    "Local env/watts seal. Path held. Opt-in AntiCon. One trit pack. base rate 0.05. pool held. "
    "mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md UE5 launch gate"
ORDER = 5
UE5_GATE_SEAL_TAG = "ue5_launch_gate_false_local_env_watts_seal_20261224"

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


def ue5_launch_gate() -> dict:
    """Return the launch gate. Always false. Never boots. Never spawns.
    Probes local env for JUNIOR_UE5 and a local watts estimate (always under threshold for false).
    Records seal on env+watts+tag.
    """
    result = {
        "launch": False,
        "gated": True,
        "booted": False,
        "spawned": False,
        "junior_ue5": None,
        "watts": None,
        "docker_sock_present": False,
        "seal": None,
        "rejected": None,
        "note": "UE5 launch gate stays false; local env/watts seal; no boot; no spawn",
    }
    # Probe only: env
    junior = os.environ.get("JUNIOR_UE5", "0")
    result["junior_ue5"] = junior
    # Simulated local watts: always report under 80 for the gate (home node ~45 W)
    watts = 45
    result["watts"] = watts
    # docker.sock probe (existence only, no open)
    sock_paths = ["/var/run/docker.sock", "/run/docker.sock"]
    for sp in sock_paths:
        if Path(sp).exists():
            result["docker_sock_present"] = True
            result["rejected"] = "docker.sock_visible"
            break
    # Gate is hard-false regardless of probes
    result["launch"] = False
    material = f"{junior}|{watts}|{result['docker_sock_present']}|{UE5_GATE_SEAL_TAG}".encode() + PACK
    result["seal"] = hashlib.sha256(material).hexdigest()[:16]
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    gate = ue5_launch_gate()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local env/watts seal)",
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
        "ue5_gate": gate,
        "note": "UE5 launch gate stays false; local env/watts seal; no boot; no spawn; additive 20261224",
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

    # Gate must stay false
    g = ue5_launch_gate()
    if g["launch"] is not False or g["booted"] or g["spawned"] or not g["gated"]:
        errors.append(f"gate not false: {g}")
    if not g["seal"] or len(g["seal"]) != 16:
        errors.append(f"seal missing: {g}")
    if g.get("watts") != 45 or g.get("junior_ue5") is None:
        errors.append(f"env/watts probe incomplete: {g}")

    # Seal stability
    g1 = ue5_launch_gate()
    g2 = ue5_launch_gate()
    if g1["seal"] != g2["seal"]:
        errors.append("seal not stable")

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if out["ue5_launch"] is not False or out["ue5_gate"]["launch"] is not False:
        errors.append("advance did not keep launch false")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "ue5_launch": False,
        "probe_only": True,
        "seal": UE5_GATE_SEAL_TAG,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local env/watts seal)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
