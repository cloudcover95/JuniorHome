#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform seal 20261229_0515).

UE5 launch gate. Always returns false. Never boots. Never opens socket.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Selftest passes.
Additive. Cap 1 file. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261229_0515 UE5 launch gate seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
SEAL_TAG = "local_ue5_launch_gate_stays_false_seal_20261229_0515"
ITEM = (
    "UE5 launch gate that stays false. Local platform seal only. "
    "Never boots. Never listens. Path held. Opt-in AntiCon. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "UE5 launch gate stays false"
ORDER = 5
NEVER_BOOT = True
GATE_STAYS_FALSE = True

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
    if not NEVER_BOOT:
        bad.append("never_boot")
    if not GATE_STAYS_FALSE:
        bad.append("gate_stays_false")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def launch_gate(request: dict | None = None) -> dict:
    """UE5 launch gate. Always stays false. Never boots. Rejects docker.sock."""
    result = {
        "ok": False,
        "launch": False,
        "booted": False,
        "receipt": None,
        "seal": SEAL_TAG,
        "never_booted": True,
        "socket_opened": False,
        "platform_seal": platform.platform(),
        "note": "UE5 launch gate stays false; never boots; local platform seal only",
    }
    if request and isinstance(request, dict):
        path = request.get("path", "")
        if reject_docker(str(path)):
            result["rejected"] = "docker.sock"
            return result
        if request.get("force_launch") is True:
            result["rejected"] = "force_launch_denied"
            return result
    # Gate always false
    result["ok"] = True  # gate itself is operational
    result["launch"] = False
    result["booted"] = False
    body = f"gate|false|{SEAL_TAG}|no-boot|{platform.machine()}".encode() + PACK
    result["receipt"] = hashlib.sha256(body).hexdigest()[:16]
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    sample = launch_gate()
    tip = sample["receipt"] if ac["ok"] and sample.get("ok") else None
    return {
        "ok": ac["ok"] and sample.get("ok", False) and not sample.get("launch"),
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (seal 20261229_0515)",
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
        "never_boot": NEVER_BOOT,
        "gate_stays_false": GATE_STAYS_FALSE,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "sample_gate": sample,
        "note": "UE5 launch gate stays false; never boots; additive 20261229_0515",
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
    if not NEVER_BOOT or not GATE_STAYS_FALSE:
        errors.append("gate flags not true")

    # normal gate
    g = launch_gate()
    if not g["ok"] or g["launch"] or g["booted"] or not g["never_booted"] or g["socket_opened"]:
        errors.append(f"gate not false: {g}")
    if not g.get("receipt") or len(g["receipt"]) != 16:
        errors.append("receipt missing")
    if g.get("seal") != SEAL_TAG:
        errors.append("wrong seal")

    # force denied
    gf = launch_gate({"force_launch": True})
    if gf.get("launch") or "force_launch_denied" not in str(gf.get("rejected", "")):
        errors.append("force not denied")

    # docker reject
    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")
    gd = launch_gate({"path": "/var/run/docker.sock"})
    if gd.get("rejected") != "docker.sock":
        errors.append("path docker not rejected")

    out = advance()
    if not out["ok"] or not out["tip"] or out["sample_gate"]["launch"]:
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
        "model_pull": False,
        "never_boot": True,
        "gate_stays_false": True,
        "seal": SEAL_TAG,
        "sample_tip": out["tip"],
        "launch": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (seal 20261229_0515)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
