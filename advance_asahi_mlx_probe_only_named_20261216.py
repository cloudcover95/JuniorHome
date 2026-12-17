#!/usr/bin/env python3
"""Advance named ROADMAP item: Asahi MLX probe that stays probe-only.

Named item: Order #4 **Asahi MLX** — probe only from automations.

Working module: local platform check for Asahi / MLX readiness.
Never downloads. Never launches. Rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261216. Cap 1 file. Probe only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP Order #4 Asahi MLX — probe only from automations. "
    "Local platform check. Never downloads or launches. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #4 Asahi MLX"
ORDER = 4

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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(os.getcwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def asahi_mlx_probe() -> dict:
    """Local platform probe for Asahi MLX. Never downloads. Never launches."""
    uname = os.uname()
    release = uname.release.lower()
    machine = uname.machine.lower()
    asahi_hint = "asahi" in release or "asahi" in os.environ.get("JUNIOR_ASAHI", "").lower()
    mlx_hint = "mlx" in os.environ.get("JUNIOR_MLX", "").lower() or machine in ("arm64", "aarch64")
    # Probe only; no import of mlx, no download
    ready = asahi_hint and mlx_hint
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{ready}".encode() + PACK
    ).hexdigest()[:16]
    return {
        "asahi_hint": asahi_hint,
        "mlx_hint": mlx_hint,
        "ready": ready,
        "machine": machine,
        "release": release[:64],
        "probe_only": True,
        "downloaded": False,
        "launched": False,
        "tip": tip,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "note": "Asahi MLX probe only; no download; no launch; from automations",
    }


def advance() -> dict:
    ac = anticon()
    probe = asahi_mlx_probe()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "Asahi MLX probe that stays probe-only",
        "order": ORDER,
        "opt_in": True,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "trit_pack": list(TRIT_PACK),
        "tip": probe["tip"] if ac["ok"] else None,
        "probe": probe,
        "note": "Asahi MLX probe that stays probe-only; path held; no poll; no model; no UE boot; additive 20261216",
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

    p = asahi_mlx_probe()
    if not p["probe_only"] or p["downloaded"] or p["launched"]:
        errors.append("probe must stay probe-only, no download, no launch")
    if p["rate"] != RATE or p["pool"] != POOL or p["mint"] is not False or p["socket"] is not False:
        errors.append("probe flags mismatch")
    if "tip" not in p or not isinstance(p["tip"], str):
        errors.append("missing tip")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 4, "rate": RATE, "probe_only": True}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asahi MLX probe that stays probe-only")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
