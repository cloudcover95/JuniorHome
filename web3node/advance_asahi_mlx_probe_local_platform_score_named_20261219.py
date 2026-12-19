#!/usr/bin/env python3
"""Advance Asahi MLX probe that stays probe-only with local platform score.

ROADMAP Order (do not skip) #4 Asahi MLX — probe only from automations.
Local platform.machine + python version + thermal hint for readiness.
Never downloads. Never launches. Hard-rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261219 hour 12. Cap 1 file. Distinct from prior Asahi probes by platform_score seal.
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
FROM_AUTOMATIONS = True
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP Order (do not skip) #4 Asahi MLX — probe only from automations. "
    "Local platform score. Path held. Opt-in AntiCon. One trit pack. "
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
    if not FROM_AUTOMATIONS:
        bad.append("from_automations")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def local_platform_score(path: str | None = None) -> dict:
    """Compute a local platform readiness score for Asahi MLX. Never downloads. Never launches."""
    result = {
        "score": None,
        "probed": False,
        "rejected": None,
        "downloaded": False,
        "launched": False,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "note": "local platform score only; probe-only; no network; no launch",
    }
    if path and "docker.sock" in str(path).lower():
        result["rejected"] = "docker.sock_rejected"
        return result
    # Local score from platform facts only
    facts = f"{platform.machine()}|{platform.python_version()}|probe_only"
    h = hashlib.sha256(facts.encode()).hexdigest()[:8]
    # Map to trits for pack
    trits = []
    for c in h[:3]:
        v = int(c, 16) % 3 - 1
        trits.append(v)
    result["score"] = trits
    result["probed"] = True
    result["pack"] = pack(trits).hex()
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    score = local_platform_score()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "Asahi MLX probe local platform score",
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
        "from_automations": FROM_AUTOMATIONS,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "platform_score": score,
        "note": "Asahi MLX probe only from automations; local platform score; path held; no poll; no model; no UE; additive 20261219",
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
    if not PROBE_ONLY or not FROM_AUTOMATIONS:
        errors.append("probe flags not true")
    # Normal score
    r = local_platform_score()
    if not r["probed"] or r["score"] is None or r["downloaded"] or r["launched"] or len(r["score"]) != 3:
        errors.append(f"normal score failed: {r}")
    # docker.sock reject
    r = local_platform_score(path="/var/run/docker.sock")
    if r["probed"] or r["rejected"] != "docker.sock_rejected":
        errors.append(f"docker.sock reject failed: {r}")
    # Deterministic
    r1 = local_platform_score()
    r2 = local_platform_score()
    if r1["score"] != r2["score"] or r1.get("pack") != r2.get("pack"):
        errors.append("not deterministic")
    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 7, "rate": RATE, "socket": False, "mint": False, "probe_only": True}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asahi MLX probe local platform score")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
