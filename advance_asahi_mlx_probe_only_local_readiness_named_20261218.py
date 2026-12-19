#!/usr/bin/env python3
"""Advance named ROADMAP item: Asahi MLX probe that stays probe-only with local readiness score.

Named item: Asahi MLX (probe only from automations).
Working module: local platform.machine + python version + thermal hint score for Asahi/MLX readiness.
Never downloads. Never launches. Never opens sockets. Hard-rejects docker.sock.
Never boots UE. Never pulls models.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261218. Distinct from prior Asahi probes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
DOCKER_SOCK = "/var/run/docker.sock"
ITEM = (
    "Asahi MLX probe only from automations. "
    "Local readiness score. Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Asahi MLX"
ORDER = 0
PROBE_ONLY = True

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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(os.getcwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def rejects_docker_sock(path: str | None) -> bool:
    """Hard reject any path that is or contains docker.sock."""
    if not path:
        return False
    raw = str(path).lower()
    if "docker.sock" in raw:
        return True
    try:
        norm = os.path.normpath(path)
        if "docker.sock" in norm.lower():
            return True
    except Exception:
        pass
    return False


def local_readiness_score(sock_path: str | None = None) -> dict:
    """Local Asahi/MLX readiness score. Never launches, never sockets, never downloads."""
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    uname = platform.uname()
    system = uname.system.lower()
    machine = uname.machine.lower()
    py_ver = platform.python_version()
    is_darwin = "darwin" in system
    is_arm = "arm" in machine or "aarch64" in machine
    # Hypothetical local thermal hint (no real sensor, just platform proxy)
    thermal = 45 if is_darwin and is_arm else 65
    score = 0
    if is_darwin and is_arm:
        score = 75  # readiness without launching MLX
        if py_ver.startswith("3.1"):
            score += 5
    tip = hashlib.sha256(
        f"{system}|{machine}|{py_ver}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16]
    return {
        "system": system,
        "machine": machine,
        "python": py_ver,
        "is_darwin": is_darwin,
        "is_arm": is_arm,
        "thermal_hint": thermal,
        "score": score,
        "tip": tip,
        "probe_only": True,
        "downloaded": False,
        "socket_opened": False,
        "note": "local readiness score only; probe-only; no launch; no download",
    }


def asahi_mlx_probe(sock_path: str | None = None) -> dict:
    """Probe Asahi MLX readiness. Always probe-only. Never downloads or launches."""
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    rs = local_readiness_score()
    tip = hashlib.sha256(
        f"ASAHI|{rs['score']}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16]
    return {
        "probe_only": PROBE_ONLY,
        "ready": rs["score"] >= 70,
        "readiness": rs,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "note": "Asahi MLX probe stays probe-only; local readiness; no boot; no pull",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    probe = asahi_mlx_probe()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "Asahi MLX probe that stays probe-only with local readiness score",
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
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "probe": probe,
        "note": "Asahi MLX probe stays probe-only with local readiness score; path held; no poll; no model; no UE; additive 20261218",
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

    # Reject docker.sock
    try:
        asahi_mlx_probe(sock_path=DOCKER_SOCK)
        errors.append("docker.sock sock_path should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Normal probe stays probe-only
    try:
        p = asahi_mlx_probe()
        if not p["probe_only"] or p["model_pull"] or p["socket"] or p["ue5_launch"]:
            errors.append("probe flags not held")
        if "readiness" not in p or not isinstance(p["readiness"]["score"], int):
            errors.append("readiness missing or bad")
        if p["readiness"]["downloaded"] or p["readiness"]["socket_opened"]:
            errors.append("must not download or open socket")
    except Exception as e:
        errors.append(f"normal probe raised: {e}")

    # Deterministic tip
    try:
        p1 = asahi_mlx_probe()
        p2 = asahi_mlx_probe()
        if p1["tip"] != p2["tip"]:
            errors.append("not deterministic")
    except Exception as e:
        errors.append(f"determinism raised: {e}")

    # Local score is local
    try:
        rs = local_readiness_score()
        if not isinstance(rs["score"], int) or rs["score"] < 0:
            errors.append("local score bad")
        if "system" not in rs or "machine" not in rs:
            errors.append("platform fields missing")
    except Exception as e:
        errors.append(f"local_readiness_score raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 5, "rate": RATE, "socket_opened": False, "probe_only": True}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asahi MLX probe that stays probe-only with local readiness score")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
