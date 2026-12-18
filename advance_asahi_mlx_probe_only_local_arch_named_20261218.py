#!/usr/bin/env python3
"""Advance named ROADMAP item: Asahi MLX probe that stays probe-only (local arch).

Named item: Order #4 **Asahi MLX** — probe only from automations.

Working module: local platform check for Asahi / MLX readiness using platform.machine and python version.
Never downloads. Never launches. Rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261218. Cap 1 file. Probe only. No model pull. No UE boot.
Distinct from prior Asahi probes by explicit local arch + sys.version scoring.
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
ITEM = (
    "ROADMAP Order #4 Asahi MLX — probe only from automations. "
    "Local arch platform check. Never downloads or launches. "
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


def asahi_mlx_probe(
    env_asahi: str | None = None,
    env_mlx: str | None = None,
    sock_path: str | None = None,
) -> dict:
    """Local platform probe for Asahi MLX using platform.machine and version. Never downloads. Never launches. Rejects docker.sock."""
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")
    if rejects_docker_sock(env_asahi) or rejects_docker_sock(env_mlx):
        raise ValueError("docker.sock rejected")

    machine = platform.machine().lower()
    system = platform.system().lower()
    py_ver = sys.version_info
    asahi_env = env_asahi if env_asahi is not None else os.environ.get("JUNIOR_ASAHI", "")
    mlx_env = env_mlx if env_mlx is not None else os.environ.get("JUNIOR_MLX", "")
    asahi_hint = "asahi" in system or "asahi" in asahi_env.lower() or machine in ("arm64", "aarch64")
    mlx_hint = "mlx" in mlx_env.lower() or (machine in ("arm64", "aarch64") and py_ver >= (3, 10))
    # Explicit score: arch + version hints
    score = int(asahi_hint) + int(mlx_hint)
    # Probe only; no import of mlx, no download, no launch
    ready = score >= 2
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{ready}|{machine}|{py_ver.major}.{py_ver.minor}".encode() + PACK
    ).hexdigest()[:16]
    return {
        "asahi_hint": asahi_hint,
        "mlx_hint": mlx_hint,
        "score": score,
        "ready": ready,
        "machine": machine,
        "system": system,
        "python": f"{py_ver.major}.{py_ver.minor}",
        "probe_only": True,
        "downloaded": False,
        "launched": False,
        "docker_sock_rejected": True,
        "tip": tip,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "note": "Asahi MLX probe only with local arch score; no download; no launch; from automations",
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
        "named": "Asahi MLX probe that stays probe-only (local arch)",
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
        "note": "Asahi MLX probe that stays probe-only with local arch score; path held; no poll; no model; no UE boot; additive 20261218",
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

    # Reject docker.sock in sock_path
    try:
        asahi_mlx_probe(sock_path="/var/run/docker.sock")
        errors.append("docker.sock sock_path should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Reject docker.sock in env
    try:
        asahi_mlx_probe(env_asahi="/var/run/docker.sock")
        errors.append("docker.sock env should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on env: {e}")

    # Default probe
    try:
        p = asahi_mlx_probe()
        if not p["probe_only"] or p["downloaded"] or p["launched"]:
            errors.append("probe must stay probe-only, no download, no launch")
        if p["rate"] != RATE or p["pool"] != POOL or p["mint"] is not False or p["socket"] is not False:
            errors.append("probe flags mismatch")
        if "tip" not in p or not isinstance(p["tip"], str):
            errors.append("missing tip")
        if not p["docker_sock_rejected"]:
            errors.append("docker flag")
        if "score" not in p or not isinstance(p["score"], int):
            errors.append("missing score")
        if "python" not in p:
            errors.append("missing python version")
    except Exception as e:
        errors.append(f"default probe raised: {e}")

    # Forced hints
    try:
        p2 = asahi_mlx_probe(env_asahi="asahi-linux", env_mlx="mlx")
        if not p2["asahi_hint"] or not p2["mlx_hint"] or not p2["ready"] or p2["score"] != 2:
            errors.append("forced hints failed")
        if p2["downloaded"] or p2["launched"]:
            errors.append("still no download/launch")
    except Exception as e:
        errors.append(f"forced probe raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 5, "rate": RATE, "probe_only": True}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asahi MLX probe that stays probe-only (local arch)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
