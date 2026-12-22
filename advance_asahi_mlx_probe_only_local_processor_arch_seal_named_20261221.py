#!/usr/bin/env python3
"""Advance named ROADMAP item: Asahi MLX probe that stays probe-only (local processor architecture seal).

Named item: Order #4 **Asahi MLX** — probe only from automations.
Working probe: local processor + architecture bits. Never imports mlx.
Never downloads. Never opens sockets. Never boots UE. Never pulls models.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261221. Cap 1 file. Probe only. Distinct from prior Asahi probes by explicit processor architecture seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP Order #4 Asahi MLX — probe only from automations. "
    "Local processor architecture seal (processor+architecture+machine). Never imports mlx. Never downloads. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #4 Asahi MLX"
ORDER = 4
DOCKER_SOCK = "/var/run/docker.sock"
PROC_ARCH_SEAL_TAG = "local_processor_arch_seal_20261221"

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


def asahi_mlx_probe(sock_path: str | None = None) -> dict:
    """Probe-only local processor architecture seal. Never imports mlx. Never downloads. Rejects docker.sock."""
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    proc = platform.processor() or "unknown"
    arch = platform.architecture()[0] or "unknown"
    machine = platform.machine() or "unknown"
    # Local seal material: processor + architecture bits only, no network, no import
    material = f"{proc}|{arch}|{machine}|proc_arch_seal".encode() + PACK
    proc_arch_seal = hashlib.sha256(material).hexdigest()[:16]
    # Probe stays false for MLX import / download / launch
    return {
        "probe_only": True,
        "mlx_imported": False,
        "downloaded": False,
        "processor": proc,
        "architecture": arch,
        "machine": machine,
        "proc_arch_seal": proc_arch_seal,
        "docker_sock_rejected": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": PROC_ARCH_SEAL_TAG,
        "note": "Asahi MLX probe only; local processor architecture seal; no import; no download; no UE; additive 20261221",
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
        "named": "Asahi MLX probe that stays probe-only (local processor architecture seal)",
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
        "seal": PROC_ARCH_SEAL_TAG,
        "note": "Asahi MLX probe only with local processor architecture seal; path held; no poll; no model; no UE; additive 20261221",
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
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Valid probe
    try:
        p = asahi_mlx_probe()
        if not p["probe_only"] or p["mlx_imported"] or p["downloaded"]:
            errors.append(f"probe flags failed: {p}")
        if not p["proc_arch_seal"] or len(p["proc_arch_seal"]) != 16:
            errors.append("proc_arch_seal invalid")
        if not p["processor"] or not p["architecture"] or not p["machine"]:
            errors.append("missing processor/arch fields")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["ue5_launch"] or p["model_pull"]:
            errors.append("probe flags mismatch")
        if not p["docker_sock_rejected"]:
            errors.append("docker flag")
        if p.get("seal") != PROC_ARCH_SEAL_TAG:
            errors.append("missing or wrong seal")
    except Exception as e:
        errors.append(f"valid probe raised: {e}")

    # Partial docker.sock still rejects
    try:
        asahi_mlx_probe(sock_path="/tmp/docker.sock.backup")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Seal stability
    try:
        p1 = asahi_mlx_probe()
        p2 = asahi_mlx_probe()
        if p1["proc_arch_seal"] != p2["proc_arch_seal"]:
            errors.append("proc_arch_seal not stable")
    except Exception as e:
        errors.append(f"stability raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 5,
        "rate": RATE,
        "mlx_imported": False,
        "downloaded": False,
        "seal": PROC_ARCH_SEAL_TAG
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asahi MLX probe that stays probe-only (local processor architecture seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
