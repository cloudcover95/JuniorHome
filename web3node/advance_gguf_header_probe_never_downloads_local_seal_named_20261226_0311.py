#!/usr/bin/env python3
"""GGUF header probe that never downloads.

Additive core function. Local only.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No wrappers on path.py / chain_record.py / record_block.py.
Stdlib only. Probes local GGUF magic/version bytes. Never downloads. Rejects docker.sock.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from typing import Dict, Any, Optional

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
ITEM = "GGUF header probe that never downloads"
SEAL = "20261226_0311"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3


def anticon() -> Dict[str, Any]:
    bad = []
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("docker.sock") or "/var/run/docker.sock" in p


def local_seal() -> str:
    """Local platform.uname seal. No network."""
    un = platform.uname()
    body = f"{un.system}|{un.node}|{un.release}|{un.machine}|{SEAL}|{os.getpid()}".encode()
    return hashlib.sha256(body).hexdigest()[:16]


def probe_header(data: bytes, path: str = "") -> Dict[str, Any]:
    """Probe GGUF header from local bytes. Never downloads."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "floor", "anticon": ac, "item": ITEM}

    if reject_docker_sock(path):
        return {
            "ok": False,
            "reason": "docker.sock rejected",
            "item": ITEM,
        }

    if not data or len(data) < 8:
        return {"ok": False, "reason": "short header", "item": ITEM, "len": len(data) if data else 0}

    magic = data[:4]
    if magic != GGUF_MAGIC:
        return {"ok": False, "reason": "bad magic", "magic": magic.hex(), "item": ITEM}

    # version is uint32 little-endian at offset 4
    version = int.from_bytes(data[4:8], "little")
    seal = local_seal()
    tip = hashlib.sha256(data[:16] + seal.encode()).hexdigest()

    return {
        "ok": True,
        "item": ITEM,
        "magic": magic.decode("ascii", errors="replace"),
        "version": version,
        "expected_version": GGUF_VERSION,
        "version_ok": version == GGUF_VERSION,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": seal,
        "hash": tip[:16],
        "note": "GGUF header probe; local bytes only; never downloads; path held",
    }


def selftest() -> int:
    """Run checks. Exit 0 on pass. No network. No UE. No downloads."""
    errors = []

    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags bad")

    # Valid local header
    good_data = GGUF_MAGIC + GGUF_VERSION.to_bytes(4, "little") + b"\x00" * 8
    good = probe_header(good_data)
    if not good.get("ok") or good.get("magic") != "GGUF" or not good.get("version_ok"):
        errors.append(f"good probe failed: {good}")

    # Bad magic
    bad_magic = b"XXXX" + GGUF_VERSION.to_bytes(4, "little")
    bad1 = probe_header(bad_magic)
    if bad1.get("ok") or "bad magic" not in str(bad1.get("reason", "")):
        errors.append(f"bad magic not rejected: {bad1}")

    # Short
    bad2 = probe_header(b"GG")
    if bad2.get("ok"):
        errors.append("short not rejected")

    # docker.sock
    bad3 = probe_header(good_data, path="/var/run/docker.sock")
    if bad3.get("ok") or "docker.sock" not in str(bad3.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad3}")

    # Seal is local and deterministic within process
    s1 = local_seal()
    s2 = local_seal()
    if s1 != s2 or len(s1) != 16:
        errors.append("seal not stable")

    # Different data different hash
    alt = probe_header(GGUF_MAGIC + (GGUF_VERSION + 1).to_bytes(4, "little"))
    if alt.get("hash") == good.get("hash"):
        errors.append("hashes not distinct")

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "ok": True,
        "selftest": "pass",
        "sample_hash": good["hash"],
        "magic": good["magic"],
        "version": good["version"],
        "seal": good["seal"],
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv or "-t" in sys.argv:
        sys.exit(selftest())
    # Default: probe empty / no download
    out = probe_header(b"")
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
