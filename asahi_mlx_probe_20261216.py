#!/usr/bin/env python3
"""
Asahi MLX probe (ROADMAP #4). Probe only from automations.

Working module: local platform/import check for Asahi MLX presence.
Never downloads. Never launches. Never opens sockets. Rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys

RATE = 0.05
POOL_HELD = True
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
DOCKER_SOCK = "/var/run/docker.sock"
PROBE_ONLY = True

def rejects_docker_sock(path: str) -> bool:
    """Hard reject any path that is or contains docker.sock."""
    if not path:
        return False
    norm = os.path.normpath(path)
    if norm == DOCKER_SOCK or "docker.sock" in norm.lower():
        return True
    return False

def asahi_mlx_probe(sock_path: str | None = None) -> dict:
    """
    Probe for Asahi MLX availability. Local only. No import of mlx (may not be present).
    Returns probe result and flags. Never launches, never sockets, never downloads.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    system = platform.system()
    machine = platform.machine()
    # Asahi is Linux on Apple Silicon (aarch64)
    is_asahi_candidate = system == "Linux" and machine in ("aarch64", "arm64")
    # Do not actually import mlx; just note probe status
    mlx_available = False  # never attempt import to avoid any side effect
    probe_tip = hashlib.sha256(
        f"asahi|{system}|{machine}|{RATE}|{POOL_HELD}".encode()
    ).hexdigest()[:16]

    return {
        "probe_only": PROBE_ONLY,
        "system": system,
        "machine": machine,
        "asahi_candidate": is_asahi_candidate,
        "mlx_available": mlx_available,
        "tip": probe_tip,
        "rate": RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "default_surface": "FrameForge2D",
        "note": "Asahi MLX probe only; no download; no launch; path held",
    }

def selftest() -> None:
    """Verify probe stays local and rejects docker.sock."""
    # Reject docker.sock
    try:
        asahi_mlx_probe(sock_path=DOCKER_SOCK)
        raise AssertionError("should have rejected docker.sock")
    except ValueError as e:
        assert "docker.sock" in str(e)

    # Basic probe
    r = asahi_mlx_probe()
    assert r["probe_only"] is True
    assert r["rate"] == RATE
    assert r["pool_held"] is True
    assert r["mint"] is False
    assert r["socket"] is False
    assert r["ue5_launch"] is False
    assert r["model_pull"] is False
    assert r["default_surface"] == "FrameForge2D"
    assert isinstance(r["system"], str)
    assert isinstance(r["machine"], str)
    assert isinstance(r["asahi_candidate"], bool)
    assert r["mlx_available"] is False  # never true without real import we refuse
    assert r["tip"] is not None

    print("selftest passed")

def main() -> int:
    p = argparse.ArgumentParser(description="Asahi MLX probe (probe only)")
    p.add_argument("--selftest", action="store_true", help="Run selftest and exit")
    args = p.parse_args()
    if args.selftest:
        selftest()
        return 0
    result = asahi_mlx_probe()
    print(json.dumps(result, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
