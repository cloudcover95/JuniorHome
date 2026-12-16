#!/usr/bin/env python3
"""
UE5 launch gate that stays false (ROADMAP #5).

Checks JUNIOR_UE5 and watts>=80 but launch remains false.
Default FrameForge2D. os_route.launch false until then.
Never boots UE5. Never downloads. Rejects docker.sock.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
"""
from __future__ import annotations

import argparse
import os
import sys

RATE = 0.05
POOL_HELD = True
MINT = False
SOCKET = False
MIN_WATTS = 80
DOCKER_SOCK = "/var/run/docker.sock"


def rejects_docker_sock(path: str) -> bool:
    """Hard reject any path that is or contains docker.sock."""
    if not path:
        return True
    norm = os.path.normpath(path)
    if norm == DOCKER_SOCK or "docker.sock" in norm:
        return True
    return False


def ue5_launch_gate(
    junior_ue5: str | None = None,
    watts: float | None = None,
    sock_path: str | None = None,
) -> dict:
    """
    Core gate. Returns dict with launch always False.
    Never launches UE5. Never opens sockets. Never pulls models.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    env_flag = (junior_ue5 if junior_ue5 is not None else os.environ.get("JUNIOR_UE5", "")).strip()
    try:
        w = float(watts) if watts is not None else float(os.environ.get("JUNIOR_WATTS", "0") or 0)
    except (TypeError, ValueError):
        w = 0.0

    conditions_met = env_flag == "1" and w >= MIN_WATTS
    # Gate stays closed. Launch is always false.
    return {
        "launch": False,
        "conditions_met": conditions_met,
        "rate": RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "watts": w,
        "junior_ue5": env_flag,
        "default_surface": "FrameForge2D",
    }


def selftest() -> None:
    """Verify gate stays false and rejects docker.sock."""
    # Reject docker.sock
    try:
        ue5_launch_gate(sock_path=DOCKER_SOCK)
        raise AssertionError("should have rejected docker.sock")
    except ValueError as e:
        assert "docker.sock" in str(e)

    # Conditions not met -> false
    r1 = ue5_launch_gate(junior_ue5="0", watts=100.0)
    assert r1["launch"] is False
    assert r1["conditions_met"] is False
    assert r1["rate"] == RATE
    assert r1["pool_held"] is True
    assert r1["mint"] is False
    assert r1["socket"] is False

    # Conditions met -> still false
    r2 = ue5_launch_gate(junior_ue5="1", watts=85.0)
    assert r2["launch"] is False
    assert r2["conditions_met"] is True
    assert r2["default_surface"] == "FrameForge2D"

    # Env fallback, still false
    old = os.environ.get("JUNIOR_UE5")
    try:
        os.environ["JUNIOR_UE5"] = "1"
        r3 = ue5_launch_gate(watts=90.0)
        assert r3["launch"] is False
    finally:
        if old is None:
            os.environ.pop("JUNIOR_UE5", None)
        else:
            os.environ["JUNIOR_UE5"] = old

    print("selftest passed")


def main() -> int:
    p = argparse.ArgumentParser(description="UE5 launch gate that stays false")
    p.add_argument("--selftest", action="store_true", help="Run selftest and exit")
    args = p.parse_args()
    if args.selftest:
        selftest()
        return 0
    # Default: report current gate (no side effects)
    result = ue5_launch_gate()
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
