#!/usr/bin/env python3
"""
juniorctl skill-pin height (ROADMAP / BETA_TO_OS control surface).

Working module: compute and validate skill pin height for juniorctl.
Local only. Never opens sockets. Never downloads. Rejects docker.sock.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

RATE = 0.05
POOL_HELD = True
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
DOCKER_SOCK = "/var/run/docker.sock"
MAX_HEIGHT = 1024
MIN_HEIGHT = 0


def rejects_docker_sock(path: str) -> bool:
    """Hard reject any path that is or contains docker.sock."""
    if not path:
        return False
    norm = os.path.normpath(path)
    if norm == DOCKER_SOCK or "docker.sock" in norm.lower():
        return True
    return False


def skill_pin_height(
    skill: str,
    height: int | None = None,
    sock_path: str | None = None,
) -> dict:
    """
    Compute or validate skill pin height for juniorctl.
    Returns height (int), tip hash, and flags. Never launches, never sockets.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")
    if not skill or not isinstance(skill, str):
        raise ValueError("skill required")
    if "docker.sock" in skill.lower():
        raise ValueError("docker.sock rejected in skill")

    # Canonical pin: sha256 of skill name, take first 8 hex as height base
    pin = hashlib.sha256(skill.encode("utf-8")).hexdigest()[:16]
    base_h = int(pin[:8], 16) % (MAX_HEIGHT + 1)

    if height is None:
        h = base_h
    else:
        try:
            h = int(height)
        except (TypeError, ValueError):
            raise ValueError("height must be int")
        if h < MIN_HEIGHT or h > MAX_HEIGHT:
            raise ValueError(f"height {h} out of range [{MIN_HEIGHT}, {MAX_HEIGHT}]")

    tip = hashlib.sha256(
        f"{skill}|{h}|{RATE}|{POOL_HELD}".encode() + pin.encode()
    ).hexdigest()[:16]

    return {
        "skill": skill,
        "height": h,
        "base_height": base_h,
        "pin": pin,
        "tip": tip,
        "rate": RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "default_surface": "FrameForge2D",
    }


def selftest() -> None:
    """Verify skill pin height and rejects docker.sock."""
    # Reject docker.sock in sock_path
    try:
        skill_pin_height("testskill", sock_path=DOCKER_SOCK)
        raise AssertionError("should have rejected docker.sock")
    except ValueError as e:
        assert "docker.sock" in str(e)

    # Reject docker.sock in skill name
    try:
        skill_pin_height("/var/run/docker.sock")
        raise AssertionError("should have rejected docker.sock in skill")
    except ValueError as e:
        assert "docker.sock" in str(e)

    # Default height from pin
    r1 = skill_pin_height("Vesper")
    assert isinstance(r1["height"], int)
    assert MIN_HEIGHT <= r1["height"] <= MAX_HEIGHT
    assert r1["rate"] == RATE
    assert r1["pool_held"] is True
    assert r1["mint"] is False
    assert r1["socket"] is False
    assert r1["default_surface"] == "FrameForge2D"
    assert r1["tip"] is not None

    # Explicit valid height
    r2 = skill_pin_height("Quill", height=42)
    assert r2["height"] == 42
    assert r2["base_height"] == skill_pin_height("Quill")["height"]

    # Out of range
    try:
        skill_pin_height("Relay", height=9999)
        raise AssertionError("should reject height > MAX")
    except ValueError as e:
        assert "out of range" in str(e)

    # Empty skill
    try:
        skill_pin_height("")
        raise AssertionError("should reject empty skill")
    except ValueError:
        pass

    print("selftest passed")


def main() -> int:
    p = argparse.ArgumentParser(description="juniorctl skill-pin height")
    p.add_argument("--selftest", action="store_true", help="Run selftest and exit")
    p.add_argument("--skill", type=str, default="Forge", help="Skill name")
    p.add_argument("--height", type=int, default=None, help="Explicit height")
    args = p.parse_args()
    if args.selftest:
        selftest()
        return 0
    result = skill_pin_height(args.skill, args.height)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
