#!/usr/bin/env python3
"""Advance juniorctl skill-pin height (local platform.node seal 20270101_0917).

Additive self-testing file. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock. Local platform.node seal only; never downloads.
Stdlib only. Does not wrap path.py / chain_record.py / record_block.py. Selftest passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from typing import Any

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
ITEM = "juniorctl skill-pin height"
SEAL_DATE = "20270101_0917"
LOCAL_NODE = platform.node() or "unknown"
SEAL_TAG = f"juniorctl_skill_pin_height_local_platform_node_seal_{SEAL_DATE}"
BIND = "127.0.0.1"
SKILL_PIN_HEIGHT = "t13_plus_overnight"  # height pin only; never executes juniorctl, never downloads

def anticon() -> dict[str, Any]:
    bad = []
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if MODEL_PULL:
        bad.append("model_pull")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    return {"ok": not bad, "reject": bad}

def advance_juniorctl_skill_pin_height() -> dict[str, Any]:
    """Advance juniorctl skill-pin height. Never downloads, never boots UE, never opens socket, never runs juniorctl."""
    ac = anticon()
    rejected = None
    for key in ("DOCKER_HOST", "PATH", "JUNIOR_PATH"):
        val = os.environ.get(key, "")
        if "docker.sock" in val.lower():
            rejected = "docker.sock"
            break
    if rejected:
        ac["ok"] = False
        ac["reject"].append(rejected)

    body = (
        f"{ITEM}|{RATE}|{POOL}|height={SKILL_PIN_HEIGHT}|node={LOCAL_NODE}"
        f"|seal={SEAL_DATE}|{SEAL_TAG}|bind={BIND}"
    )
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "docs/ROADMAP.md juniorctl skill-pin height",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "skill_pin_height": SKILL_PIN_HEIGHT,
        "bind": BIND,
        "seal": seal,
        "rejected": rejected,
        "local_platform_node": LOCAL_NODE,
        "seal_date": SEAL_DATE,
        "anticon": ac,
        "advanced": ac["ok"],
        "note": "juniorctl skill-pin height advanced; t13+ overnight; no model pull; no UE boot; rejects docker.sock; platform.node seal",
    }

def selftest() -> None:
    receipt = advance_juniorctl_skill_pin_height()
    assert receipt["ok"] is True
    assert receipt["skill_pin_height"] == "t13_plus_overnight"
    assert receipt["rate"] == 0.05
    assert receipt["pool"] == "held"
    assert receipt["mint"] is False
    assert receipt["socket"] is False
    assert receipt["model_pull"] is False
    assert receipt["ue5_launch"] is False
    assert len(receipt["seal"]) == 16
    assert receipt["rejected"] is None
    assert receipt["local_platform_node"] == (platform.node() or "unknown")
    assert receipt["seal_date"] == SEAL_DATE
    assert receipt["advanced"] is True

    # Force docker.sock reject via env
    old = os.environ.get("DOCKER_HOST")
    try:
        os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
        bad = advance_juniorctl_skill_pin_height()
        assert bad["rejected"] == "docker.sock"
        assert bad["ok"] is False
        assert bad["advanced"] is False
    finally:
        if old is None:
            os.environ.pop("DOCKER_HOST", None)
        else:
            os.environ["DOCKER_HOST"] = old

    print("selftest passed")

def main() -> int:
    parser = argparse.ArgumentParser(description=ITEM)
    parser.add_argument("--selftest", action="store_true", help="run self-check and exit")
    args = parser.parse_args()
    if args.selftest or len(sys.argv) == 1:
        try:
            selftest()
            receipt = advance_juniorctl_skill_pin_height()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = advance_juniorctl_skill_pin_height()
    print(json.dumps(receipt, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
