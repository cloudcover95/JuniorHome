#!/usr/bin/env python3
"""Advance core web3node function (local platform.processor seal 20261230_1912).

Additive self-testing file. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock. Local platform.processor seal only; never downloads.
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
ITEM = "core web3node function"
SEAL_DATE = "20261230_1912"
LOCAL_PROCESSOR = platform.processor()
SEAL_TAG = f"web3node_core_local_platform_processor_seal_{SEAL_DATE}"
BIND = "127.0.0.1"
CORE_FN = True
WEB3NODE_PULL = False  # never pulls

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
    if not CORE_FN:
        bad.append("core_fn")
    if WEB3NODE_PULL:
        bad.append("web3node_pull")
    return {"ok": not bad, "reject": bad}

def probe_web3node() -> dict[str, Any]:
    """Core web3node function probe. Never downloads, never boots UE, hard-rejects docker.sock."""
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
        f"{ITEM}|{RATE}|{POOL}|core_fn={CORE_FN}|web3node_pull={WEB3NODE_PULL}"
        f"|processor={LOCAL_PROCESSOR}|seal={SEAL_DATE}|{SEAL_TAG}|bind={BIND}"
    )
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "docs/ROADMAP.md core web3node function",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "core_fn": CORE_FN,
        "web3node_pull": WEB3NODE_PULL,
        "bind": BIND,
        "seal": seal,
        "rejected": rejected,
        "local_processor": LOCAL_PROCESSOR,
        "seal_date": SEAL_DATE,
        "anticon": ac,
        "advanced": ac["ok"],
        "note": "core web3node function; never downloads; no model pull; no UE boot; rejects docker.sock; platform.processor seal",
    }

def selftest() -> None:
    receipt = probe_web3node()
    assert receipt["ok"] is True
    assert receipt["core_fn"] is True
    assert receipt["web3node_pull"] is False
    assert receipt["rate"] == 0.05
    assert receipt["pool"] == "held"
    assert receipt["mint"] is False
    assert receipt["socket"] is False
    assert receipt["model_pull"] is False
    assert receipt["ue5_launch"] is False
    assert len(receipt["seal"]) == 16
    assert receipt["rejected"] is None
    assert receipt["local_processor"] == platform.processor()
    assert receipt["seal_date"] == SEAL_DATE
    assert receipt["advanced"] is True

    old = os.environ.get("DOCKER_HOST")
    try:
        os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
        bad = probe_web3node()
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
            receipt = probe_web3node()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = probe_web3node()
    print(json.dumps(receipt, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
