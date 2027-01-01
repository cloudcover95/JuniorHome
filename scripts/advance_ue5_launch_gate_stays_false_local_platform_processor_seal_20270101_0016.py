#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local platform.processor seal 20270101_0016).

Additive self-testing file. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock. Local platform.processor seal only; never launches UE. Never downloads.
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
ITEM = "UE5 launch gate that stays false"
SEAL_DATE = "20270101_0016"
LOCAL_PROCESSOR = platform.processor() or platform.machine()
SEAL_TAG = f"ue5_launch_gate_stays_false_local_platform_processor_seal_{SEAL_DATE}"
BIND = "127.0.0.1"
GATE_STAYS_FALSE = True
UE_BOOT = False  # never boots UE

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
    if not GATE_STAYS_FALSE:
        bad.append("gate_stays_false")
    if UE_BOOT:
        bad.append("ue_boot")
    return {"ok": not bad, "reject": bad}

def probe_ue5_gate() -> dict[str, Any]:
    """UE5 launch gate that stays false. Never launches UE, never downloads, never opens socket."""
    ac = anticon()
    # Hard-reject if any env or path mentions docker.sock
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
        f"{ITEM}|{RATE}|{POOL}|gate_stays_false={GATE_STAYS_FALSE}|ue_boot={UE_BOOT}"
        f"|processor={LOCAL_PROCESSOR}|seal={SEAL_DATE}|{SEAL_TAG}|bind={BIND}"
    )
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "docs/ROADMAP.md Order #5 UE5 launched — gate stays false",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "gate_stays_false": GATE_STAYS_FALSE,
        "ue_boot": UE_BOOT,
        "bind": BIND,
        "seal": seal,
        "rejected": rejected,
        "local_processor": LOCAL_PROCESSOR,
        "seal_date": SEAL_DATE,
        "anticon": ac,
        "advanced": ac["ok"],
        "note": "UE5 launch gate stays false; never boots UE; never downloads; no model pull; no UE boot; rejects docker.sock; platform.processor seal",
    }

def selftest() -> None:
    # Baseline: clean env, gate stays false
    receipt = probe_ue5_gate()
    assert receipt["ok"] is True
    assert receipt["gate_stays_false"] is True
    assert receipt["ue_boot"] is False
    assert receipt["rate"] == 0.05
    assert receipt["pool"] == "held"
    assert receipt["mint"] is False
    assert receipt["socket"] is False
    assert receipt["model_pull"] is False
    assert receipt["ue5_launch"] is False
    assert len(receipt["seal"]) == 16
    assert receipt["rejected"] is None
    assert receipt["local_processor"] == (platform.processor() or platform.machine())
    assert receipt["seal_date"] == SEAL_DATE
    assert receipt["advanced"] is True
    assert "never boots" in receipt["note"].lower()

    # Force docker.sock reject via env
    old = os.environ.get("DOCKER_HOST")
    try:
        os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
        bad = probe_ue5_gate()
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
            receipt = probe_ue5_gate()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = probe_ue5_gate()
    print(json.dumps(receipt, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
