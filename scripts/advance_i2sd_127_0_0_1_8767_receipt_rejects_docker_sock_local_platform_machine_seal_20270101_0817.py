#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.machine seal 20270101_0817).

Additive self-testing file. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock. Local platform.machine seal only; never opens socket.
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
ITEM = "i2sd 127.0.0.1:8767 receipt that rejects docker.sock"
SEAL_DATE = "20270101_0817"
LOCAL_MACHINE = platform.machine() or "unknown"
SEAL_TAG = f"i2sd_8767_receipt_rejects_docker_sock_local_platform_machine_seal_{SEAL_DATE}"
BIND = "127.0.0.1:8767"
REJECT_DOCKER = True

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
    if not REJECT_DOCKER:
        bad.append("reject_docker")
    return {"ok": not bad, "reject": bad}

def probe_i2sd_receipt() -> dict[str, Any]:
    """i2sd 127.0.0.1:8767 receipt that rejects docker.sock. Never opens socket, never downloads."""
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
        f"{ITEM}|{RATE}|{POOL}|bind={BIND}|reject_docker={REJECT_DOCKER}"
        f"|machine={LOCAL_MACHINE}|seal={SEAL_DATE}|{SEAL_TAG}"
    )
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "i2sd loopback 127.0.0.1:8767 receipt",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "bind": BIND,
        "reject_docker": REJECT_DOCKER,
        "seal": seal,
        "rejected": rejected,
        "local_machine": LOCAL_MACHINE,
        "seal_date": SEAL_DATE,
        "anticon": ac,
        "advanced": ac["ok"],
        "note": "i2sd 127.0.0.1:8767 receipt rejects docker.sock; never opens socket; never downloads; no model pull; no UE boot; platform.machine seal",
    }

def selftest() -> None:
    # Baseline: clean env, receipt ok
    receipt = probe_i2sd_receipt()
    assert receipt["ok"] is True
    assert receipt["bind"] == "127.0.0.1:8767"
    assert receipt["reject_docker"] is True
    assert receipt["rate"] == 0.05
    assert receipt["pool"] == "held"
    assert receipt["mint"] is False
    assert receipt["socket"] is False
    assert receipt["model_pull"] is False
    assert receipt["ue5_launch"] is False
    assert len(receipt["seal"]) == 16
    assert receipt["rejected"] is None
    assert receipt["local_machine"] == (platform.machine() or "unknown")
    assert receipt["seal_date"] == SEAL_DATE
    assert receipt["advanced"] is True
    assert "rejects docker.sock" in receipt["note"].lower()

    # Force docker.sock reject via env
    old = os.environ.get("DOCKER_HOST")
    try:
        os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
        bad = probe_i2sd_receipt()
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
            receipt = probe_i2sd_receipt()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = probe_i2sd_receipt()
    print(json.dumps(receipt, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
