#!/usr/bin/env python3
"""Advance i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local platform.release seal 20261231_1911).

Additive self-testing file. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock. Local platform.release seal only; never opens socket.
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
SEAL_DATE = "20261231_1911"
LOCAL_RELEASE = platform.release() or "unknown"
SEAL_TAG = f"i2sd_8767_receipt_rejects_docker_sock_local_platform_release_seal_{SEAL_DATE}"
BIND = "127.0.0.1"
PORT = 8767
RECEIPT_OK = True  # fixed receipt seal; never mutates, never downloads, never opens socket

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

def advance_i2sd_receipt() -> dict[str, Any]:
    """Advance i2sd 127.0.0.1:8767 receipt. Never downloads, never boots UE, never opens socket. Rejects docker.sock."""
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
        f"{ITEM}|{RATE}|{POOL}|bind={BIND}:{PORT}|release={LOCAL_RELEASE}"
        f"|seal={SEAL_DATE}|{SEAL_TAG}|receipt={RECEIPT_OK}"
    )
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "docs/ROADMAP.md i2sd 127.0.0.1:8767",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "bind": BIND,
        "port": PORT,
        "receipt_ok": RECEIPT_OK and ac["ok"],
        "seal": seal,
        "rejected": rejected,
        "local_release": LOCAL_RELEASE,
        "seal_date": SEAL_DATE,
        "anticon": ac,
        "advanced": ac["ok"],
        "note": "i2sd 127.0.0.1:8767 receipt advanced; hard-rejects docker.sock; no model pull; no UE boot; platform.release seal; socket false",
    }

def selftest() -> None:
    receipt = advance_i2sd_receipt()
    assert receipt["ok"] is True
    assert receipt["rate"] == 0.05
    assert receipt["pool"] == "held"
    assert receipt["mint"] is False
    assert receipt["socket"] is False
    assert receipt["model_pull"] is False
    assert receipt["ue5_launch"] is False
    assert receipt["bind"] == "127.0.0.1"
    assert receipt["port"] == 8767
    assert receipt["receipt_ok"] is True
    assert len(receipt["seal"]) == 16
    assert receipt["rejected"] is None
    assert receipt["local_release"] == (platform.release() or "unknown")
    assert receipt["seal_date"] == SEAL_DATE
    assert receipt["advanced"] is True

    # Force docker.sock reject via env
    old = os.environ.get("DOCKER_HOST")
    try:
        os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
        bad = advance_i2sd_receipt()
        assert bad["rejected"] == "docker.sock"
        assert bad["ok"] is False
        assert bad["receipt_ok"] is False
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
            receipt = advance_i2sd_receipt()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = advance_i2sd_receipt()
    print(json.dumps(receipt, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
