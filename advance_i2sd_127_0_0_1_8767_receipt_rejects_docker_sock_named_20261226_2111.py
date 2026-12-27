#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

Additive advance. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No status stubs. No wrappers on path.py, chain_record.py, or record_block.py.
Stdlib only. Local seal. Never listens. Path held.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE_BOOT = False
BIND = "127.0.0.1:8767"
ITEM = "i2sd 127.0.0.1:8767 receipt that rejects docker.sock"
SEAL_TAG = "local_i2sd_8767_receipt_rejects_docker_sock_20261226_2111"
DOCKER_SOCK_REJECT = True

def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}|{SEAL_TAG}"
    return hashlib.sha256(body.encode()).hexdigest()[:16]

def receipt(prev: str = "0" * 16, docker_sock: bool = False) -> dict:
    """Return receipt. Rejects docker.sock. Never opens socket. Never downloads."""
    if docker_sock or "docker.sock" in str(os.environ.get("DOCKER_HOST", "")):
        return {
            "ok": False,
            "why": "docker.sock",
            "item": ITEM,
            "bind": BIND,
            "rate": RATE,
            "mint": MINT,
            "socket": SOCKET,
            "pool": POOL,
            "model_pull": MODEL_PULL,
            "ue_boot": UE_BOOT,
            "seal": SEAL_TAG,
        }
    if not BIND.startswith("127.0.0.1:"):
        return {"ok": False, "why": "bind", "item": ITEM}
    tip = close(prev, BIND)
    return {
        "ok": True,
        "item": ITEM,
        "bind": BIND,
        "docker_sock": False,
        "rate": RATE,
        "hash": tip,
        "mint": MINT,
        "socket": SOCKET,
        "pool": POOL,
        "model_pull": MODEL_PULL,
        "ue_boot": UE_BOOT,
        "seal": SEAL_TAG,
        "note": "i2sd receipt rejects docker.sock; local only; no listen; no pull; no UE",
    }

def selftest() -> int:
    """Run checks. Exit 0 on pass. No network. No UE. No downloads."""
    row = receipt()
    bad = receipt(docker_sock=True)
    assert row["ok"] is True
    assert row["rate"] == 0.05
    assert row["bind"] == "127.0.0.1:8767"
    assert row["mint"] is False
    assert row["socket"] is False
    assert row["pool"] == "held"
    assert row["model_pull"] is False
    assert row["ue_boot"] is False
    assert not bad["ok"]
    assert bad["why"] == "docker.sock"
    # tip is stable for same prev
    tip2 = receipt(prev="0" * 16)["hash"]
    assert row["hash"] == tip2
    # different prev changes tip
    tip3 = receipt(prev="1" * 16)["hash"]
    assert tip3 != row["hash"]
    return 0

def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()
    print(json.dumps(receipt(), indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
