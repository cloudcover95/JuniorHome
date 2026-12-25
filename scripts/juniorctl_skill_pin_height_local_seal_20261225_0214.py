#!/usr/bin/env python3
"""juniorctl skill-pin height (local height seal 20261225_0214).

Advances juniorctl skill-pin height. Local deterministic height from skill id + hour seal.
Never opens network, never downloads, never pulls models, never touches docker.sock.
--selftest builds local height, confirms seal, rejects docker.sock path.
Stdlib only. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Does not wrap path.py, chain_record.py, or record_block.py.
Additive. Cap 1 file. Distinct by explicit local height seal for this hour.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
ITEM = "juniorctl skill-pin height"
SEAL_TAG = "juniorctl_skill_pin_height_local_seal_20261225_0214"
BIND = "127.0.0.1"


def skill_pin_height(skill_id: str = "frameforge", path: str | None = None) -> dict[str, Any]:
    """Local skill-pin height. Deterministic from skill_id + seal. Rejects docker.sock."""
    rejected = None
    if path and "docker.sock" in str(path).lower():
        rejected = "docker.sock"
    # Deterministic height from skill id + seal tag (local only)
    body = f"{ITEM}|{skill_id}|{SEAL_TAG}|{RATE}|{POOL}"
    height = int(hashlib.sha256(body.encode()).hexdigest()[:8], 16) % 10000
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": rejected is None,
        "item": ITEM,
        "skill_id": skill_id,
        "height": height,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "seal": seal,
        "rejected": rejected,
        "note": "local skill-pin height only; never downloads; no model pull; no UE boot; rejects docker.sock",
    }


def selftest() -> None:
    pin = skill_pin_height(skill_id="frameforge")
    assert pin["ok"] is True
    assert pin["skill_id"] == "frameforge"
    assert isinstance(pin["height"], int)
    assert 0 <= pin["height"] < 10000
    assert pin["rate"] == 0.05
    assert pin["pool"] == "held"
    assert pin["mint"] is False
    assert pin["socket"] is False
    assert pin["model_pull"] is False
    assert pin["ue5_launch"] is False
    assert len(pin["seal"]) == 16
    assert pin["rejected"] is None

    # Different skill yields different height
    other = skill_pin_height(skill_id="quill")
    assert other["height"] != pin["height"]
    assert other["ok"] is True

    # docker.sock path reject
    sock = skill_pin_height(path="/var/run/docker.sock")
    assert sock["rejected"] == "docker.sock"
    assert sock["ok"] is False

    print("selftest passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=ITEM)
    parser.add_argument("--selftest", action="store_true", help="run self-check and exit")
    args = parser.parse_args()
    if args.selftest or len(sys.argv) == 1:
        try:
            selftest()
            receipt = skill_pin_height()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = skill_pin_height()
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
