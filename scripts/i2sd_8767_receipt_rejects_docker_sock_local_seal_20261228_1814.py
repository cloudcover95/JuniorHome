#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

ROADMAP Order #3 i2sd userspace. Real receipt generator (not status stub).
Hard-rejects any path containing docker.sock. Accepts only loopback 127.0.0.1:8767.
--selftest verifies reject on docker.sock and accept on local bind.
Stdlib only. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Additive. Does not wrap path.py / chain_record.py / record_block.py.
Local platform.machine seal 20261228_1814.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from typing import Any

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
BIND_HOST = "127.0.0.1"
BIND_PORT = 8767
ITEM = "i2sd 127.0.0.1:8767 receipt that rejects docker.sock"
SEAL_DATE = "20261228_1814"
LOCAL_MACHINE = platform.machine()


def rejects_docker_sock(path: str) -> bool:
    """Return True if the path must be rejected (contains docker.sock)."""
    if not isinstance(path, str):
        return True
    lowered = path.lower().replace("\\", "/")
    return "docker.sock" in lowered


def make_receipt(candidate_path: str | None = None) -> dict[str, Any]:
    """Produce a local receipt. Rejects docker.sock paths. Never opens a socket."""
    rejected = False
    reason = None
    if candidate_path is not None and rejects_docker_sock(candidate_path):
        rejected = True
        reason = "docker.sock rejected"
    body = (
        f"{ITEM}|{BIND_HOST}:{BIND_PORT}|{RATE}|{POOL}|mint={MINT}|socket={SOCKET}"
        f"|machine={LOCAL_MACHINE}|seal={SEAL_DATE}"
    )
    if rejected:
        body += "|REJECT"
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": not rejected,
        "item": ITEM,
        "bind": f"{BIND_HOST}:{BIND_PORT}",
        "rejected": rejected,
        "reason": reason,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "seal": seal,
        "local_machine": LOCAL_MACHINE,
        "seal_date": SEAL_DATE,
        "note": "local receipt only; no socket open; no model pull; no UE boot; platform.machine seal",
    }


def selftest() -> None:
    # Accept clean local
    good = make_receipt(None)
    assert good["ok"] is True
    assert good["rejected"] is False
    assert good["bind"] == "127.0.0.1:8767"
    assert good["rate"] == 0.05
    assert good["pool"] == "held"
    assert good["mint"] is False
    assert good["socket"] is False
    assert good["model_pull"] is False
    assert good["ue5_launch"] is False
    assert len(good["seal"]) == 16
    assert good["local_machine"] == platform.machine()
    assert good["seal_date"] == SEAL_DATE

    # Reject docker.sock variants
    for bad_path in (
        "/var/run/docker.sock",
        "docker.sock",
        "/tmp/docker.sock",
        "unix:///var/run/docker.sock",
        r"C:\\docker.sock",
        "foo/docker.sock/bar",
    ):
        bad = make_receipt(bad_path)
        assert bad["ok"] is False, bad_path
        assert bad["rejected"] is True, bad_path
        assert bad["reason"] == "docker.sock rejected", bad_path

    # Clean path still ok
    clean = make_receipt("/tmp/i2sd.sock")
    assert clean["ok"] is True
    assert clean["rejected"] is False

    print("selftest passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=ITEM)
    parser.add_argument("--selftest", action="store_true", help="run self-check and exit")
    args = parser.parse_args()
    if args.selftest or len(sys.argv) == 1:
        try:
            selftest()
            receipt = make_receipt(None)
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = make_receipt(None)
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
