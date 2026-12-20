#!/usr/bin/env python3
"""UE5 launch gate that stays false (local watts seal).

ROADMAP Order #5 UE5 launched — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D.
os_route.launch false until then. Always returns launch=false.
base rate 0.05. pool held. mint false. socket false.
No model pull. No UE boot. No rate poll. Stdlib only.
Does not wrap path.py, chain_record.py, or record_block.py.
"""
from __future__ import annotations

import argparse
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
RATE_POLL = False
LAUNCH = False
ITEM = "UE5 launch gate that stays false"
SOURCE = "docs/ROADMAP.md Order #5"
ORDER = 5
FORBIDDEN = "docker.sock"
WATTS_MIN = 80
ENV_UE5 = "JUNIOR_UE5"


def gate(path: str | None = None, watts: int = 0) -> dict:
    """Always-false launch gate with local watts seal. Rejects docker.sock."""
    base = {
        "item": ITEM,
        "source": SOURCE,
        "order": ORDER,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue_boot": UE_BOOT,
        "rate_poll": RATE_POLL,
        "launch": LAUNCH,
        "watts_min": WATTS_MIN,
    }
    if path and FORBIDDEN in path:
        base.update({
            "ok": False,
            "reason": "docker.sock rejected",
            "seal": None,
        })
        return base
    ue5_set = os.environ.get(ENV_UE5, "0").strip() == "1"
    watts_ok = watts >= WATTS_MIN
    # Seal from local constants only; never launches
    body = f"{ITEM}|{LAUNCH}|{RATE}|{POOL}|{watts}".encode()
    seal = hashlib.sha256(body).hexdigest()[:16]
    base.update({
        "ok": True,
        "ue5_env": ue5_set,
        "watts_ok": watts_ok,
        "seal": seal,
        "note": "launch stays false; default FrameForge2D",
    })
    return base


def selftest() -> int:
    """Verify launch always false, rejects docker.sock, produces seal."""
    bad = gate(path="/var/run/docker.sock")
    if bad.get("ok"):
        print("SELFTEST FAIL: expected reject on docker.sock", file=sys.stderr)
        return 1
    if bad.get("reason") != "docker.sock rejected":
        print("SELFTEST FAIL: unexpected reject reason", file=sys.stderr)
        return 1
    print("SELFTEST PASS: rejects docker.sock")

    low = gate(watts=45)
    if low.get("launch") is not False:
        print("SELFTEST FAIL: launch must stay false", file=sys.stderr)
        return 1
    if not low.get("seal"):
        print("SELFTEST FAIL: missing seal", file=sys.stderr)
        return 1
    print("SELFTEST PASS: launch false on low watts")

    high = gate(watts=100)
    if high.get("launch") is not False:
        print("SELFTEST FAIL: launch must stay false even on high watts", file=sys.stderr)
        return 1
    if high.get("seal") == low.get("seal"):
        print("SELFTEST FAIL: seal should differ with watts", file=sys.stderr)
        return 1
    print("SELFTEST PASS: launch false on high watts, seal varies")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local watts seal)"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run self-test: verify reject docker.sock and launch always false",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Optional path to check (rejected if contains docker.sock)",
    )
    parser.add_argument(
        "--watts",
        type=int,
        default=0,
        help="Local watts value for seal (does not enable launch)",
    )
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    result = gate(path=args.path, watts=args.watts)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
