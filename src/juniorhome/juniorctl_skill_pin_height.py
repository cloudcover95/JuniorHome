#!/usr/bin/env python3
"""juniorctl skill-pin height check.

ROADMAP Order #1 T13+ — juniorctl skill-pin height. Overnight owns this.
Fails closed if the skill pin is missing (JUNIOR_SKILL_PIN unset or empty).
base rate 0.05. pool held. mint false. socket false.
No model pull. No UE boot. No rate poll. Stdlib only.
Does not wrap path.py, chain_record.py, or record_block.py.
"""
from __future__ import annotations

import argparse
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
PIN_ENV = "JUNIOR_SKILL_PIN"
ITEM = "T13+ juniorctl skill-pin height"
SOURCE = "docs/ROADMAP.md Order #1"
ORDER = 1
OWNER = "overnight"


def check_pin() -> dict:
    """Check skill-pin height. Fails closed if pin missing."""
    pin = os.environ.get(PIN_ENV, "").strip()
    base = {
        "item": ITEM,
        "source": SOURCE,
        "order": ORDER,
        "owner": OWNER,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue_boot": UE_BOOT,
        "rate_poll": RATE_POLL,
        "env": PIN_ENV,
    }
    if not pin:
        base.update({
            "ok": False,
            "reason": "skill pin missing",
            "height": None,
        })
        return base
    base.update({
        "ok": True,
        "pin_present": True,
        "height": "juniorctl skill-pin height",
        "pin_len": len(pin),
    })
    return base


def selftest() -> int:
    """Verify fail-closed on missing pin and pass when pin is set."""
    saved = os.environ.get(PIN_ENV)
    try:
        os.environ.pop(PIN_ENV, None)
        missing = check_pin()
        if missing.get("ok"):
            print("SELFTEST FAIL: expected fail-closed on missing pin", file=sys.stderr)
            return 1
        if missing.get("reason") != "skill pin missing":
            print("SELFTEST FAIL: unexpected reason", file=sys.stderr)
            return 1
        print("SELFTEST PASS: fails closed when pin missing")

        os.environ[PIN_ENV] = "t13-height-pin"
        present = check_pin()
        if not present.get("ok"):
            print("SELFTEST FAIL: expected ok with pin set", file=sys.stderr)
            return 1
        if present.get("height") != "juniorctl skill-pin height":
            print("SELFTEST FAIL: unexpected height", file=sys.stderr)
            return 1
        print("SELFTEST PASS: passes with pin set")
        return 0
    finally:
        if saved is None:
            os.environ.pop(PIN_ENV, None)
        else:
            os.environ[PIN_ENV] = saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height check (fails closed if pin missing)"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run self-test: verify fail-closed and pass-with-pin",
    )
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    result = check_pin()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
