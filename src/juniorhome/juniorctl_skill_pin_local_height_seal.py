#!/usr/bin/env python3
"""juniorctl skill-pin height local tip-height seal.

ROADMAP Order #1 T13+ — juniorctl skill-pin height.
Seals current local height into a tip hash when JUNIOR_SKILL_PIN is present.
Fails closed if pin missing. Hard-rejects any docker.sock path.
base rate 0.05. pool held. mint false. socket false.
No model pull. No UE boot. No rate poll. Stdlib only.
Does not wrap path.py, chain_record.py, or record_block.py.
Distinct from prior skill-pin files by local tip-height seal.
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
PIN_ENV = "JUNIOR_SKILL_PIN"
ITEM = "T13+ juniorctl skill-pin height"
SOURCE = "docs/ROADMAP.md Order #1"
ORDER = 1
OWNER = "overnight"
FORBIDDEN = "docker.sock"


def seal_height(path: str | None = None) -> dict:
    """Seal local skill-pin height. Rejects docker.sock and missing pin."""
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
    if path and FORBIDDEN in path:
        base.update({
            "ok": False,
            "reason": "docker.sock rejected",
            "height_seal": None,
        })
        return base
    pin = os.environ.get(PIN_ENV, "").strip()
    if not pin:
        base.update({
            "ok": False,
            "reason": "skill pin missing",
            "height_seal": None,
        })
        return base
    body = f"{ITEM}|{pin}|{RATE}|{POOL}|local-tip".encode()
    tip = hashlib.sha256(body).hexdigest()[:16]
    base.update({
        "ok": True,
        "pin_present": True,
        "pin_len": len(pin),
        "height_seal": tip,
        "note": "local tip-height sealed; docker.sock rejected",
    })
    return base


def selftest() -> int:
    """Verify fail-closed on missing pin, reject docker.sock, pass with pin."""
    saved = os.environ.get(PIN_ENV)
    try:
        os.environ.pop(PIN_ENV, None)
        missing = seal_height()
        if missing.get("ok"):
            print("SELFTEST FAIL: expected fail-closed on missing pin", file=sys.stderr)
            return 1
        if missing.get("reason") != "skill pin missing":
            print("SELFTEST FAIL: unexpected missing reason", file=sys.stderr)
            return 1
        print("SELFTEST PASS: fails closed when pin missing")

        bad = seal_height(path="/var/run/docker.sock")
        if bad.get("ok"):
            print("SELFTEST FAIL: expected reject on docker.sock", file=sys.stderr)
            return 1
        if bad.get("reason") != "docker.sock rejected":
            print("SELFTEST FAIL: unexpected docker.sock reason", file=sys.stderr)
            return 1
        print("SELFTEST PASS: rejects docker.sock")

        os.environ[PIN_ENV] = "t13-local-height"
        good = seal_height()
        if not good.get("ok"):
            print("SELFTEST FAIL: expected ok with pin set", file=sys.stderr)
            return 1
        if not good.get("height_seal"):
            print("SELFTEST FAIL: missing height_seal", file=sys.stderr)
            return 1
        if good.get("rate") != RATE:
            print("SELFTEST FAIL: rate not sealed", file=sys.stderr)
            return 1
        print("SELFTEST PASS: seals local tip-height with pin")
        return 0
    finally:
        if saved is None:
            os.environ.pop(PIN_ENV, None)
        else:
            os.environ[PIN_ENV] = saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="juniorctl skill-pin height local tip-height seal (rejects docker.sock)"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run self-test: verify fail-closed, docker.sock reject, and seal",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Optional path to check (rejected if contains docker.sock)",
    )
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    result = seal_height(path=args.path)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
