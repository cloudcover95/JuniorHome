#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

ROADMAP Order #3 i2sd userspace — 127.0.0.1:8767. No docker.sock.
Generates a local receipt for the userspace bind. Hard-rejects any path containing docker.sock.
base rate 0.05. pool held. mint false. socket false.
No model pull. No UE boot. No rate poll. Stdlib only.
Does not wrap path.py, chain_record.py, or record_block.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE_BOOT = False
RATE_POLL = False
BIND = "127.0.0.1"
PORT = 8767
ITEM = "i2sd userspace 127.0.0.1:8767"
SOURCE = "docs/ROADMAP.md Order #3"
ORDER = 3
FORBIDDEN = "docker.sock"


def make_receipt(bind: str = BIND, port: int = PORT, path: str | None = None) -> dict:
    """Create receipt. Rejects if path mentions docker.sock or bind is not local."""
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
        "bind": bind,
        "port": port,
    }
    if path and FORBIDDEN in path:
        base.update({
            "ok": False,
            "reason": "docker.sock rejected",
            "receipt": None,
        })
        return base
    if bind != BIND:
        base.update({
            "ok": False,
            "reason": "bind must be 127.0.0.1",
            "receipt": None,
        })
        return base
    if port != PORT:
        base.update({
            "ok": False,
            "reason": "port must be 8767",
            "receipt": None,
        })
        return base
    body = f"{ITEM}|{bind}:{port}|{RATE}|{POOL}".encode()
    tip = hashlib.sha256(body).hexdigest()[:16]
    base.update({
        "ok": True,
        "receipt": tip,
        "note": "userspace only; docker.sock rejected",
    })
    return base


def selftest() -> int:
    """Verify reject on docker.sock and accept on clean local bind."""
    bad = make_receipt(path="/var/run/docker.sock")
    if bad.get("ok"):
        print("SELFTEST FAIL: expected reject on docker.sock", file=sys.stderr)
        return 1
    if bad.get("reason") != "docker.sock rejected":
        print("SELFTEST FAIL: unexpected reject reason", file=sys.stderr)
        return 1
    print("SELFTEST PASS: rejects docker.sock")

    bad_bind = make_receipt(bind="0.0.0.0")
    if bad_bind.get("ok"):
        print("SELFTEST FAIL: expected reject on non-local bind", file=sys.stderr)
        return 1
    print("SELFTEST PASS: rejects non-local bind")

    good = make_receipt()
    if not good.get("ok"):
        print("SELFTEST FAIL: expected ok on 127.0.0.1:8767", file=sys.stderr)
        return 1
    if not good.get("receipt"):
        print("SELFTEST FAIL: missing receipt", file=sys.stderr)
        return 1
    print("SELFTEST PASS: accepts local 127.0.0.1:8767 receipt")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="i2sd 127.0.0.1:8767 receipt (rejects docker.sock)"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run self-test: verify reject docker.sock and accept local bind",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Optional path to check (rejected if contains docker.sock)",
    )
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    result = make_receipt(path=args.path)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
