#!/usr/bin/env python3
"""Asahi MLX probe that never downloads or imports MLX.

ROADMAP Order #4 Asahi MLX — probe only from automations.
Local platform / sys check. Hard-rejects docker.sock and any URL.
Never opens network, never imports mlx, never boots UE.
base rate 0.05. pool held. mint false. socket false.
No model pull. No UE boot. No rate poll. Stdlib only.
Does not wrap path.py, chain_record.py, or record_block.py.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE_BOOT = False
RATE_POLL = False
ITEM = "Asahi MLX probe"
SOURCE = "docs/ROADMAP.md Order #4"
ORDER = 4
FORBIDDEN = ("docker.sock", "http://", "https://")
SEAL = "20261229_1513"


def probe(path: str | None = None) -> dict:
    """Local Asahi MLX probe. Never downloads. Rejects forbidden paths."""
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
        "seal": SEAL,
        "never_downloads": True,
        "never_imports_mlx": True,
    }
    target = path or ""
    if any(f in target.lower() for f in FORBIDDEN):
        base.update({
            "ok": False,
            "reason": "forbidden path or URL rejected",
            "platform": None,
        })
        return base
    # Local platform probe only; never import mlx
    machine = platform.machine()
    system = platform.system()
    base.update({
        "ok": True,
        "platform": f"{system}/{machine}",
        "note": "local platform seal only; mlx not imported",
        "mlx_imported": False,
    })
    return base


def selftest() -> int:
    """Verify reject on docker.sock/URL and accept local platform probe."""
    bad_sock = probe(path="/var/run/docker.sock")
    if bad_sock.get("ok"):
        print("SELFTEST FAIL: expected reject on docker.sock", file=sys.stderr)
        return 1
    print("SELFTEST PASS: rejects docker.sock")

    bad_url = probe(path="https://example.com/mlx")
    if bad_url.get("ok"):
        print("SELFTEST FAIL: expected reject on URL", file=sys.stderr)
        return 1
    print("SELFTEST PASS: rejects URL")

    good = probe()
    if not good.get("ok"):
        print("SELFTEST FAIL: expected ok on local probe", file=sys.stderr)
        return 1
    if good.get("mlx_imported"):
        print("SELFTEST FAIL: mlx must not be imported", file=sys.stderr)
        return 1
    if not good.get("platform"):
        print("SELFTEST FAIL: missing platform", file=sys.stderr)
        return 1
    if good.get("seal") != SEAL:
        print("SELFTEST FAIL: seal mismatch", file=sys.stderr)
        return 1
    print("SELFTEST PASS: accepts local platform probe without importing mlx")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Asahi MLX probe (local platform only, never downloads)"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run self-test: reject docker.sock/URL, accept local probe",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Optional path to check (rejected if docker.sock or URL)",
    )
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    result = probe(path=args.path)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
