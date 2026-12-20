#!/usr/bin/env python3
"""GGUF header probe that never downloads.

ROADMAP Order #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download.
Local magic + version probe from first 8 bytes only. Never opens network.
Hard-rejects URLs and docker.sock. Reads at most 16 bytes from local path or bytes.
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
ITEM = "GGUF header probe that never downloads"
SOURCE = "docs/ROADMAP.md Order #2"
ORDER = 2
MAGIC = b"GGUF"
MAX_READ = 16
FORBIDDEN = ("docker.sock", "http://", "https://", "ftp://")


def probe_header(data: bytes | None = None, path: str | None = None) -> dict:
    """Probe GGUF header. Never downloads. Rejects forbidden paths."""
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
        "never_downloads": True,
    }
    target = path or ""
    if any(f in target.lower() for f in FORBIDDEN):
        base.update({
            "ok": False,
            "reason": "forbidden path or URL rejected",
            "magic": None,
            "version": None,
        })
        return base
    blob = data
    if blob is None and path:
        try:
            with open(path, "rb") as f:
                blob = f.read(MAX_READ)
        except OSError:
            base.update({
                "ok": False,
                "reason": "local path unreadable",
                "magic": None,
                "version": None,
            })
            return base
    if not blob or len(blob) < 8:
        base.update({
            "ok": False,
            "reason": "insufficient local bytes",
            "magic": None,
            "version": None,
        })
        return base
    magic = blob[:4]
    version = int.from_bytes(blob[4:8], "little")
    if magic != MAGIC:
        base.update({
            "ok": False,
            "reason": "magic mismatch",
            "magic": magic.hex(),
            "version": version,
        })
        return base
    if version < 1 or version > 3:
        base.update({
            "ok": False,
            "reason": "version out of range",
            "magic": magic.decode("ascii", errors="replace"),
            "version": version,
        })
        return base
    base.update({
        "ok": True,
        "magic": magic.decode("ascii"),
        "version": version,
        "bytes_read": min(len(blob), MAX_READ),
        "note": "local header only; no download",
    })
    return base


def selftest() -> int:
    """Verify reject on URL/docker.sock and accept on synthetic GGUF header."""
    bad_url = probe_header(path="https://example.com/model.gguf")
    if bad_url.get("ok"):
        print("SELFTEST FAIL: expected reject on URL", file=sys.stderr)
        return 1
    print("SELFTEST PASS: rejects URL")

    bad_sock = probe_header(path="/var/run/docker.sock")
    if bad_sock.get("ok"):
        print("SELFTEST FAIL: expected reject on docker.sock", file=sys.stderr)
        return 1
    print("SELFTEST PASS: rejects docker.sock")

    good_bytes = MAGIC + (2).to_bytes(4, "little") + b"\x00" * 8
    good = probe_header(data=good_bytes)
    if not good.get("ok"):
        print("SELFTEST FAIL: expected ok on synthetic GGUF", file=sys.stderr)
        return 1
    if good.get("magic") != "GGUF" or good.get("version") != 2:
        print("SELFTEST FAIL: unexpected header parse", file=sys.stderr)
        return 1
    print("SELFTEST PASS: accepts local synthetic GGUF header")

    short = probe_header(data=b"GGUF")
    if short.get("ok"):
        print("SELFTEST FAIL: expected reject on short bytes", file=sys.stderr)
        return 1
    print("SELFTEST PASS: rejects short local bytes")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GGUF header probe that never downloads (local magic+version only)"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run self-test: reject URL/docker.sock, accept synthetic header",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Local path to probe (rejected if URL or docker.sock)",
    )
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    result = probe_header(path=args.path)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
