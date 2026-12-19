#!/usr/bin/env python3
"""Advance named ROADMAP item: i2sd 127.0.0.1:8767 receipt that rejects docker.sock.

Named item: Order #3 **i2sd userspace** — 127.0.0.1:8767. No docker.sock.
Working receipt module: binds intent to 127.0.0.1:8767, hard-rejects docker.sock.
Never opens a real socket. Never downloads. Never boots UE.

Uses the existing path: opt-in, AntiCon, one trit pack, base rate 0.05,
pool held, mint false, socket false. No model pull. No rate set by poll.
No UE boot. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Additive only. Cap 1 file. Dated 20261218. Distinct local tip seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
BIND = "127.0.0.1"
PORT = 8767
ITEM = (
    "ROADMAP Order #3 i2sd userspace — 127.0.0.1:8767 receipt that rejects docker.sock. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #3 i2sd userspace"
ORDER = 3
DOCKER_SOCK = "/var/run/docker.sock"

_ENC = {0: 0, 1: 1, -1: 2}


def pack(trits) -> bytes:
    acc = bits = 0
    out = bytearray()
    for t in trits:
        if t not in _ENC:
            raise ValueError("trit must be -1, 0 or 1")
        acc = (acc << 2) | _ENC[t]
        bits += 2
        if bits == 8:
            out.append(acc)
            acc = bits = 0
    if bits:
        out.append(acc << (8 - bits))
    return bytes(out)


PACK = pack(TRIT_PACK)


def anticon() -> dict:
    bad = []
    if not OPT_IN:
        bad.append("opt_in")
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if RATE_POLL:
        bad.append("rate_poll")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(os.getcwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def rejects_docker_sock(path: str | None) -> bool:
    """Hard reject any path that is or contains docker.sock."""
    if not path:
        return False
    raw = str(path).lower()
    if "docker.sock" in raw:
        return True
    try:
        norm = os.path.normpath(path)
        if "docker.sock" in norm.lower():
            return True
    except Exception:
        pass
    return False


def i2sd_receipt(
    bind: str | None = None,
    port: int | None = None,
    sock_path: str | None = None,
    extra_path: str | None = None,
) -> dict:
    """
    Produce a receipt for i2sd userspace intent.
    Always 127.0.0.1:8767. Never opens a socket. Rejects docker.sock.
    Local tip seal only.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")
    if extra_path and rejects_docker_sock(extra_path):
        raise ValueError("docker.sock rejected")

    b = bind if bind is not None else BIND
    p = port if port is not None else PORT
    if b != "127.0.0.1" or p != 8767:
        raise ValueError("only 127.0.0.1:8767 allowed")

    # No real socket, no network, no download.
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{b}:{p}|local_seal_20261218".encode() + PACK
    ).hexdigest()[:16]
    return {
        "receipt": True,
        "bind": b,
        "port": p,
        "socket_opened": False,
        "docker_sock_rejected": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "tip": tip,
        "seal": "local_20261218",
        "note": "userspace receipt only; no socket opened; docker.sock rejected; additive 20261218",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|local".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    # Default receipt (no sock)
    receipt = i2sd_receipt()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt rejects docker.sock",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "receipt": receipt,
        "note": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock; path held; no poll; no model; no UE; additive 20261218; local seal",
    }


def selftest() -> int:
    """Run checks. Exit 0 on pass."""
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac['reject']}")
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT is not False or SOCKET is not False or MODEL_PULL is not False or UE5_LAUNCH is not False:
        errors.append("flags not false")

    # Good receipt
    try:
        r = i2sd_receipt()
        if not r["receipt"] or r["bind"] != "127.0.0.1" or r["port"] != 8767 or r["socket_opened"] or r["socket"]:
            errors.append(f"good receipt failed: {r}")
        if "tip" not in r or not isinstance(r["tip"], str):
            errors.append("missing tip in receipt")
        if r.get("seal") != "local_20261218":
            errors.append("missing local seal")
    except Exception as e:
        errors.append(f"good receipt raised: {e}")

    # Reject docker.sock as sock_path
    try:
        i2sd_receipt(sock_path=DOCKER_SOCK)
        errors.append("docker.sock sock_path should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Reject docker.sock as extra_path
    try:
        i2sd_receipt(extra_path="/var/run/docker.sock")
        errors.append("docker.sock extra_path should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message on extra: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on extra: {e}")

    # Reject other binds
    try:
        i2sd_receipt(bind="0.0.0.0")
        errors.append("bad bind should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on bad bind: {e}")

    try:
        i2sd_receipt(port=8765)
        errors.append("bad port should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on bad port: {e}")

    # Partial match still rejects
    try:
        i2sd_receipt(sock_path="/tmp/docker.sock.backup")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 9, "rate": RATE, "socket_opened": False, "seal": "local_20261218"}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
