#!/usr/bin/env python3
"""Advance core web3node function: local trit seal.

Core web3node function: pack a fixed trit vector and produce a local-only
seal over bind+port+rate+pool. Never opens sockets. Hard-rejects docker.sock.
Never downloads. Never boots UE. Never pulls models.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261218. Default surface FrameForge2D.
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
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
OPT_IN = True
ANTICON = True
BIND = "127.0.0.1"
PORT = 8767
DOCKER_SOCK = "/var/run/docker.sock"
DEFAULT_SURFACE = "FrameForge2D"
ITEM = (
    "core web3node local trit seal for 127.0.0.1:8767. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "web3node core local trit seal"

_ENC = {0: 0, 1: 1, -1: 2}
_DEC = {0: 0, 1: 1, 2: -1}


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


def unpack(data: bytes, n: int) -> tuple:
    """Recover first n trits from packed bytes."""
    if n < 0:
        raise ValueError("n must be non-negative")
    out = []
    for b in data:
        for shift in (6, 4, 2, 0):
            if len(out) >= n:
                return tuple(out)
            code = (b >> shift) & 0x3
            if code not in _DEC:
                raise ValueError("invalid trit encoding")
            out.append(_DEC[code])
    if len(out) < n:
        raise ValueError("insufficient packed data")
    return tuple(out)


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


def core_local_trit_seal(
    bind: str | None = None,
    port: int | None = None,
    trits=None,
    sock_path: str | None = None,
) -> dict:
    """
    Core web3node function: pack trits and seal locally.
    Never opens a socket. Rejects docker.sock.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    if bind is None:
        bind = BIND
    if port is None:
        port = PORT
    if trits is None:
        trits = TRIT_PACK

    if bind != "127.0.0.1":
        raise ValueError("bind must be 127.0.0.1")

    packed = pack(trits)
    recovered = unpack(packed, len(trits))
    if recovered != tuple(trits):
        raise ValueError("round-trip pack/unpack failed")

    material = f"web3node|seal|{bind}|{port}|{RATE}|{POOL}".encode() + packed
    seal = hashlib.sha256(material).hexdigest()[:24]
    tip = hashlib.sha256(seal.encode() + PACK).hexdigest()[:16]

    return {
        "bind": bind,
        "port": port,
        "trits": list(trits),
        "packed_hex": packed.hex(),
        "seal": seal,
        "tip": tip,
        "socket_opened": False,
        "docker_sock_rejected": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "default_surface": DEFAULT_SURFACE,
        "note": "core local trit seal; no socket; no download; no UE",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    receipt = core_local_trit_seal()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "web3node core local trit seal",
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
        "note": "core web3node local trit seal; path held; no poll; no model; no UE; additive 20261218",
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

    # Reject docker.sock
    try:
        core_local_trit_seal(sock_path=DOCKER_SOCK)
        errors.append("docker.sock sock_path should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected exception on sock: {e}")

    # Valid local seal + round-trip
    try:
        r1 = core_local_trit_seal()
        if r1["socket_opened"] is not False:
            errors.append("socket must stay closed")
        if r1["bind"] != "127.0.0.1" or r1["port"] != 8767:
            errors.append("bind/port wrong")
        if r1["trits"] != list(TRIT_PACK):
            errors.append("trits mismatch")
        if not r1["seal"] or len(r1["seal"]) != 24:
            errors.append("seal invalid")
        if r1["rate"] != RATE or r1["mint"] or r1["socket"]:
            errors.append("flags mismatch")
        if not r1["docker_sock_rejected"]:
            errors.append("docker flag")
        if r1["default_surface"] != DEFAULT_SURFACE:
            errors.append("default surface wrong")
        # Round-trip check
        packed = bytes.fromhex(r1["packed_hex"])
        recovered = unpack(packed, len(TRIT_PACK))
        if recovered != TRIT_PACK:
            errors.append("pack/unpack round-trip failed")
    except Exception as e:
        errors.append(f"valid seal raised: {e}")

    # Custom trit vector
    try:
        custom = (0, 1, -1, 0)
        r2 = core_local_trit_seal(trits=custom)
        if r2["trits"] != list(custom):
            errors.append("custom trits not honored")
        if r2["seal"] == r1["seal"]:
            errors.append("custom seal should differ from default")
    except Exception as e:
        errors.append(f"custom trits raised: {e}")

    # Bad bind
    try:
        core_local_trit_seal(bind="0.0.0.0")
        errors.append("bad bind should have been rejected")
    except ValueError as e:
        if "bind" not in str(e):
            errors.append(f"wrong bind reject: {e}")
    except Exception as e:
        errors.append(f"unexpected on bad bind: {e}")

    # Invalid trit
    try:
        core_local_trit_seal(trits=(1, 2, 0))
        errors.append("invalid trit should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on invalid trit: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 6, "rate": RATE, "socket_opened": False}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="web3node core local trit seal")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
