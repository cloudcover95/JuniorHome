#!/usr/bin/env python3
"""Advance named ROADMAP item: i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local port seal).

Named item: Order #3 i2sd userspace — 127.0.0.1:8767. No docker.sock.
Working local receipt: seals the loopback bind + port under a local hash.
Never opens a socket. Hard-rejects docker.sock. Never downloads. Never boots UE.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261220. Distinct by explicit local port seal.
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
PROBE_ONLY = True
BIND = "127.0.0.1"
PORT = 8767
ITEM = (
    "ROADMAP Order #3 i2sd userspace 127.0.0.1:8767. No docker.sock. "
    "Local port seal (bind+port). Never opens socket. Hard-rejects docker.sock. "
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
    if PORT != 8767:
        bad.append("port")
    if "docker.sock" in str(os.getcwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def rejects_docker_sock(path: str | None) -> bool:
    if not path:
        return False
    raw = str(path).lower()
    return "docker.sock" in raw


def local_port_seal(bind: str | None = None, port: int | None = None) -> dict:
    """Compute a local port seal for 127.0.0.1:8767.
    Never opens socket. Never downloads. Hard-rejects docker.sock.
    """
    result = {
        "seal": None,
        "sealed": False,
        "rejected": None,
        "downloaded": False,
        "socket_opened": False,
        "bind": BIND,
        "port": PORT,
        "note": "local port seal only; loopback receipt; no socket; no network",
    }
    if bind is None:
        bind = BIND
    if port is None:
        port = PORT
    if rejects_docker_sock(bind) or rejects_docker_sock(str(port)):
        result["rejected"] = "docker_sock_rejected"
        return result
    if bind != "127.0.0.1" or port != 8767:
        result["rejected"] = "bind_or_port_rejected"
        return result
    facts = f"{bind}:{port}|port_seal|rate={RATE}|pool={POOL}|probe_only"
    h = hashlib.sha256(facts.encode()).hexdigest()[:8]
    trits = []
    for c in h[:3]:
        v = int(c, 16) % 3 - 1
        trits.append(v)
    result["seal"] = trits
    result["sealed"] = True
    result["pack"] = pack(trits).hex()
    result["hash"] = h
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    seal = local_port_seal()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local port seal)",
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
        "probe_only": PROBE_ONLY,
        "bind": BIND,
        "port": PORT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "port_seal": seal,
        "note": "i2sd userspace receipt; local port seal; path held; no poll; no model; no UE; additive 20261220",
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
    # Normal port seal
    r = local_port_seal()
    if not r["sealed"] or r["seal"] is None or r["downloaded"] or r["socket_opened"] or len(r["seal"]) != 3:
        errors.append(f"normal port seal failed: {r}")
    if r["bind"] != BIND or r["port"] != PORT:
        errors.append("bind/port mismatch")
    # docker.sock reject
    r = local_port_seal(bind="/var/run/docker.sock")
    if r["sealed"] or r["rejected"] != "docker_sock_rejected":
        errors.append(f"docker.sock reject failed: {r}")
    # wrong bind/port reject
    r = local_port_seal(bind="0.0.0.0", port=80)
    if r["sealed"] or r["rejected"] != "bind_or_port_rejected":
        errors.append(f"wrong bind reject failed: {r}")
    # Deterministic
    r1 = local_port_seal()
    r2 = local_port_seal()
    if r1["seal"] != r2["seal"] or r1.get("pack") != r2.get("pack") or r1.get("hash") != r2.get("hash"):
        errors.append("not deterministic")
    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if out["bind"] != BIND or out["port"] != PORT:
        errors.append("advance bind/port mismatch")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 9,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "bind": BIND,
        "port": PORT,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock (local port seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
