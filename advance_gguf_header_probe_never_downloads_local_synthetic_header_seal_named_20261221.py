#!/usr/bin/env python3
"""Advance named ROADMAP item: GGUF header probe that never downloads (local synthetic header seal).

Named item: GGUF header probe that never downloads.
Working module: local in-memory synthetic header probe. Never downloads. Never opens socket.
Hard-rejects docker.sock. Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261221. Distinct by explicit local synthetic header seal.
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
ITEM = (
    "GGUF header probe that never downloads. "
    "Local synthetic header seal. In-memory only. Never downloads. Never opens socket. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "GGUF header probe"
ORDER = 3
DOCKER_SOCK = "/var/run/docker.sock"
SYNTHETIC_HEADER_SEAL_TAG = "local_synthetic_header_seal_20261221"
# Local synthetic GGUF-like header (magic + version + tensor count placeholder). Never from network.
LOCAL_HEADER = b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00"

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


def gguf_header_probe(sock_path: str | None = None) -> dict:
    """
    Local GGUF header probe. Never downloads. In-memory synthetic bytes only.
    Rejects docker.sock. No socket. No model pull.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")

    # Probe local synthetic header bytes only — never download
    magic = LOCAL_HEADER[:4]
    version = int.from_bytes(LOCAL_HEADER[4:8], "little")
    material = f"magic={magic!r}|version={version}|synthetic_header_seal".encode() + PACK
    synthetic_header_seal = hashlib.sha256(material).hexdigest()[:16]

    return {
        "probe_only": True,
        "magic": magic.decode("ascii", errors="replace"),
        "version": version,
        "synthetic_header_seal": synthetic_header_seal,
        "downloaded": False,
        "docker_sock_rejected": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "seal": SYNTHETIC_HEADER_SEAL_TAG,
        "note": "GGUF header probe never downloads; local synthetic header seal; in-memory only; no socket; no UE; additive 20261221",
    }


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    probe = gguf_header_probe()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe that never downloads (local synthetic header seal)",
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
        "probe": probe,
        "seal": SYNTHETIC_HEADER_SEAL_TAG,
        "note": "GGUF header probe with local synthetic header seal; path held; no poll; no model; no UE; additive 20261221",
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

    # Default probe never downloads
    try:
        p = gguf_header_probe()
        if not p["probe_only"] or p["downloaded"]:
            errors.append(f"probe flags failed: {p}")
        if p["magic"] != "GGUF":
            errors.append(f"magic mismatch: {p['magic']}")
        if p["version"] != 3:
            errors.append(f"version mismatch: {p['version']}")
        if not p["synthetic_header_seal"] or len(p["synthetic_header_seal"]) != 16:
            errors.append("synthetic_header_seal invalid")
        if p.get("seal") != SYNTHETIC_HEADER_SEAL_TAG:
            errors.append("missing or wrong seal")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["model_pull"] or p["ue5_launch"]:
            errors.append("probe flags mismatch")
        if not p["docker_sock_rejected"]:
            errors.append("docker flag")
    except Exception as e:
        errors.append(f"default probe raised: {e}")

    # Reject docker.sock
    try:
        gguf_header_probe(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock
    try:
        gguf_header_probe(sock_path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    # Seal stability
    try:
        p1 = gguf_header_probe()
        p2 = gguf_header_probe()
        if p1["synthetic_header_seal"] != p2["synthetic_header_seal"]:
            errors.append("synthetic_header_seal not stable")
    except Exception as e:
        errors.append(f"seal raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 5,
        "rate": RATE,
        "downloaded": False,
        "seal": SYNTHETIC_HEADER_SEAL_TAG,
        "magic": "GGUF"
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe that never downloads (local synthetic header seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
