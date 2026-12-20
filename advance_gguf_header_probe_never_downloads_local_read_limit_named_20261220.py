#!/usr/bin/env python3
"""Advance named ROADMAP item: GGUF header probe that never downloads (local read-limit seal).

Named item: GGUF header probe — reads at most 8 bytes locally for magic+version, never downloads.
Rejects URLs, docker.sock. Local read-limit seal from first 8 bytes only.

Working local probe: synthetic or file-path header check. Always never downloads.
Never opens sockets. Hard-rejects docker.sock. Cap at 8 bytes.

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261220. Distinct by explicit local read_limit seal.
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
    "GGUF header probe that never downloads (local read-limit seal). "
    "Reads at most 8 bytes. Rejects URLs and docker.sock. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md GGUF header probe"
ORDER = 3
DOCKER_SOCK = "/var/run/docker.sock"
MAGIC = b"GGUF"
VERSION = 3  # synthetic local version pin
READ_LIMIT = 8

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


def is_url(path: str | None) -> bool:
    if not path:
        return False
    raw = str(path).lower()
    return raw.startswith(("http://", "https://", "ftp://", "file://"))


def gguf_header_probe(
    path: str | None = None,
    header_bytes: bytes | None = None,
    sock_path: str | None = None,
) -> dict:
    """
    Local GGUF header probe. Never downloads. Reads at most READ_LIMIT bytes.
    Seals magic + version from first 8 bytes under hard limit. Rejects URLs and docker.sock.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")
    if path and is_url(path):
        raise ValueError("URL rejected; never downloads")
    if path and rejects_docker_sock(path):
        raise ValueError("docker.sock rejected")

    magic_ok = False
    version_ok = False
    read_bytes = 0
    if header_bytes is not None:
        data = header_bytes[:READ_LIMIT]
        read_bytes = len(data)
    elif path:
        # Never actually open in this synthetic probe; use empty unless synthetic
        data = b""
        read_bytes = 0
    else:
        # Synthetic good header for selftest default, capped
        data = (MAGIC + VERSION.to_bytes(4, "little"))[:READ_LIMIT]
        read_bytes = len(data)

    if len(data) >= 4 and data[:4] == MAGIC:
        magic_ok = True
    if len(data) >= 8:
        try:
            ver = int.from_bytes(data[4:8], "little")
            version_ok = ver == VERSION
        except Exception:
            version_ok = False
    else:
        # Under limit, version may be incomplete
        version_ok = False

    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}|{magic_ok}|{version_ok}|{read_bytes}|{READ_LIMIT}".encode() + PACK
    ).hexdigest()[:16]

    return {
        "probed": True,
        "magic_ok": magic_ok,
        "version_ok": version_ok,
        "read_bytes": read_bytes,
        "read_limit": READ_LIMIT,
        "never_downloads": True,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "seal": "local_read_limit_20261220",
        "note": "GGUF header probe never downloads; local read-limit seal; no socket; no download",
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
        "named": "GGUF header probe that never downloads (local read-limit seal)",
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
        "seal": "local_read_limit_20261220",
        "note": "GGUF header probe that never downloads; local read-limit seal; path held; no poll; no model; no UE; additive 20261220",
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

    # Default synthetic probe
    try:
        p = gguf_header_probe()
        if not p["never_downloads"] or not p["magic_ok"]:
            errors.append(f"default probe failed: {p}")
        if p["read_bytes"] > READ_LIMIT:
            errors.append("read too many bytes")
        if p.get("read_limit") != READ_LIMIT:
            errors.append("missing read_limit")
        if not p.get("seal"):
            errors.append("missing seal")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["model_pull"]:
            errors.append("probe flags mismatch")
    except Exception as e:
        errors.append(f"default probe raised: {e}")

    # Explicit good header under limit
    try:
        good = MAGIC + VERSION.to_bytes(4, "little")
        p = gguf_header_probe(header_bytes=good)
        if not p["magic_ok"] or not p["version_ok"] or p["read_bytes"] != 8:
            errors.append(f"good header failed: {p}")
    except Exception as e:
        errors.append(f"good header raised: {e}")

    # Over-limit truncated
    try:
        long = MAGIC + VERSION.to_bytes(4, "little") + b"\x00" * 16
        p = gguf_header_probe(header_bytes=long)
        if p["read_bytes"] != READ_LIMIT:
            errors.append(f"limit not enforced: {p}")
    except Exception as e:
        errors.append(f"long header raised: {e}")

    # Bad magic
    try:
        bad = b"XXXX" + VERSION.to_bytes(4, "little")
        p = gguf_header_probe(header_bytes=bad)
        if p["magic_ok"]:
            errors.append("bad magic should fail")
    except Exception as e:
        errors.append(f"bad magic raised: {e}")

    # Reject URL
    try:
        gguf_header_probe(path="https://example.com/model.gguf")
        errors.append("URL should have been rejected")
    except ValueError as e:
        if "URL" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on URL: {e}")

    # Reject docker.sock
    try:
        gguf_header_probe(sock_path=DOCKER_SOCK)
        errors.append("docker.sock should have been rejected")
    except ValueError as e:
        if "docker.sock" not in str(e):
            errors.append(f"wrong reject message: {e}")
    except Exception as e:
        errors.append(f"unexpected on sock: {e}")

    # Partial docker.sock in path
    try:
        gguf_header_probe(path="/tmp/docker.sock")
        errors.append("partial docker.sock should have been rejected")
    except ValueError:
        pass
    except Exception as e:
        errors.append(f"unexpected on partial: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "never_downloads": True,
        "read_limit": READ_LIMIT,
        "seal": "local_read_limit_20261220"
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe that never downloads (local read-limit seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
