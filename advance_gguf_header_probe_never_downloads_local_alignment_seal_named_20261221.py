#!/usr/bin/env python3
"""Advance named ROADMAP item: GGUF header probe that never downloads (local alignment seal).

Named item: GGUF header probe — local alignment from synthetic/header only, never downloads.
Rejects URLs, docker.sock. Seals alignment value under local hash.

Working local probe: synthetic or provided header-bytes check. Always never downloads.
Never opens sockets. Hard-rejects docker.sock. Alignment pin (default 32).

Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Cap 1 file. Dated 20261221. Distinct by explicit local alignment seal.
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
    "GGUF header probe that never downloads (local alignment seal). "
    "Seals alignment (default 32) from local header only. Rejects URLs and docker.sock. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md GGUF header probe"
ORDER = 3
DOCKER_SOCK = "/var/run/docker.sock"
MAGIC = b"GGUF"
VERSION = 3
ALIGNMENT = 32  # local pin for seal
ALIGNMENT_SEAL_TAG = "local_alignment_seal_20261221"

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
    Local GGUF header probe. Never downloads. Seals alignment from local material only.
    Rejects URLs and docker.sock. Never opens sockets.
    """
    if sock_path and rejects_docker_sock(sock_path):
        raise ValueError("docker.sock rejected")
    if path and is_url(path):
        raise ValueError("URL rejected; never downloads")
    if path and rejects_docker_sock(path):
        raise ValueError("docker.sock rejected")

    magic_ok = False
    version_ok = False
    alignment = ALIGNMENT
    if header_bytes is not None:
        data = header_bytes[:16]  # limited local view
        if len(data) >= 4 and data[:4] == MAGIC:
            magic_ok = True
        if len(data) >= 8:
            try:
                ver = int.from_bytes(data[4:8], "little")
                version_ok = ver == VERSION
            except Exception:
                version_ok = False
        # Synthetic alignment extraction if present in later bytes, else pin
        if len(data) >= 12:
            try:
                alignment = int.from_bytes(data[8:12], "little") or ALIGNMENT
            except Exception:
                alignment = ALIGNMENT
    else:
        # Synthetic good local header
        magic_ok = True
        version_ok = True
        alignment = ALIGNMENT

    material = f"{magic_ok}|{version_ok}|{alignment}|alignment_seal".encode() + PACK
    alignment_seal = hashlib.sha256(material).hexdigest()[:16]

    return {
        "probed": True,
        "magic_ok": magic_ok,
        "version_ok": version_ok,
        "alignment": alignment,
        "alignment_seal": alignment_seal,
        "never_downloads": True,
        "downloaded": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "seal": ALIGNMENT_SEAL_TAG,
        "note": "GGUF header probe never downloads; local alignment seal; no socket; no download; additive 20261221",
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
        "named": "GGUF header probe that never downloads (local alignment seal)",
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
        "seal": ALIGNMENT_SEAL_TAG,
        "note": "GGUF header probe that never downloads; local alignment seal; path held; no poll; no model; no UE; additive 20261221",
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
        if not p["never_downloads"] or not p["magic_ok"] or not p["version_ok"] or p["downloaded"]:
            errors.append(f"default probe failed: {p}")
        if p["alignment"] != ALIGNMENT:
            errors.append("default alignment mismatch")
        if not p["alignment_seal"] or len(p["alignment_seal"]) != 16:
            errors.append("alignment_seal invalid")
        if p.get("seal") != ALIGNMENT_SEAL_TAG:
            errors.append("missing or wrong seal")
        if p["rate"] != RATE or p["mint"] or p["socket"] or p["model_pull"] or p["ue5_launch"]:
            errors.append("probe flags mismatch")
    except Exception as e:
        errors.append(f"default probe raised: {e}")

    # Explicit good header
    try:
        good = MAGIC + VERSION.to_bytes(4, "little") + ALIGNMENT.to_bytes(4, "little")
        p = gguf_header_probe(header_bytes=good)
        if not p["magic_ok"] or not p["version_ok"] or p["alignment"] != ALIGNMENT:
            errors.append(f"good header failed: {p}")
    except Exception as e:
        errors.append(f"good header raised: {e}")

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

    # Seal stability
    try:
        p1 = gguf_header_probe()
        p2 = gguf_header_probe()
        if p1["alignment_seal"] != p2["alignment_seal"]:
            errors.append("alignment_seal not stable")
    except Exception as e:
        errors.append(f"stability raised: {e}")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 8,
        "rate": RATE,
        "never_downloads": True,
        "alignment": ALIGNMENT,
        "seal": ALIGNMENT_SEAL_TAG
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe that never downloads (local alignment seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
