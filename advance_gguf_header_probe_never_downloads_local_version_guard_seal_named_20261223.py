#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local version guard seal).

ROADMAP: GGUF header probe. Never downloads. Rejects docker.sock / non-local.
Probes only local synthetic or path headers. Checks magic + version.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Dated 20261223. Distinct by explicit local version guard seal.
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
BIND = "127.0.0.1"
OPT_IN = True
PROBE_ONLY = True
NEVER_DOWNLOAD = True
NO_DOCKER_SOCK = True
SEAL_TAG = "local_version_guard_seal_never_downloads_20261223"
ITEM = (
    "GGUF header probe that never downloads. Local version guard seal. "
    "Magic GGUF + version checked only. Rejects docker.sock and non-local. "
    "No model pull. No UE boot. Bind 127.0.0.1. Path held. Opt-in AntiCon. "
    "One trit pack. base rate 0.05. pool held. mint false. socket false."
)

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


TRIT_PACK = (1, 0, -1, 1, 0, -1)
PACK = pack(TRIT_PACK)

GGUF_MAGIC = b"GGUF"
MAX_VERSION = 3  # known safe versions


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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if not PROBE_ONLY or not NEVER_DOWNLOAD or not NO_DOCKER_SOCK:
        bad.append("probe")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("docker.sock")


def is_local(path: str) -> bool:
    if not path:
        return False
    p = path.lower()
    return not (p.startswith("http://") or p.startswith("https://") or p.startswith("ftp://") or "://" in p)


def probe_header(path: str | None = None, synthetic: bytes | None = None) -> dict:
    """Probe GGUF header. Never downloads. Rejects non-local / docker.sock."""
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "reason": "floor", "anticon": ac}

    if path and (reject_docker_sock(path) or not is_local(path)):
        return {
            "ok": False,
            "reason": "docker.sock or non-local rejected",
            "path": path,
            "never_download": True,
        }

    data = synthetic
    if data is None and path:
        # In real use would open local file; here we never do network.
        # Selftest uses synthetic only.
        return {"ok": False, "reason": "no local open in this seal; use synthetic", "path": path}

    if not data or len(data) < 8:
        return {"ok": False, "reason": "short header", "never_download": True}

    magic = data[:4]
    if magic != GGUF_MAGIC:
        return {"ok": False, "reason": "bad magic", "magic": magic.hex(), "never_download": True}

    # version is uint32 little-endian at offset 4
    version = int.from_bytes(data[4:8], "little")
    if version < 1 or version > MAX_VERSION:
        return {"ok": False, "reason": "version guard", "version": version, "never_download": True}

    tip_material = f"{SEAL_TAG}|{RATE}|v={version}".encode() + PACK
    tip = hashlib.sha256(tip_material).hexdigest()[:16]
    return {
        "ok": True,
        "magic": magic.decode("ascii"),
        "version": version,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": False,
        "never_download": True,
        "seal": SEAL_TAG,
        "tip": tip,
        "note": "GGUF header probe never downloads; local version guard seal; additive 20261223",
    }


def advance() -> dict:
    ac = anticon()
    # synthetic valid header: GGUF + version 2
    synth = GGUF_MAGIC + (2).to_bytes(4, "little") + b"\x00" * 8
    probe = probe_header(synthetic=synth)
    return {
        "ok": ac["ok"] and probe["ok"],
        "item": ITEM,
        "named": "GGUF header probe that never downloads (local version guard seal)",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": False,
        "model_pull": MODEL_PULL,
        "never_download": True,
        "probe": probe,
        "note": "GGUF header probe; never downloads; local version guard seal; path held; additive 20261223",
    }


def selftest() -> int:
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    if RATE != 0.05 or POOL != "held" or MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags wrong")

    # Reject docker.sock
    bad = probe_header(path="/var/run/docker.sock")
    if bad.get("ok") or "docker" not in str(bad.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad}")

    # Reject URL
    bad_url = probe_header(path="https://example.com/model.gguf")
    if bad_url.get("ok") or "non-local" not in str(bad_url.get("reason", "")):
        errors.append(f"URL not rejected: {bad_url}")

    # Valid synthetic
    synth = GGUF_MAGIC + (2).to_bytes(4, "little") + b"\x00" * 16
    good = probe_header(synthetic=synth)
    if not good.get("ok") or good.get("version") != 2 or good.get("seal") != SEAL_TAG:
        errors.append(f"valid probe failed: {good}")

    # Bad magic
    bad_magic = b"XXXX" + (1).to_bytes(4, "little")
    bm = probe_header(synthetic=bad_magic)
    if bm.get("ok"):
        errors.append("bad magic accepted")

    # Version guard (too high)
    high = GGUF_MAGIC + (99).to_bytes(4, "little")
    hv = probe_header(synthetic=high)
    if hv.get("ok") or "version" not in str(hv.get("reason", "")):
        errors.append(f"high version not guarded: {hv}")

    # Advance
    adv = advance()
    if not adv["ok"] or not adv["probe"]["tip"] or adv["never_download"] is not True:
        errors.append("advance failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "seal": SEAL_TAG,
        "version": good["version"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe never downloads (local version guard seal)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
