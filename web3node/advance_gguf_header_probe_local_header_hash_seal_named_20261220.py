#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local header-hash seal).

ROADMAP Order (do not skip) #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download.
Local header hash from first 8 bytes only. Never downloads. Rejects URLs and docker.sock.
Rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261220. Cap 1 file. Distinct from prior GGUF probes by local header-hash seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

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
FROM_AUTOMATIONS = True
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP Order (do not skip) #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download. "
    "Local header-hash seal. Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #2 GGUF"
ORDER = 2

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
    if not PROBE_ONLY:
        bad.append("probe_only")
    if not FROM_AUTOMATIONS:
        bad.append("from_automations")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def probe_gguf_header(path: str | None = None) -> dict:
    """Probe GGUF header locally. Never downloads. Reads at most 8 bytes."""
    result = {
        "magic": None,
        "version": None,
        "header_hash": None,
        "probed": False,
        "rejected": None,
        "downloaded": False,
        "note": "local header-hash only; never downloads; max 8 bytes",
    }
    if not path:
        result["rejected"] = "no_path"
        return result
    p = Path(path)
    if "docker.sock" in str(p).lower() or "http" in str(p).lower() or "://" in str(p):
        result["rejected"] = "docker.sock_or_url_rejected"
        return result
    if not p.is_file():
        result["rejected"] = "not_file"
        return result
    try:
        with open(p, "rb") as f:
            header = f.read(8)
        if len(header) < 8:
            result["rejected"] = "short_header"
            return result
        magic = header[:4]
        version = int.from_bytes(header[4:8], "little")
        h = hashlib.sha256(header).hexdigest()[:8]
        result["magic"] = magic.decode("ascii", errors="replace")
        result["version"] = version
        result["header_hash"] = h
        result["probed"] = True
        # Map hash to trits
        trits = []
        for c in h[:3]:
            v = int(c, 16) % 3 - 1
            trits.append(v)
        result["pack"] = pack(trits).hex()
    except Exception as e:
        result["rejected"] = f"read_error:{e}"
    return result


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    # Probe with no path or env if present, but never download
    gguf = os.environ.get("JUNIOR_GGUF")
    probe = probe_gguf_header(gguf) if gguf else {"probed": False, "rejected": "no_JUNIOR_GGUF", "downloaded": False}
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe local header-hash seal",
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
        "from_automations": FROM_AUTOMATIONS,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "gguf_probe": probe,
        "note": "GGUF header probe never downloads; local header-hash seal; path held; no poll; no model; no UE; additive 20261220",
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
    if not PROBE_ONLY or not FROM_AUTOMATIONS:
        errors.append("probe flags not true")
    # Reject docker.sock / URL
    r = probe_gguf_header(path="/var/run/docker.sock")
    if r["probed"] or "rejected" not in r or "docker" not in r["rejected"]:
        errors.append(f"docker.sock reject failed: {r}")
    r = probe_gguf_header(path="https://example.com/model.gguf")
    if r["probed"] or "url" not in r.get("rejected", ""):
        errors.append(f"url reject failed: {r}")
    # No path
    r = probe_gguf_header()
    if r["probed"] or r["rejected"] != "no_path":
        errors.append(f"no_path failed: {r}")
    # Deterministic on missing
    r1 = probe_gguf_header()
    r2 = probe_gguf_header()
    if r1 != r2:
        errors.append("not deterministic")
    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 8, "rate": RATE, "socket": False, "mint": False, "probe_only": True}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe local header-hash seal")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
