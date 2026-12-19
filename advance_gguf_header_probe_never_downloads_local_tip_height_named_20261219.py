#!/usr/bin/env python3
"""Advance named ROADMAP item: GGUF header probe that never downloads (local tip height).

Named item: Order #2 **GGUF** — operator sets JUNIOR_GGUF. Bots do not download.
Working local header probe: magic + version (1-3) + tensor_count + metadata_kv_count
plus a local tip_height seal computed from the header bytes only.
Never downloads. Rejects URLs and docker.sock. Reads at most 24 bytes of local file.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
Dated 20261219. Cap 1 file. Probe only. No model pull. No UE boot.
Distinct from prior GGUF probes by explicit tip_height seal field derived from header.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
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
BIND = "127.0.0.1"
ITEM = (
    "ROADMAP Order #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download. "
    "Header probe (magic+version+tensor_count+metadata_kv_count) with local tip height seal. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #2 GGUF"
ORDER = 2
GGUF_MAGIC = b"GGUF"
VALID_VERSIONS = {1, 2, 3}
TIP_HEIGHT = 19  # local synthetic tip height for 20261219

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
    if "docker.sock" in str(Path.cwd()).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def tip_height_from_header(header: bytes) -> str:
    material = header + f"|{TIP_HEIGHT}".encode() + PACK
    return hashlib.sha256(material).hexdigest()[:16]


def probe_gguf_header(path: str | None = None) -> dict:
    """Read local GGUF header only and compute tip height seal. Never downloads."""
    if path is None:
        path = os.environ.get("JUNIOR_GGUF", "")
    result = {
        "path": path or None,
        "exists": False,
        "magic_ok": False,
        "magic": None,
        "version": None,
        "version_ok": False,
        "tensor_count": None,
        "metadata_kv_count": None,
        "metadata_ok": False,
        "tip_height": TIP_HEIGHT,
        "tip_seal": None,
        "downloaded": False,
        "rejected": None,
        "note": "header probe only (magic+version+tensor+metadata) + local tip height seal; no network; no download; max 24 bytes",
    }
    if not path:
        result["rejected"] = "no_path"
        return result
    raw = str(path).lower()
    if raw.startswith(("http://", "https://", "ftp://")) or "://" in raw:
        result["rejected"] = "url_forbidden_no_download"
        return result
    if "docker.sock" in raw:
        result["rejected"] = "docker.sock_rejected"
        return result
    p = Path(path)
    path_str = str(p).lower()
    if "docker.sock" in path_str:
        result["rejected"] = "docker.sock_rejected"
        return result
    if not p.is_file():
        result["rejected"] = "not_file"
        return result
    result["exists"] = True
    try:
        with p.open("rb") as f:
            header = f.read(24)  # magic(4) + version(4) + tensor_count(8) + metadata_kv_count(8)
            if len(header) < 4:
                result["rejected"] = "short_header"
                return result
            magic = header[:4]
            result["magic"] = magic.decode("ascii", errors="replace")
            result["magic_ok"] = magic == GGUF_MAGIC
            if len(header) >= 8 and result["magic_ok"]:
                version = int.from_bytes(header[4:8], "little")
                result["version"] = version
                result["version_ok"] = version in VALID_VERSIONS
            if len(header) >= 16 and result["magic_ok"] and result.get("version_ok"):
                result["tensor_count"] = int.from_bytes(header[8:16], "little")
            if len(header) >= 24 and result["magic_ok"] and result.get("version_ok"):
                meta = int.from_bytes(header[16:24], "little")
                result["metadata_kv_count"] = meta
                result["metadata_ok"] = meta >= 0
            if result["magic_ok"] and result.get("version_ok") and len(header) >= 24:
                result["tip_seal"] = tip_height_from_header(header)
            if result["magic_ok"] and not result["version_ok"]:
                result["rejected"] = "version_out_of_range"
            elif result["magic_ok"] and result.get("version_ok") and result.get("metadata_kv_count") is not None and not result["metadata_ok"]:
                result["rejected"] = "metadata_invalid"
    except OSError as e:
        result["rejected"] = f"os_error:{e}"
    return result


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    header = probe_gguf_header()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "GGUF header probe never downloads (local tip height)",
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
        "header_probe": header,
        "note": "GGUF header probe that never downloads with local tip height seal; operator sets JUNIOR_GGUF; path held; no poll; no model; no UE; additive 20261219",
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
    # Nonexistent
    r = probe_gguf_header("/tmp/nonexistent_gguf_tip.gguf")
    if r["exists"] or r["downloaded"] or r["rejected"] != "not_file" or r["tip_seal"] is not None:
        errors.append("nonexistent probe failed")
    # URL reject
    r = probe_gguf_header("https://example.com/model.gguf")
    if r["downloaded"] or r["rejected"] != "url_forbidden_no_download":
        errors.append("url reject failed")
    # docker.sock reject
    r = probe_gguf_header("/var/run/docker.sock")
    if "docker.sock" not in str(r.get("rejected", "")):
        errors.append("docker.sock reject failed")
    # Fake header valid
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        # magic + version=3 + tensor_count=42 + metadata_kv_count=7
        header_bytes = (
            GGUF_MAGIC
            + (3).to_bytes(4, "little")
            + (42).to_bytes(8, "little")
            + (7).to_bytes(8, "little")
        )
        tf.write(header_bytes)
        fake = tf.name
    try:
        r = probe_gguf_header(fake)
        if (
            not r["exists"]
            or not r["magic_ok"]
            or r["version"] != 3
            or not r["version_ok"]
            or r["tensor_count"] != 42
            or r["metadata_kv_count"] != 7
            or not r["metadata_ok"]
            or r["downloaded"]
            or r["tip_height"] != TIP_HEIGHT
            or not r["tip_seal"]
            or len(r["tip_seal"]) != 16
        ):
            errors.append(f"fake valid header probe failed: {r}")
        # Seal stability on same header
        seal1 = tip_height_from_header(header_bytes)
        seal2 = tip_height_from_header(header_bytes)
        if seal1 != seal2 or seal1 != r["tip_seal"]:
            errors.append("tip_seal not stable or mismatch")
    finally:
        Path(fake).unlink(missing_ok=True)
    # Fake header invalid version
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(
            GGUF_MAGIC
            + (4).to_bytes(4, "little")
            + (1).to_bytes(8, "little")
            + (1).to_bytes(8, "little")
        )
        bad = tf.name
    try:
        r = probe_gguf_header(bad)
        if r["version"] != 4 or r["version_ok"] or r["rejected"] != "version_out_of_range" or r["downloaded"] or r["tip_seal"]:
            errors.append(f"invalid version probe failed: {r}")
    finally:
        Path(bad).unlink(missing_ok=True)
    # No path
    r = probe_gguf_header("")
    if r["rejected"] != "no_path" or r["downloaded"] or r["tip_seal"]:
        errors.append("empty path failed")
    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 9, "rate": RATE, "downloaded": False, "tip_height": TIP_HEIGHT}, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe that never downloads (local tip height)")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
