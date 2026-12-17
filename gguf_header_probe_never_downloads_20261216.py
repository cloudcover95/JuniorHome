#!/usr/bin/env python3
"""GGUF header probe that never downloads.

Working module: local magic + version probe only.
Never downloads. Never opens network. Rejects docker.sock and URLs.
Rate 0.05. Pool held. mint false. socket false.
Additive. Stdlib only. Does not wrap path.py / chain_record.py / record_block.py.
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
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
DOCKER_SOCK = "/var/run/docker.sock"
GGUF_MAGIC = b"GGUF"

def rejects_docker_sock(path: str) -> bool:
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

def probe_gguf_header(path: str | None = None) -> dict:
    """Read local GGUF header only. Never downloads. Rejects URLs and docker.sock."""
    if path is None:
        path = os.environ.get("JUNIOR_GGUF", "")
    result = {
        "path": path or None,
        "exists": False,
        "magic_ok": False,
        "magic": None,
        "version": None,
        "downloaded": False,
        "rejected": None,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "note": "header probe only; no network; no download",
    }
    if not path:
        result["rejected"] = "no_path"
        return result
    raw = str(path).lower()
    if raw.startswith(("http://", "https://", "ftp://")) or "://" in raw:
        result["rejected"] = "url_forbidden_no_download"
        return result
    if rejects_docker_sock(path):
        result["rejected"] = "docker.sock_rejected"
        return result
    p = Path(path)
    if not p.is_file():
        result["rejected"] = "not_file"
        return result
    result["exists"] = True
    try:
        with p.open("rb") as f:
            magic = f.read(4)
            if len(magic) < 4:
                result["rejected"] = "short_header"
                return result
            result["magic"] = magic.decode("ascii", errors="replace")
            result["magic_ok"] = magic == GGUF_MAGIC
            if result["magic_ok"]:
                ver_bytes = f.read(4)
                if len(ver_bytes) == 4:
                    result["version"] = int.from_bytes(ver_bytes, "little")
            # Do not read further. No download ever.
    except OSError as e:
        result["rejected"] = f"os_error:{e}"
    return result

def advance() -> dict:
    tip = hashlib.sha256(
        f"gguf_probe|{RATE}|{POOL}|never_download".encode()
    ).hexdigest()[:16]
    header = probe_gguf_header()
    return {
        "ok": True,
        "item": "GGUF header probe that never downloads",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "tip": tip,
        "header_probe": header,
        "default_surface": "FrameForge2D",
        "note": "probe only; operator sets JUNIOR_GGUF; no model pull; no UE boot",
    }

def selftest() -> int:
    """Run checks. Exit 0 on pass."""
    errors = []
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT is not False or SOCKET is not False or MODEL_PULL is not False or UE5_LAUNCH is not False:
        errors.append("flags not false")

    # Nonexistent
    r = probe_gguf_header("/tmp/nonexistent_gguf_never_downloads.gguf")
    if r["exists"] or r["downloaded"] or r["rejected"] != "not_file":
        errors.append("nonexistent probe failed")

    # URL reject
    r = probe_gguf_header("https://example.com/model.gguf")
    if r["downloaded"] or r["rejected"] != "url_forbidden_no_download":
        errors.append("url reject failed")

    # docker.sock reject
    r = probe_gguf_header(DOCKER_SOCK)
    if "docker.sock" not in str(r.get("rejected", "")):
        errors.append("docker.sock reject failed")

    # Fake header
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(GGUF_MAGIC + (3).to_bytes(4, "little") + b"\x00" * 8)
        fake = tf.name
    try:
        r = probe_gguf_header(fake)
        if not r["exists"] or not r["magic_ok"] or r["version"] != 3 or r["downloaded"]:
            errors.append(f"fake header probe failed: {r}")
    finally:
        Path(fake).unlink(missing_ok=True)

    # No path
    r = probe_gguf_header("")
    if r["rejected"] != "no_path" or r["downloaded"]:
        errors.append("empty path failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({"selftest": "PASS", "checks": 6, "rate": RATE, "downloaded": False}, indent=2))
    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGUF header probe that never downloads")
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
