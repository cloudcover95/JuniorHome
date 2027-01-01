#!/usr/bin/env python3
"""Advance GGUF header probe that never downloads (local platform.system seal 20270101_0516).

Additive self-testing file. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock. Local platform.system seal only; never downloads.
Stdlib only. Does not wrap path.py / chain_record.py / record_block.py. Selftest passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
ITEM = "GGUF header probe that never downloads"
SEAL_DATE = "20270101_0516"
LOCAL_SYSTEM = platform.system() or "unknown"
SEAL_TAG = f"gguf_header_probe_never_downloads_local_platform_system_seal_{SEAL_DATE}"
BIND = "127.0.0.1"
GGUF_MAGIC = b"GGUF"

def anticon() -> dict[str, Any]:
    bad = []
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if MODEL_PULL:
        bad.append("model_pull")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    return {"ok": not bad, "reject": bad}

def advance_gguf_probe(data: bytes | None = None, path: str | None = None) -> dict[str, Any]:
    """Advance GGUF header probe. Never downloads, never boots UE, never opens socket, never pulls models."""
    ac = anticon()
    rejected = None
    for key in ("DOCKER_HOST", "PATH", "JUNIOR_PATH"):
        val = os.environ.get(key, "")
        if "docker.sock" in val.lower():
            rejected = "docker.sock"
            break
    if rejected:
        ac["ok"] = False
        ac["reject"].append(rejected)

    header = b""
    source = "none"
    exists = False
    if data is not None:
        header = data[:4]
        source = "bytes"
        exists = True
    elif path:
        p = Path(path)
        exists = p.is_file()
        if exists:
            try:
                with p.open("rb") as f:
                    header = f.read(4)
                source = "local_path"
            except OSError:
                header = b""
                source = "local_path_error"
        else:
            source = "local_path_missing"
    is_gguf = header == GGUF_MAGIC

    body = (
        f"{ITEM}|{RATE}|{POOL}|magic={is_gguf}|system={LOCAL_SYSTEM}"
        f"|seal={SEAL_DATE}|{SEAL_TAG}|bind={BIND}"
    )
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": source,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "is_gguf": is_gguf,
        "magic": header.hex() if header else None,
        "exists": exists,
        "bind": BIND,
        "seal": seal,
        "rejected": rejected,
        "local_platform_system": LOCAL_SYSTEM,
        "seal_date": SEAL_DATE,
        "anticon": ac,
        "advanced": ac["ok"],
        "note": "GGUF header probe advanced; never downloads; no model pull; no UE boot; rejects docker.sock; platform.system seal",
    }

def selftest() -> None:
    receipt = advance_gguf_probe()
    assert receipt["ok"] is True
    assert receipt["rate"] == 0.05
    assert receipt["pool"] == "held"
    assert receipt["mint"] is False
    assert receipt["socket"] is False
    assert receipt["model_pull"] is False
    assert receipt["ue5_launch"] is False
    assert len(receipt["seal"]) == 16
    assert receipt["rejected"] is None
    assert receipt["local_platform_system"] == (platform.system() or "unknown")
    assert receipt["seal_date"] == SEAL_DATE
    assert receipt["advanced"] is True
    assert receipt["is_gguf"] is False  # no data by default

    # Injected good header
    good = advance_gguf_probe(data=GGUF_MAGIC + b"\x00" * 12)
    assert good["is_gguf"] is True
    assert good["source"] == "bytes"
    assert good["ok"] is True

    # Injected bad magic
    bad_magic = advance_gguf_probe(data=b"NOTG" + b"\x00" * 12)
    assert bad_magic["is_gguf"] is False

    # Temp local file with magic
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "probe.gguf"
        p.write_bytes(GGUF_MAGIC + b"\x01\x00\x00\x00")
        local = advance_gguf_probe(path=str(p))
        assert local["is_gguf"] is True
        assert local["source"] == "local_path"
        assert local["exists"] is True

        # Missing file
        missing = advance_gguf_probe(path=str(Path(td) / "nope.gguf"))
        assert missing["is_gguf"] is False
        assert missing["exists"] is False

    # Force docker.sock reject via env
    old = os.environ.get("DOCKER_HOST")
    try:
        os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
        bad = advance_gguf_probe()
        assert bad["rejected"] == "docker.sock"
        assert bad["ok"] is False
        assert bad["advanced"] is False
    finally:
        if old is None:
            os.environ.pop("DOCKER_HOST", None)
        else:
            os.environ["DOCKER_HOST"] = old

    print("selftest passed")

def main() -> int:
    parser = argparse.ArgumentParser(description=ITEM)
    parser.add_argument("--selftest", action="store_true", help="run self-check and exit")
    args = parser.parse_args()
    if args.selftest or len(sys.argv) == 1:
        try:
            selftest()
            receipt = advance_gguf_probe()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = advance_gguf_probe()
    print(json.dumps(receipt, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
