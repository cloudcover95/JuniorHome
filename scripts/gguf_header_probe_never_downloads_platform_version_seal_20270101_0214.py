#!/usr/bin/env python3
"""GGUF header probe that never downloads.

Advances the GGUF operator path. Bots do not download.
Reads only the 4-byte magic header from a local path or injected bytes.
Never opens network, never downloads, never pulls models.
--selftest builds a local temp header, probes it, confirms reject on missing magic.
Stdlib only. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Does not wrap path.py, chain_record.py, or record_block.py.
Additive. Cap 1 file. Local platform.version seal 20270101_0214.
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
GGUF_MAGIC = b"GGUF"
SEAL_PLATFORM = platform.version()

def probe_header(data: bytes | None = None, path: str | None = None) -> dict[str, Any]:
    """Probe GGUF magic. Accepts injected bytes or local path. Never downloads."""
    if data is None and path is None:
        env = os.environ.get("JUNIOR_GGUF", "")
        if env:
            path = env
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
    body = f"{ITEM}|{RATE}|{POOL}|magic={is_gguf}|source={source}|plat={SEAL_PLATFORM}"
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": True,
        "item": ITEM,
        "is_gguf": is_gguf,
        "magic": header.hex() if header else None,
        "source": source,
        "exists": exists,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "seal": seal,
        "platform_seal": SEAL_PLATFORM,
        "note": "header probe only; never downloads; no model pull; no UE boot",
    }

def selftest() -> None:
    # Injected good header
    good = probe_header(data=GGUF_MAGIC + b"\x00" * 12)
    assert good["is_gguf"] is True
    assert good["source"] == "bytes"
    assert good["rate"] == 0.05
    assert good["pool"] == "held"
    assert good["mint"] is False
    assert good["socket"] is False
    assert good["model_pull"] is False
    assert good["ue5_launch"] is False
    assert len(good["seal"]) == 16
    assert "platform_seal" in good

    # Injected bad magic
    bad = probe_header(data=b"NOTG" + b"\x00" * 12)
    assert bad["is_gguf"] is False
    assert bad["source"] == "bytes"

    # Temp local file with magic
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "probe.gguf"
        p.write_bytes(GGUF_MAGIC + b"\x01\x00\x00\x00")
        local = probe_header(path=str(p))
        assert local["is_gguf"] is True
        assert local["source"] == "local_path"
        assert local["exists"] is True

        # Missing file
        missing = probe_header(path=str(Path(td) / "nope.gguf"))
        assert missing["is_gguf"] is False
        assert missing["exists"] is False

    print("selftest passed")

def main() -> int:
    parser = argparse.ArgumentParser(description=ITEM)
    parser.add_argument("--selftest", action="store_true", help="run self-check and exit")
    args = parser.parse_args()
    if args.selftest or len(sys.argv) == 1:
        try:
            selftest()
            receipt = probe_header()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = probe_header()
    print(json.dumps(receipt, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
