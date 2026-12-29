#!/usr/bin/env python3
"""GGUF header probe that never downloads (local platform.processor seal 20261229_0311).

Advances ROADMAP Order #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download.
Reads only the first 16 bytes (magic + version) from injected bytes or a local path.
Never opens network, never downloads, never pulls models, never touches docker.sock.
--selftest builds local temp headers, probes them, confirms reject on missing magic.
Stdlib only. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Does not wrap path.py, chain_record.py, or record_block.py.
Additive. Cap 1 file. Distinct by explicit local platform.processor seal for this hour.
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
SEAL_DATE = "20261229_0311"
LOCAL_PROCESSOR = platform.processor()
SEAL_TAG = f"gguf_header_probe_never_downloads_local_platform_processor_seal_{SEAL_DATE}"
BIND = "127.0.0.1"


def probe_header(data: bytes | None = None, path: str | None = None) -> dict[str, Any]:
    """Probe GGUF magic + first 16 bytes. Accepts injected bytes or local path. Never downloads."""
    if data is None and path is None:
        env = os.environ.get("JUNIOR_GGUF", "")
        if env:
            path = env
    header = b""
    source = "none"
    exists = False
    if data is not None:
        header = data[:16]
        source = "bytes"
        exists = True
    elif path:
        p = Path(path)
        exists = p.is_file()
        if exists:
            try:
                with p.open("rb") as f:
                    header = f.read(16)
                source = "local_path"
            except OSError:
                header = b""
                source = "local_path_error"
        else:
            source = "local_path_missing"
    is_gguf = header.startswith(GGUF_MAGIC)
    version = int.from_bytes(header[4:8], "little") if len(header) >= 8 and is_gguf else None
    body = (
        f"{ITEM}|{RATE}|{POOL}|magic={is_gguf}|ver={version}|source={source}"
        f"|processor={LOCAL_PROCESSOR}|seal={SEAL_DATE}|{SEAL_TAG}"
    )
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    # Hard-reject if path contains docker.sock
    rejected = None
    if path and "docker.sock" in str(path).lower():
        rejected = "docker.sock"
        is_gguf = False
    return {
        "ok": rejected is None,
        "item": ITEM,
        "is_gguf": is_gguf,
        "magic": header[:4].hex() if header else None,
        "version": version,
        "header_len": len(header),
        "source": source,
        "exists": exists,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "seal": seal,
        "rejected": rejected,
        "local_processor": LOCAL_PROCESSOR,
        "seal_date": SEAL_DATE,
        "note": "header probe only; never downloads; no model pull; no UE boot; rejects docker.sock; platform.processor seal",
    }


def selftest() -> None:
    # Injected good header (magic + version 3 + padding)
    good_bytes = GGUF_MAGIC + (3).to_bytes(4, "little") + b"\x00" * 8
    good = probe_header(data=good_bytes)
    assert good["is_gguf"] is True
    assert good["source"] == "bytes"
    assert good["version"] == 3
    assert good["rate"] == 0.05
    assert good["pool"] == "held"
    assert good["mint"] is False
    assert good["socket"] is False
    assert good["model_pull"] is False
    assert good["ue5_launch"] is False
    assert len(good["seal"]) == 16
    assert good["rejected"] is None
    assert good["local_processor"] == platform.processor()
    assert good["seal_date"] == SEAL_DATE

    # Injected bad magic
    bad = probe_header(data=b"NOTG" + b"\x00" * 12)
    assert bad["is_gguf"] is False
    assert bad["source"] == "bytes"

    # Temp local file with magic
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "probe.gguf"
        p.write_bytes(GGUF_MAGIC + (2).to_bytes(4, "little") + b"\x01\x00\x00\x00")
        local = probe_header(path=str(p))
        assert local["is_gguf"] is True
        assert local["source"] == "local_path"
        assert local["exists"] is True
        assert local["version"] == 2

        # Missing file
        missing = probe_header(path=str(Path(td) / "nope.gguf"))
        assert missing["is_gguf"] is False
        assert missing["exists"] is False

        # docker.sock path reject
        sock = probe_header(path="/var/run/docker.sock")
        assert sock["rejected"] == "docker.sock"
        assert sock["is_gguf"] is False
        assert sock["ok"] is False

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
