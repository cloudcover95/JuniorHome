#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Vault runtime: 22-ledger Gaia JSONL receipt verifier & SovereignExecutionBus sink."""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Dict, Optional

from brain.gaia_bus import LEDGER_REGISTRY, verify_gaia_mesh_ledgers
from kernel.engines.sovereign_execution_bus import SovereignExecutionBus

MESH = Path.home() / ".juniorhome" / "gaia_mesh"


def status() -> Dict[str, Any]:
    files_count = 0
    try:
        MESH.mkdir(parents=True, exist_ok=True)
        files_count = len(list(MESH.glob("*.jsonl")))
    except OSError:
        fb = Path(__file__).resolve().parents[2] / "archive" / "gaia_mesh_local"
        files_count = len(list(fb.glob("*.jsonl"))) if fb.is_dir() else 0
    return {
        "runtime": "vault",
        "engine": "kernel/engines/sovereign_execution_bus.py",
        "mesh": str(MESH),
        "files": files_count,
        "registered_ledgers": len(LEDGER_REGISTRY),
        "parquet": False,
        "ml_kem": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


def execute(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    with tempfile.TemporaryDirectory() as td:
        md = Path(td) / "mesh"
        bus = SovereignExecutionBus(mesh_dir=md, db_path=Path(td) / "vault.sqlite3")
        bus.submit_compute(str(data.get("topic", "vault_seal")), str(data.get("note", "vault integrity check")), runtime="vault")
        flushed = bus.flush_consensus_batch(write_ledger=True)
        verified = verify_gaia_mesh_ledgers(md)
    return {
        "runtime": "vault",
        "ok": bool(verified["all_valid"] and flushed["flushed"] == 1),
        "parquet": False,
        "tip_close": flushed["tip_close"],
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
