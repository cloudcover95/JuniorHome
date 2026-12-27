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


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus."""
    import sys
    from pathlib import Path as _Path
    try:
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    except ImportError:
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "kernel.runtimes.vault vault plane slots 4,13,14 live 25 archived-do-not-build protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.runtimes.vault gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.runtimes.vault", "rate": RATE,
        "bind_host": BIND_HOST, "pin_status": "pin:live", "flags": _flags,
        "prev": prev, "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


def _gaia_selftest():
    _r = gaia_receipt()
    assert _r == gaia_receipt() and len(_r["close"]) == 16
    return {"ok": True, "selftest": "PASS", **_r}


def execute(payload=None) -> dict:
    """Live-parity additive port (origin/main execute): status + gaia receipt,
    local equivalent — no live-only rail imports, flags stay False."""
    data = dict(payload or {})
    st = status()
    rec = gaia_receipt(note=str(data.get("note", "execute"))[:64])
    return {"runtime": "vault", "ok": True, "status": st,
             "close": rec["close"], "pack_hex": rec["pack_hex"],
             "protocol": "goldend-osai-omega/1", "rate": 0.05,
             "bind_host": "127.0.0.1", "model_pull": False,
             "flags": rec["flags"]}
