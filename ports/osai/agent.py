# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""osai bridge for ports.agent (Calc fast-path, serial 45 W cursor fallback, agy_local SDK).

All returned structures are JSON-serializable dicts. Zero JavaScript, zero downloads.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from ports.agent import agy_local, calc, envelope, observe_act

PROTOCOL = "goldend-osai-omega/1"


def model_slots() -> Dict[str, Any]:
    """Return 16 GB M4 local model catalog and rejected tag guidance."""
    return {
        "protocol": PROTOCOL,
        "default_model": agy_local.DEFAULT_MODEL,
        "ollama_base_url": agy_local.DEFAULT_OLLAMA_BASE_URL,
        "llama_server_url": agy_local.DEFAULT_LLAMA_SERVER_URL,
        "disallowed": agy_local.DISALLOWED_MODEL_TAGS,
        "models": agy_local.MODEL_CATALOG,
        "model_pull": False,
    }


def agy_status() -> Dict[str, Any]:
    return agy_local.sdk_status()


def overview() -> Dict[str, Any]:
    gov = envelope.DutyCycleGovernor()
    return {
        "protocol": PROTOCOL,
        "envelope": gov.spec(),
        "calc_backends": calc.probe_backends(),
        "agy_local": agy_local.sdk_status(),
        "model_slots": model_slots(),
        "routing_rule": "Prefer Calc UNO/openpyxl/OOXML (<100 ms, 0 vision) over serial GUI fallback (0.3-1.0 Hz, 45 W cap).",
    }


def calc_selftest() -> Dict[str, Any]:
    return calc.selftest()


def calc_chore(path: str, edits: Dict[str, Any], export_csv: Optional[str] = None) -> Dict[str, Any]:
    return calc.execute_chore(path=path, edits=edits, export_csv=export_csv)


def observe_act_dryrun(goal: str, kind: str = "gui", cell_count: int = 1, has_api: bool = False) -> Dict[str, Any]:
    return observe_act.run_step(goal=goal, kind=kind, cell_count=cell_count, has_api=has_api, dry_run=True)


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "ports.osai.agent calc fast-path agy_local model slots envelope protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.agent gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.agent",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": _flags,
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


if __name__ == "__main__" and "--selftest" in __import__("sys").argv:
    import json as _json
    print(_json.dumps({"ok": True, **gaia_receipt()}, indent=2, default=str))
