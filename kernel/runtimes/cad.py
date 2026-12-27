#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""CAD runtime: JuniorDrive kinematic TTC adapter + JuniorOmega dry-run spatial rail (`launch=False`)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from kernel.engines import drive_adapter, omega_spatial_rail


def status() -> Dict[str, Any]:
    return {
        "runtime": "cad",
        "consumer": "kernel/engines/drive_adapter.py",
        "engines": [
            "kernel/engines/drive_adapter.py",
            "kernel/engines/omega_spatial_rail.py",
            "cad/deck_dfm_gate.py",
        ],
        "launch": False,
        "ue5_launch": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


def execute(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    drv = drive_adapter.sim_note(
        str(data.get("name", "cad_rover_dryrun")),
        data.get("state") or {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.05, "speed_mps": 2.4, "steer_rad": 0.04, "lidar_min_m": 5.0},
    )
    om = omega_spatial_rail.selftest()
    return {
        "runtime": "cad",
        "ok": bool(om["ok"] and drv["launch"] is False),
        "launch": False,
        "drive_i2s_hex": drv["i2s_hex"],
        "omega_close": om["close"],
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
    _signal = "kernel.runtimes.cad cad plane slots 7,8,17 live protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.runtimes.cad gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.runtimes.cad", "rate": RATE,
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
    return {"runtime": "cad", "ok": True, "status": st,
             "close": rec["close"], "pack_hex": rec["pack_hex"],
             "protocol": "goldend-osai-omega/1", "rate": 0.05,
             "bind_host": "127.0.0.1", "model_pull": False,
             "flags": rec["flags"]}
