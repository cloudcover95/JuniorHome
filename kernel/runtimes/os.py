#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""OS runtime: MutableToolRegistry, BackendRouter, Sov.PIO & FeatureDisagreementRouter (`hid_on_equity=False`)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from kernel.engines.python_adapter import MutableToolRegistry
from kernel.engines.sov_pio_rail import PneumaticInertialOpticalController
from src.bitnet.backends import BackendRouter


def status() -> Dict[str, Any]:
    route = BackendRouter().suggest_routing()
    return {
        "runtime": "os",
        "consumer": "kernel/engines/python_adapter.py",
        "engines": [
            "kernel/engines/python_adapter.py",
            "kernel/engines/backend_manifold_rail.py",
            "kernel/engines/sov_pio_rail.py",
            "kernel/harness/local_infer.py",
        ],
        "selected_backend": route["backend"].lower(),
        "governor_state": route["governor_state"],
        "vmlinuz": False,
        "iso": False,
        "hid_on_equity": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


def execute(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    reg = MutableToolRegistry()
    tool_res = reg.invoke(str(data.get("tool_id", "backend_router")))
    pio = PneumaticInertialOpticalController().fuse_step((320.0, 240.0), (0.1, 0.0, 1.0), 101.325)
    return {
        "runtime": "os",
        "ok": bool(tool_res["ok"] and pio["hid_on_equity"] is False),
        "hid_on_equity": False,
        "tool_id": tool_res["tool_id"],
        "pio_i2s_hex": pio["i2s_hex"],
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
    _signal = "kernel.runtimes.os os plane slots 1,2,15,16,20 live 21,22 cooling 24 do-not-build protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.runtimes.os gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.runtimes.os", "rate": RATE,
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
    return {"runtime": "os", "ok": True, "status": st,
             "close": rec["close"], "pack_hex": rec["pack_hex"],
             "protocol": "goldend-osai-omega/1", "rate": 0.05,
             "bind_host": "127.0.0.1", "model_pull": False,
             "flags": rec["flags"]}
