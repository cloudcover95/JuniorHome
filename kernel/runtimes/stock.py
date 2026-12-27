#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Stock runtime: Paper-only UniversalAssetNode (`ATML` + `TernaryLiquidityManifold` + `Koopman DMD`)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from kernel.engines.universal_asset_atml_rail import UniversalAssetNode


def status() -> Dict[str, Any]:
    return {
        "runtime": "stock",
        "consumer": "kernel/stock/consume_research.py",
        "engine": "kernel/engines/universal_asset_atml_rail.py",
        "paper": True,
        "broker": False,
        "mint": False,
        "pool": "held",
        "hid_on_equity": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


def execute(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    node = UniversalAssetNode()
    t0 = data.get("ticks_t0") or [100.0 + 0.3 * i for i in range(16)]
    t1 = data.get("ticks_t1") or [100.35 + 0.32 * i for i in range(16)]
    rep = node.evaluate_asset(str(data.get("asset_id", "JCHOME_PAPER")), t0, t1)
    return {
        "runtime": "stock",
        "ok": bool(rep["risk_decision"]["pass"]),
        "paper": True,
        "broker": False,
        "regime": rep["liquidity"]["regime"],
        "koopman_eigen": rep["koopman"]["leading_koopman_eigen"],
        "i2s_hex": rep["atml"]["i2s_hex"],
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
    _signal = "kernel.runtimes.stock stock plane slots 10,11,12 live paper protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.runtimes.stock gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.runtimes.stock", "rate": RATE,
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
    return {"runtime": "stock", "ok": True, "status": st,
             "close": rec["close"], "pack_hex": rec["pack_hex"],
             "protocol": "goldend-osai-omega/1", "rate": 0.05,
             "bind_host": "127.0.0.1", "model_pull": False,
             "flags": rec["flags"]}
