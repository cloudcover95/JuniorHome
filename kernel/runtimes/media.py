#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Media runtime: VisionTextEngine (`vision_quant`) + GoldendSimKernel 60 Hz fixed-step."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from kernel.engines.vision_text_engine import VisionTextEngine
from ports.goldend_compute_bus import GoldendSimKernel

NOTES = Path.home() / ".juniorhome" / "notes"


def status() -> Dict[str, Any]:
    try:
        NOTES.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return {
        "runtime": "media",
        "engines": [
            "kernel/engines/vision_text_engine.py",
            "ports/goldend_compute_bus.py",
        ],
        "notes": str(NOTES),
        "scale_knockback": False,
        "ue5_launch": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


def execute(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    grid = data.get("grid") or [[1.0 if (2 <= r <= 5 and 2 <= c <= 5) else -0.3 for c in range(8)] for r in range(8)]
    tags = data.get("tags") or ["arena_bloomreach", "story_zoom_tag:@cloudcover95", "cad_view"]
    vis = VisionTextEngine().rank_tags(grid, tags, ocr_or_zoom_hint=str(data.get("hint", "story_zoom_tag:@cloudcover95")))
    sim = GoldendSimKernel().rollout(ticks=int(data.get("ticks", 6)), elev=bool(data.get("elev", True)))
    return {
        "runtime": "media",
        "ok": bool(vis["ok"] and sim["ok"]),
        "top_tag": vis["top_tag"],
        "vision_i2s_hex": vis["vision_i2s_hex"],
        "sim_i2s_hex": sim["last_step"]["i2s_hex"],
        "scale_knockback": sim["last_step"]["scale_knockback"],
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
    _signal = "kernel.runtimes.media media plane slot 3 live 18 probe-only 23 gated protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.runtimes.media gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.runtimes.media", "rate": RATE,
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
    return {"runtime": "media", "ok": True, "status": st,
             "close": rec["close"], "pack_hex": rec["pack_hex"],
             "protocol": "goldend-osai-omega/1", "rate": 0.05,
             "bind_host": "127.0.0.1", "model_pull": False,
             "flags": rec["flags"]}
