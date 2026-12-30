# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""osai bridge for ports.brain (JuniorFetch, MemSys MSIS, Obsidian close-ledger, 4B brain)."""
from __future__ import annotations

from typing import Any, Dict

# NOTE: ports.brain is imported lazily inside each function.
# A top-level import here closes a cycle (ports.brain.brain_4b
# imports ports.osai at module level, and ports.osai.__init__
# imports this module), which can leave brain_4b partially
# initialized in the server process. Keep this module light.


def overview() -> Dict[str, Any]:
    from ports.brain import brain_4b

    return brain_4b.overview()


def budget_4b(target: str = "junior_bitnet_4b") -> Dict[str, Any]:
    from ports.brain import brain_4b

    return brain_4b.architecture_budget(target=target)


def pipeline_selftest() -> Dict[str, Any]:
    from ports.brain import brain_4b

    return brain_4b.run_end_to_end_brain_test()


def memsys_selftest() -> Dict[str, Any]:
    from ports.brain import memsys_palace

    return memsys_palace.selftest()


def obsidian_selftest() -> Dict[str, Any]:
    from ports.brain import obsidian_ledger

    return obsidian_ledger.selftest()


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
    _signal = "ports.osai.brain JuniorFetch MemSys Obsidian 4B brain overview protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.brain gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.brain",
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
