#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorPython-Suite / JuniorPiThon -> OS Sandboxed Mutable Tool Registry Adapter.

Implements `sovJuniorHome_techreportupv00001.txt` §2-§3: sandboxes local JuniorHome
engines into an extensible `importlib` registry connecting `WorkflowEngine`,
`VisionTextEngine`, `BackendRouter`, and `MemoryPalace` (strictly allowlisted local
modules only; zero arbitrary shell or remote execution).
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import PROTOCOL, RATE, canonical_close, junior_absmean, text_to_fieldcore_vec  # noqa: E402

_ALLOWLIST: Dict[str, Tuple[str, str]] = {
    "backend_router": ("src.bitnet.backends", "selftest"),
    "spatial_manifold": ("src.manifolds.ternary_spatial_manifold", "selftest"),
    "vision_text": ("kernel.engines.vision_text_engine", "selftest"),
    "execution_bus": ("kernel.engines.sovereign_execution_bus", "selftest"),
    "memsys_palace": ("ports.brain.memsys_palace", "selftest"),
    "workflow_engine": ("src.juniorhome.workflow_engine", "selftest"),
}


def tool_note(name: str, purpose: str) -> Dict[str, Any]:
    pk = junior_absmean(text_to_fieldcore_vec(f"python:{name}:{purpose}"))
    return {
        "runtime": "os",
        "module": "python",
        "name": name,
        "purpose": purpose,
        "registered_in_allowlist": name in _ALLOWLIST,
        "i2s_hex": pk["i2s_hex"],
        "protocol": PROTOCOL,
        "model_pull": False,
    }


class MutableToolRegistry:
    """Allowlisted `importlib` mutable runtime tool registry for JuniorPython / JuniorPiThon."""

    def __init__(self) -> None:
        self._custom_tools: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}

    def list_tools(self) -> List[str]:
        return sorted(set(_ALLOWLIST.keys()) | set(self._custom_tools.keys()))

    def register_callable(self, tool_id: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        if not tool_id.replace("_", "").isalnum():
            raise ValueError(f"Invalid tool_id: {tool_id!r}")
        self._custom_tools[tool_id] = fn

    def invoke(self, tool_id: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = dict(args or {})
        if tool_id in self._custom_tools:
            out = self._custom_tools[tool_id](payload)
            return {"ok": True, "tool_id": tool_id, "source": "custom_callable", "output": out}
        if tool_id not in _ALLOWLIST:
            return {"ok": False, "tool_id": tool_id, "error": "tool_not_in_sovereign_allowlist"}
        mod_name, fn_name = _ALLOWLIST[tool_id]
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name)
        out = fn(**payload) if payload else fn()
        return {"ok": True, "tool_id": tool_id, "module": mod_name, "output": out}


def selftest() -> Dict[str, Any]:
    note_obj = tool_note("vision_text", "ternary zoom-tag scorer")
    assert note_obj["runtime"] == "os" and note_obj["registered_in_allowlist"] is True
    reg = MutableToolRegistry()
    blocked = reg.invoke("os.system_forbidden")
    assert blocked["ok"] is False
    ok_vis = reg.invoke("vision_text")
    assert ok_vis["ok"] is True and ok_vis["output"]["selftest"] == "PASS"
    reg.register_callable("echo_trit", lambda p: {"trits": junior_absmean([1.0, -1.0, 0.0, 1.0])["trits"], "tag": p.get("tag", "pi")})
    ok_cust = reg.invoke("echo_trit", {"tag": "juniorpithon"})
    assert ok_cust["ok"] is True and ok_cust["output"]["tag"] == "juniorpithon"

    note = f"receipt: python_adapter selftest | tools={len(reg.list_tools())} | sandbox_allowlist=true | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "tools_available": reg.list_tools(),
        "i2s_hex": note_obj["i2s_hex"],
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", note_obj["i2s_hex"], note),
    }


def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus."""
    import sys
    from pathlib import Path as _Path
    try:
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "kernel.engines.python_adapter JuniorPython-Suite os adapter protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.engines.python_adapter gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.engines.python_adapter", "rate": RATE,
        "bind_host": BIND_HOST, "pin_status": "pin:live", "flags": _flags,
        "prev": prev, "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
