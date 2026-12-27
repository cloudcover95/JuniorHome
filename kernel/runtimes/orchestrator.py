#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unified 6-Runtime & 12-Engine Session Orchestrator for JuniorHome (<45 W Envelope)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import PROTOCOL, RATE, canonical_close, junior_absmean, text_to_fieldcore_vec  # noqa: E402
from kernel.engines import ENGINE_RAILS, run_all_engine_selftests  # noqa: E402
from kernel.runtimes import cad, media, notes, os as os_rt, stock, vault  # noqa: E402

_RUNTIME_MODULES = {
    "vault": vault,
    "media": media,
    "notes": notes,
    "stock": stock,
    "cad": cad,
    "os": os_rt,
}


def session() -> Dict[str, Any]:
    rows = [mod.status() for mod in _RUNTIME_MODULES.values()]
    return {
        "type": "home_session",
        "runtimes": rows,
        "paper_default": True,
        "model_pull": False,
        "broker": False,
        "hid_on_equity": False,
        "parquet": False,
        "protocol": PROTOCOL,
    }


def dispatch_runtime(runtime: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rt = (runtime or "").strip().lower()
    if rt not in _RUNTIME_MODULES:
        return {"ok": False, "error": f"unknown_runtime:{rt}"}
    return _RUNTIME_MODULES[rt].execute(payload)


def selftest() -> Dict[str, Any]:
    sess = session()
    assert len(sess["runtimes"]) == 6 and sess["model_pull"] is False
    runtime_execs: Dict[str, bool] = {}
    for rt in _RUNTIME_MODULES:
        res = dispatch_runtime(rt)
        assert res["ok"] is True and res["model_pull"] is False, (rt, res)
        runtime_execs[rt] = True

    engines_rep = run_all_engine_selftests()
    assert engines_rep["all_pass"] is True and engines_rep["engine_count"] == len(ENGINE_RAILS), engines_rep

    pk = junior_absmean(text_to_fieldcore_vec(json.dumps(sorted(engines_rep["engines"].keys()))))
    note = (
        f"receipt: kernel_runtimes_orchestrator selftest | runtimes=6 "
        f"| engines={engines_rep['engine_count']}/{len(ENGINE_RAILS)} | parquet=false | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "runtimes_executed": runtime_execs,
        "engines_verified": engines_rep["engine_count"],
        "i2s_hex": pk["i2s_hex"],
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", pk["i2s_hex"], note),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome 6-Runtime & 12-Engine Orchestrator")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    print(json.dumps(session(), indent=2))
    return 0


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
    _signal = "kernel.runtimes.orchestrator JuniorHome os index protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.runtimes.orchestrator gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.runtimes.orchestrator", "rate": RATE,
        "bind_host": BIND_HOST, "pin_status": "pin:live", "flags": _flags,
        "prev": prev, "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


if __name__ == "__main__":
    raise SystemExit(main())
