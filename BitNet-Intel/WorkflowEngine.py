#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""BitNet-Intel WorkflowEngine — local [fetch -> memsys -> guardrail -> agent/brain -> obsidian] pipeline."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class WorkflowEngine:
    def __init__(self):
        self.active_workflows = {}

    def create_workflow(self, name, steps):
        self.active_workflows[name] = steps
        return name

    def execute_step(self, workflow_name, step):
        print(f"Executing step {step} in {workflow_name}")
        return True

    def run_pipeline(self, name: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Run a real deterministic local workflow with close receipt."""
        from kernel.engines.fetch_adapter import JuniorFetchIndexer
        from ports.agent import calc, envelope
        from ports.brain.memsys_palace import MemoryPalace
        from ports.brain.obsidian_ledger import write_obsidian_note

        steps_log = []
        ix = JuniorFetchIndexer()
        query = str(context.get("query", "4B TQ2_0 Calc fast path"))
        for doc_id, body in (context.get("docs") or {"default.md": query}).items():
            ix.add_document(doc_id, body)
        hits = ix.search(query, top_k=2)
        steps_log.append({"step": "fetch", "hits": len(hits)})

        with tempfile.TemporaryDirectory() as td:
            root = Path(context.get("workdir") or td)
            palace = MemoryPalace(root=root / "palace")
            stored = palace.store("brain", name, "top_hit", hits[0]["preview"] if hits else query)
            steps_log.append({"step": "memsys", "msis_q": stored["msis_commit"]["q"]})

            route = envelope.route_workload(
                kind=str(context.get("kind", "calc_sheet")),
                cell_count=int(context.get("cell_count", 4)),
                has_api=bool(context.get("has_api", True)),
            )
            steps_log.append({"step": "route", "target": route["route"]})

            calc_ms = None
            if route["route"] == "calc_uno_ooxml_fast_path":
                cres = calc.execute_chore(root / "wf.xlsx", {"A1": "Score", "B1": 10, "B2": 20, "B3": "=SUM(B1:B2)"})
                calc_ms = cres["elapsed_ms"]
                steps_log.append({"step": "calc", "elapsed_ms": calc_ms, "sum": cres["calculated"]["B3"]})

            obs = write_obsidian_note(
                root / "obsidian",
                "brain_4b",
                name,
                f"Workflow {name}",
                f"Query: {query}\nRoute: {route['route']}\nCalc ms: {calc_ms}",
                pack_hex=stored["i2s_hex"][:16],
            )
            steps_log.append({"step": "obsidian_ledger", "close": obs["entry"]["close"]})

        note = f"receipt: WorkflowEngine | name={name} | steps={len(steps_log)} | close={obs['entry']['close']}"
        return {
            "protocol": "goldend-osai-omega/1",
            "ok": True,
            "workflow": name,
            "steps": steps_log,
            "calc_elapsed_ms": calc_ms,
            "note": note,
            "close": obs["entry"]["close"],
        }


def selftest() -> Dict[str, Any]:
    wf = WorkflowEngine()
    res = wf.run_pipeline(
        "juniorhome_local_suite",
        {
            "query": "TQ2_0 Calc fast path",
            "kind": "calc_sheet",
            "cell_count": 4,
            "has_api": True,
            "docs": {"a.md": "Calc fast path OOXML zero vision", "b.md": "TQ2_0 4B ternary GGUF v3"},
        },
    )
    assert res["ok"] is True and len(res["close"]) == 16
    res["selftest"] = "PASS"
    return res


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))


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
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[1])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "BitNet-Intel.WorkflowEngine AGI_SDK agi binding protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "BitNet-Intel.WorkflowEngine gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "BitNet-Intel.WorkflowEngine", "rate": RATE,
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
