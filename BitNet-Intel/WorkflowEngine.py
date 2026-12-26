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
