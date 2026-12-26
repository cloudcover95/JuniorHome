#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorHome Deterministic WorkflowEngine with Chained I2_S Step Receipts."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import PROTOCOL, RATE, canonical_close, junior_absmean, text_to_fieldcore_vec  # noqa: E402


class WorkflowEngine:
    """Chained step runner attaching Winsor-P95 I2_S digests and canonical closes per step."""

    def __init__(self, prev_tip: str = "6bcc5991f8dd432f") -> None:
        self.workflows: Dict[str, List[Callable[[Any], Any]]] = {}
        self.results: Dict[str, List[List[Dict[str, Any]]]] = {}
        self.prev_tip = prev_tip

    def register_workflow(self, name: str, steps: List[Callable[[Any], Any]]) -> None:
        self.workflows[name] = list(steps)
        self.results[name] = []

    def run(self, name: str, initial_input: Any = None) -> List[Dict[str, Any]]:
        if name not in self.workflows:
            raise KeyError(f"Workflow not found: {name}")
        current = initial_input
        cur_close = self.prev_tip
        step_results: List[Dict[str, Any]] = []

        for i, step in enumerate(self.workflows[name]):
            start = time.perf_counter()
            try:
                output = step(current)
                dur = round((time.perf_counter() - start) * 1000.0, 4)
                pk = junior_absmean(text_to_fieldcore_vec(f"{name}:{i}:{output}"))
                cur_close = canonical_close(cur_close, pk["i2s_hex"], f"{name}:step={i}")
                step_results.append(
                    {
                        "step": i,
                        "input": current,
                        "output": output,
                        "duration": dur,
                        "i2s_hex": pk["i2s_hex"],
                        "close": cur_close,
                        "success": True,
                    }
                )
                current = output
            except Exception as exc:
                step_results.append({"step": i, "input": current, "error": str(exc), "success": False})
                break

        self.results[name].append(step_results)
        return step_results

    def get_results(self, name: str) -> List[List[Dict[str, Any]]]:
        return self.results.get(name, [])

    def list_workflows(self) -> List[str]:
        return sorted(self.workflows.keys())


def selftest() -> Dict[str, Any]:
    wf = WorkflowEngine()
    wf.register_workflow(
        "trit_pipeline",
        [
            lambda x: [float(v) * 2.0 for v in x],
            lambda x: junior_absmean(x)["i2s_hex"],
        ],
    )
    res = wf.run("trit_pipeline", [0.5, -1.0, 0.0, 1.5])
    assert len(res) == 2 and all(s["success"] for s in res)
    tip = res[-1]["close"]
    note = f"receipt: workflow_engine selftest | steps=2 | tip={tip} | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "workflows": wf.list_workflows(),
        "tip_close": tip,
        "note": note,
        "close": canonical_close(tip, res[-1]["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
