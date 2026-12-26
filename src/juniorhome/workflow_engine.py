#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorHome Deterministic DAG & Linear WorkflowEngine with Policy, Thermal & Quant Guards.

Capabilities:
  1. Backward-compatible linear `register_workflow(name, steps)` / `run(name, initial_input)`.
  2. Topological DAG orchestration (`WorkflowNode`, `register_dag(name, nodes)`, `run_dag(...)`)
     with cycle detection (`WorkflowCycleError`), conditional predicates (`when`), bounded retries,
     and LIFO `compensate` rollback when a downstream node fails.
  3. Native JuniorCloud governance gates:
     - `quant_sensitive`: automatically holds (`HOLD_QUANT_WINDOW`) inside `07:05–09:05` ET
       (`America/Indiana/Indianapolis`) when `et_hhmm` falls in the personal quant window.
     - `min_governor_tier`: sheds non-essential compute (`SHED_THERMAL_SURVIVAL`) when
       `governor_state` is stricter than the node's required thermal/power tier.
     - `Build-Forward-or-Skip` disposition (`ADVANCE_SEALED` vs `NO_GAP_SKIP`) + per-step
       `Winsor-P95 -> junior_absmean -> I2_S` packing, `ham_pq` delta tracking, and chained close.
"""
from __future__ import annotations

import datetime
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    canonical_close,
    ham_pq,
    junior_absmean,
    text_to_fieldcore_vec,
)

QUANT_START_MIN = 7 * 60 + 5   # 07:05 ET
QUANT_END_MIN = 9 * 60 + 5     # 09:05 ET
GOVERNOR_RANK = {"LOW_POWER_SURVIVAL": 0, "THERMAL_GUARD": 1, "NOMINAL": 2}


class WorkflowCycleError(ValueError):
    """Raised when a registered DAG contains a dependency cycle or unknown dependency."""


def is_quant_window_et(et_hhmm: Optional[str] = None) -> bool:
    if et_hhmm:
        h_s, m_s = et_hhmm.strip().split(":", 1)
        mins = int(h_s) * 60 + int(m_s)
    else:
        try:
            from zoneinfo import ZoneInfo

            now = datetime.datetime.now(ZoneInfo("America/Indiana/Indianapolis"))
        except Exception:
            now = datetime.datetime.now()
        mins = now.hour * 60 + now.minute
    return QUANT_START_MIN <= mins < QUANT_END_MIN


@dataclass
class WorkflowNode:
    name: str
    fn: Callable[[Dict[str, Any]], Any]
    depends_on: Tuple[str, ...] = field(default_factory=tuple)
    when: Optional[Callable[[Dict[str, Any]], bool]] = None
    compensate: Optional[Callable[[Dict[str, Any]], Any]] = None
    quant_sensitive: bool = False
    min_governor_tier: str = "LOW_POWER_SURVIVAL"
    max_retries: int = 1


def topological_sort_nodes(nodes: Sequence[WorkflowNode]) -> List[WorkflowNode]:
    by_name: Dict[str, WorkflowNode] = {}
    for n in nodes:
        if n.name in by_name:
            raise ValueError(f"Duplicate WorkflowNode name: {n.name}")
        if n.min_governor_tier not in GOVERNOR_RANK:
            raise ValueError(f"Invalid min_governor_tier {n.min_governor_tier!r} on {n.name}")
        by_name[n.name] = n

    in_deg: Dict[str, int] = {n.name: 0 for n in nodes}
    dependents: Dict[str, List[str]] = {n.name: [] for n in nodes}
    for n in nodes:
        for dep in n.depends_on:
            if dep not in by_name:
                raise WorkflowCycleError(f"Node {n.name!r} depends on unknown node {dep!r}")
            in_deg[n.name] += 1
            dependents[dep].append(n.name)

    ready = sorted([nm for nm, deg in in_deg.items() if deg == 0])
    ordered: List[WorkflowNode] = []
    while ready:
        cur = ready.pop(0)
        ordered.append(by_name[cur])
        for child in dependents[cur]:
            in_deg[child] -= 1
            if in_deg[child] == 0:
                ready.append(child)
                ready.sort()

    if len(ordered) != len(nodes):
        raise WorkflowCycleError("Dependency cycle detected in WorkflowNode graph")
    return ordered


class WorkflowEngine:
    """Chained linear & topological DAG step runner with I2_S digests, ham_pq deltas, and LIFO rollback."""

    def __init__(self, prev_tip: str = "6bcc5991f8dd432f") -> None:
        self.workflows: Dict[str, List[Callable[[Any], Any]]] = {}
        self.dags: Dict[str, List[WorkflowNode]] = {}
        self.results: Dict[str, List[List[Dict[str, Any]]]] = {}
        self.dag_runs: Dict[str, List[Dict[str, Any]]] = {}
        self.prev_tip = prev_tip

    def register_workflow(self, name: str, steps: List[Callable[[Any], Any]]) -> None:
        self.workflows[name] = list(steps)
        self.results.setdefault(name, [])

    def register_dag(self, name: str, nodes: Sequence[WorkflowNode]) -> List[str]:
        ordered = topological_sort_nodes(nodes)
        self.dags[name] = ordered
        self.dag_runs.setdefault(name, [])
        return [n.name for n in ordered]

    def run(self, name: str, initial_input: Any = None) -> List[Dict[str, Any]]:
        if name not in self.workflows:
            raise KeyError(f"Workflow not found: {name}")
        current = initial_input
        cur_close = self.prev_tip
        prev_pk = None
        step_results: List[Dict[str, Any]] = []

        for i, step in enumerate(self.workflows[name]):
            start = time.perf_counter()
            try:
                output = step(current)
                dur = round((time.perf_counter() - start) * 1000.0, 4)
                pk = junior_absmean(text_to_fieldcore_vec(f"{name}:{i}:{output}"))
                delta = ham_pq(prev_pk, pk) if prev_pk is not None else 0
                prev_pk = pk
                cur_close = canonical_close(cur_close, pk["i2s_hex"], f"{name}:step={i}")
                step_results.append(
                    {
                        "step": i,
                        "input": current,
                        "output": output,
                        "duration": dur,
                        "i2s_hex": pk["i2s_hex"],
                        "ham_pq_delta": delta,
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

    def run_dag(
        self,
        name: str,
        initial_context: Optional[Dict[str, Any]] = None,
        et_hhmm: str = "10:30",
        governor_state: str = "NOMINAL",
    ) -> Dict[str, Any]:
        if name not in self.dags:
            raise KeyError(f"DAG workflow not found: {name}")
        if governor_state not in GOVERNOR_RANK:
            raise ValueError(f"Unknown governor_state: {governor_state}")

        t0 = time.perf_counter()
        in_quant = is_quant_window_et(et_hhmm)
        gov_lvl = GOVERNOR_RANK[governor_state]
        ctx: Dict[str, Any] = {"input": dict(initial_context or {}), "outputs": {}}
        cur_close = self.prev_tip
        prev_pk = None

        node_logs: List[Dict[str, Any]] = []
        completed_nodes: List[WorkflowNode] = []
        compensated: List[str] = []
        failed_node: Optional[str] = None

        for node in self.dags[name]:
            # Check if an upstream dependency was skipped/held/shed
            dep_statuses = [
                next((lg["status"] for lg in node_logs if lg["node"] == dep), "EXECUTED")
                for dep in node.depends_on
            ]
            if any(st != "EXECUTED" for st in dep_statuses):
                status = "SKIPPED_UPSTREAM"
                out_val: Any = {"disposition": status}
            elif node.quant_sensitive and in_quant:
                status = "HOLD_QUANT_WINDOW"
                out_val = {"disposition": status, "et_hhmm": et_hhmm}
            elif gov_lvl < GOVERNOR_RANK[node.min_governor_tier]:
                status = "SHED_THERMAL_SURVIVAL"
                out_val = {"disposition": status, "governor_state": governor_state}
            elif node.when is not None and not bool(node.when(ctx)):
                status = "NO_GAP_SKIP"
                out_val = {"disposition": status}
            else:
                last_err: Optional[str] = None
                out_val = None
                status = "FAILED"
                for _attempt in range(max(1, node.max_retries)):
                    try:
                        out_val = node.fn(ctx)
                        status = "EXECUTED"
                        break
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}: {exc}"
                if status == "FAILED":
                    failed_node = node.name
                    for done_n in reversed(completed_nodes):
                        if done_n.compensate is not None:
                            done_n.compensate(ctx)
                            compensated.append(done_n.name)
                    node_logs.append({"node": node.name, "status": "FAILED", "error": last_err})
                    break
                completed_nodes.append(node)

            ctx["outputs"][node.name] = out_val
            pk = junior_absmean(text_to_fieldcore_vec(f"{name}:{node.name}:{status}:{json.dumps(out_val, default=str, sort_keys=True)}"))
            delta = ham_pq(prev_pk, pk) if prev_pk is not None else 0
            prev_pk = pk
            cur_close = canonical_close(cur_close, pk["i2s_hex"], f"{name}:{node.name}:{status}")
            node_logs.append(
                {
                    "node": node.name,
                    "status": status,
                    "i2s_hex": pk["i2s_hex"],
                    "ham_pq_delta": delta,
                    "output": out_val,
                    "close": cur_close,
                }
            )

        executed_count = sum(1 for lg in node_logs if lg["status"] == "EXECUTED")
        disposition = (
            "FAILED_ROLLED_BACK"
            if failed_node is not None
            else ("ADVANCE_SEALED" if executed_count > 0 else "NO_GAP_SKIP")
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        note = (
            f"receipt: workflow_dag name={name} disp={disposition} exec={executed_count}/{len(node_logs)} "
            f"gov={governor_state} et={et_hhmm} rate={RATE}"
        )
        final_close = canonical_close(cur_close, prev_pk["i2s_hex"] if prev_pk else "00", note)
        summary = {
            "ok": failed_node is None,
            "protocol": PROTOCOL,
            "bind_host": BIND_HOST,
            "flags": {k: FLAGS[k] for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch", "ml_kem")},
            "workflow": name,
            "disposition": disposition,
            "et_hhmm": et_hhmm,
            "in_quant_window": in_quant,
            "governor_state": governor_state,
            "executed_count": executed_count,
            "failed_node": failed_node,
            "compensated_nodes": compensated,
            "nodes": node_logs,
            "outputs": ctx["outputs"],
            "elapsed_ms": elapsed_ms,
            "note": note,
            "close": final_close,
        }
        self.dag_runs[name].append(summary)
        return summary

    def get_results(self, name: str) -> List[List[Dict[str, Any]]]:
        return self.results.get(name, [])

    def list_workflows(self) -> List[str]:
        return sorted(set(self.workflows.keys()) | set(self.dags.keys()))


def selftest() -> Dict[str, Any]:
    wf = WorkflowEngine()
    # 1. Linear backward-compatibility check
    wf.register_workflow(
        "trit_pipeline",
        [
            lambda x: [float(v) * 2.0 for v in x],
            lambda x: junior_absmean(x)["i2s_hex"],
        ],
    )
    res = wf.run("trit_pipeline", [0.5, -1.0, 0.0, 1.5])
    assert len(res) == 2 and all(s["success"] for s in res)

    # 2. Cycle detection check
    cycle_caught = False
    try:
        wf.register_dag(
            "bad_cycle",
            [
                WorkflowNode("a", lambda _c: 1, depends_on=("b",)),
                WorkflowNode("b", lambda _c: 2, depends_on=("a",)),
            ],
        )
    except WorkflowCycleError:
        cycle_caught = True
    assert cycle_caught is True

    # 3. DAG topological order + quant window hold + thermal load shedding
    order = wf.register_dag(
        "autonomy_dag",
        [
            WorkflowNode("quant_eval", lambda _c: {"paper": True}, depends_on=("preflight",), quant_sensitive=True),
            WorkflowNode("cad_dfm", lambda _c: {"stl": "ok"}, depends_on=("preflight",), min_governor_tier="NOMINAL"),
            WorkflowNode("preflight", lambda _c: {"doctor": "PASS"}),
        ],
    )
    assert order == ["preflight", "cad_dfm", "quant_eval"], order
    dag_nom = wf.run_dag("autonomy_dag", et_hhmm="10:30", governor_state="NOMINAL")
    assert dag_nom["ok"] and dag_nom["executed_count"] == 3 and dag_nom["disposition"] == "ADVANCE_SEALED"

    dag_quant_surv = wf.run_dag("autonomy_dag", et_hhmm="07:45", governor_state="LOW_POWER_SURVIVAL")
    statuses = {n["node"]: n["status"] for n in dag_quant_surv["nodes"]}
    assert statuses["preflight"] == "EXECUTED"
    assert statuses["cad_dfm"] == "SHED_THERMAL_SURVIVAL"
    assert statuses["quant_eval"] == "HOLD_QUANT_WINDOW"

    # 4. LIFO saga rollback on failure
    rolled: List[str] = []
    wf.register_dag(
        "saga_dag",
        [
            WorkflowNode("s1", lambda _c: {"v": 1}, compensate=lambda _c: rolled.append("s1")),
            WorkflowNode("s2", lambda _c: {"v": 2}, depends_on=("s1",), compensate=lambda _c: rolled.append("s2")),
            WorkflowNode("s3_fail", lambda _c: (_ for _ in ()).throw(RuntimeError("boom")), depends_on=("s2",)),
        ],
    )
    dag_fail = wf.run_dag("saga_dag")
    assert dag_fail["ok"] is False and rolled == ["s2", "s1"]

    tip = dag_nom["close"]
    note = f"receipt: workflow_engine selftest | linear=2 | dag_exec=3 | cycle_guard=true | saga_lifo=true | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "workflows": wf.list_workflows(),
        "topological_order": order,
        "quant_and_thermal_guards_verified": True,
        "saga_lifo_order": rolled,
        "tip_close": tip,
        "note": note,
        "close": canonical_close(tip, res[-1]["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
