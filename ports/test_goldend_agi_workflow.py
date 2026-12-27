#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unit & integration tests for ports/goldend_agi_workflow.py, inference math parity, and ledger chain."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ports import compute_env  # noqa: E402
from ports import goldend_agi_workflow  # noqa: E402
from ports.brain import obsidian_ledger  # noqa: E402
from ports.osai import vault as osai_vault  # noqa: E402
from src.juniorhome.workflow_engine import WorkflowCycleError, WorkflowEngine, WorkflowNode  # noqa: E402


class TestGoldendAgiWorkflow(unittest.TestCase):
    def test_staged_agi_ladder_invariants(self) -> None:
        lad = goldend_agi_workflow.staged_agi_ladder()
        self.assertTrue(lad["ok"])
        self.assertEqual(lad["protocol"], "goldend-osai-omega/1")
        self.assertEqual(lad["rate"], 0.05)
        self.assertEqual(lad["bind"], "127.0.0.1")
        self.assertEqual(lad["progression"], ["micro_gate", "stage_100m", "stage_1b", "junior_bitnet_4b"])
        self.assertTrue(lad["external_compute_required_for_4b"])
        self.assertFalse(lad["model_pull"])
        self.assertFalse(lad["third_party_product_models"])
        self.assertTrue(lad["userspace_only"])
        self.assertFalse(lad["bios_kernel_boot"])
        self.assertTrue(lad["juniorllm_4b_flip"]["accepted"])

    def test_inference_math_parity_across_stacks(self) -> None:
        mp = compute_env.run_inference_math_parity()
        self.assertTrue(mp["ok"])
        self.assertTrue(mp["pack_roundtrip_ok"])
        self.assertTrue(mp["goldend_local_infer_parity"]["ok"])
        self.assertEqual(mp["goldend_local_infer_parity"]["max_abs_diff"], 0.0)
        self.assertTrue(mp["ports_fwd_ref_parity"]["ok"])
        self.assertEqual(len(mp["hardware_stacks"]), 5)

        disp = compute_env.dispatch_compute(task="bitlinear_inference", backend="portable_python")
        self.assertTrue(disp["ok"])
        self.assertEqual(disp["backend_used"], "portable_python")

    def test_standalone_bridge_and_default_dag(self) -> None:
        br = goldend_agi_workflow.run_goldend_inference_bridge(prefer_federated=False, max_new_tokens=4, ste_steps=1)
        self.assertTrue(br["ok"])
        self.assertEqual(br["mode"], "standalone")
        self.assertTrue(br["rail_roundtrip_ok"])
        self.assertEqual(len(br["close"]), 16)

        dag = goldend_agi_workflow.run_goldend_agi_dag(
            workflow="goldend_agi_quick",
            prefer_federated=True,
        )
        self.assertTrue(dag["ok"])
        self.assertEqual(dag["executed_nodes"], 5)
        self.assertIsNone(dag["failed_node"])
        self.assertTrue(dag["ledger"]["verified"])
        self.assertEqual(dag["ledger"]["entries"], 5)
        self.assertEqual(
            dag["topological_order"],
            [
                "compute_admit",
                "goldend_retrieve_trit",
                "juniorllm_agi_infer",
                "verify_math_and_chain",
                "trinity_seal_ledger",
            ],
        )

    def test_quant_window_hold_and_thermal_shed(self) -> None:
        q = goldend_agi_workflow.run_goldend_agi_dag(workflow="goldend_math_parity", et_hhmm="08:15")
        self.assertTrue(q["ok"])
        self.assertGreaterEqual(q["held_nodes"], 1)
        statuses = {n["node"]: n["status"] for n in q["nodes"]}
        self.assertEqual(statuses["juniorllm_agi_infer"], "HOLD_QUANT_WINDOW")
        self.assertEqual(statuses["verify_math_and_chain"], "SKIPPED_UPSTREAM")

        th = goldend_agi_workflow.run_goldend_agi_dag(
            workflow="goldend_math_parity",
            governor_state="LOW_POWER_SURVIVAL",
        )
        self.assertTrue(th["ok"])
        self.assertGreaterEqual(th["shed_nodes"], 1)
        th_statuses = {n["node"]: n["status"] for n in th["nodes"]}
        self.assertEqual(th_statuses["juniorllm_agi_infer"], "SHED_THERMAL_SURVIVAL")

    def test_cycle_rejection_and_lifo_compensation(self) -> None:
        eng = WorkflowEngine()
        with self.assertRaises(WorkflowCycleError):
            eng.register_dag(
                "cyclic_agi",
                [
                    WorkflowNode(name="n1", fn=lambda _c: 1, depends_on=("n2",)),
                    WorkflowNode(name="n2", fn=lambda _c: 2, depends_on=("n1",)),
                ],
            )

        rolled_back = []
        eng2 = WorkflowEngine()
        eng2.register_dag(
            "lifo_test",
            [
                WorkflowNode(name="step_a", fn=lambda _c: "ok_a", compensate=lambda _c: rolled_back.append("step_a")),
                WorkflowNode(
                    name="step_b",
                    fn=lambda _c: "ok_b",
                    depends_on=("step_a",),
                    compensate=lambda _c: rolled_back.append("step_b"),
                ),
                WorkflowNode(
                    name="step_c_fail",
                    fn=lambda _c: (_ for _ in ()).throw(RuntimeError("boom")),
                    depends_on=("step_b",),
                ),
            ],
        )
        res = eng2.run_dag("lifo_test")
        self.assertEqual(res["failed_node"], "step_c_fail")
        self.assertEqual(rolled_back, ["step_b", "step_a"])
        self.assertEqual(res["compensated_nodes"], ["step_b", "step_a"])

    def test_unified_ledger_persistence_vault_parity_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="juniorhome_agi_ledger_") as td:
            lpath = Path(td) / "inference_ledger.jsonl"
            dag = goldend_agi_workflow.run_goldend_agi_dag(
                workflow="goldend_math_parity",
                ledger_path=lpath,
            )
            self.assertTrue(dag["ok"])
            self.assertTrue(lpath.is_file())
            rows = [json.loads(ln) for ln in lpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 5)

            # Verify under unified inference chain AND Obsidian vault verify_close_chain
            v_inf = obsidian_ledger.verify_inference_chain(rows)
            self.assertTrue(v_inf["ok"])
            v_vault = osai_vault.verify_close_chain(lpath)
            self.assertTrue(v_vault["ok"])
            self.assertEqual(v_vault["entries"], 5)

            # Tamper detection
            tampered = [dict(r) for r in rows]
            tampered[2]["payload"] = "tampered_payload"
            v_bad = obsidian_ledger.verify_inference_chain(tampered)
            self.assertFalse(v_bad["ok"])
            self.assertEqual(v_bad["broken_at"], 2)

            # Flag invariant tamper detection
            tampered_flag = [dict(r) for r in rows]
            tampered_flag[0]["model_pull"] = True
            v_flag = obsidian_ledger.verify_inference_chain(tampered_flag)
            self.assertFalse(v_flag["ok"])
            self.assertEqual(v_flag["error"], "invariant_violation")

    def test_cli_flags(self) -> None:
        for flag in ("--status", "--ladder", "--selftest"):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "ports" / "goldend_agi_workflow.py"), flag],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI {flag} failed: {proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["protocol"], "goldend-osai-omega/1")


if __name__ == "__main__":
    unittest.main()
