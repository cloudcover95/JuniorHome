"""Unit tests for Milestone 70 / Pack 70 Inference & TritPack ecosystem wiring:
telemetry_rail (--tritpack / tritpack_span / tritpack_receipt),
mcp_os_mce_rail (trinity_tritpack_status),
temporal_trit_durable (run_tritpack_durable_check), and
activepieces_trit_flows (tritpack_parity_status / ap_flow_tritpack_parity_status).
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.ui import desktop_server
from ports import mcp_os_mce_rail, telemetry_rail
from ports.workflows import activepieces_trit_flows, temporal_trit_durable


class TritpackEcosystemWiringTests(unittest.TestCase):
    def test_telemetry_tritpack_span_receipt_and_cli(self) -> None:
        direct = desktop_server.build_tritpack_status()
        span = telemetry_rail.tritpack_span()
        self.assertEqual(span["plane"], "tritpack")
        self.assertEqual(span["status"], "ok")
        self.assertEqual(span["trit"], 1)
        self.assertEqual(span["c_kernel_owner"], "goldend")
        self.assertFalse(span["sea_slot_present"])
        self.assertFalse(span["slot26_present"])
        self.assertEqual(span["land_close"], "8328162180324b3d")
        self.assertEqual(span["sea_close"], "a310437101d52562")

        receipt = telemetry_rail.tritpack_receipt()
        self.assertTrue(receipt["ok"])
        self.assertTrue(receipt["read_only"])
        self.assertEqual(receipt["route"], "/api/tritpack/status")
        self.assertEqual(receipt["mcp_tool"], "trinity_tritpack_status")
        self.assertEqual(receipt["modules"], 25)
        self.assertFalse(receipt["hid_on_equity"])
        self.assertFalse(receipt["watts_measured"])
        self.assertEqual(receipt["payload"], direct)

        # Existing 4-plane shape remains untouched when sampling
        with tempfile.TemporaryDirectory() as td:
            eng = telemetry_rail.TelemetryEngine(
                interval=0.05,
                history_path=Path(td) / "alerts.jsonl",
                ledger_path=Path(td) / "ledger.jsonl",
            )
            snap = eng.sample_once()
            self.assertEqual(tuple(snap["planes"].keys()), telemetry_rail.PLANES)
            self.assertIn("tritpack", snap)
            self.assertEqual(snap["tritpack"]["plane"], "tritpack")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = telemetry_rail.main(["--tritpack"])
        self.assertEqual(rc, 0)
        cli_out = json.loads(buf.getvalue())
        self.assertTrue(cli_out["ok"])
        self.assertEqual(cli_out["route"], "/api/tritpack/status")
        self.assertEqual(cli_out["payload"]["pin_registry"]["modules"], 25)

    def test_mcp_trinity_tritpack_status_read_only_and_closed(self) -> None:
        tools = {t["name"]: t for t in mcp_os_mce_rail.as_mcp_tools()}
        self.assertIn("trinity_tritpack_status", tools)
        self.assertTrue(tools["trinity_tritpack_status"]["annotations"]["readOnlyHint"])

        res = mcp_os_mce_rail.call_mcp_tool("trinity_tritpack_status")
        direct = desktop_server.build_tritpack_status()
        self.assertTrue(res["ok"])
        self.assertEqual(res["route"], "/api/tritpack/status")
        self.assertEqual(len(res["close"]), 16)
        self.assertTrue(all(c in "0123456789abcdef" for c in res["close"]))
        for key in ("pin_registry", "trit_score_filter", "landsea_c_accelerator", "envelope_placement"):
            self.assertEqual(res[key], direct[key])

    def test_temporal_tritpack_durable_wal_zero_drift_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "temporal_tritpack.sqlite3"
            out = temporal_trit_durable.run_tritpack_durable_check(db)
            self.assertTrue(out["ok"])
            self.assertEqual(out["journal_mode"], "wal")
            self.assertEqual(out["executed_steps"], 4)
            self.assertEqual(out["replayed_steps"], 4)
            self.assertEqual(out["ham_pq_drift"], 0)
            self.assertTrue(out["event_chain_ok"])
            self.assertEqual(len(out["close"]), 16)
            self.assertEqual(out["tritpack_status"]["modules"], 25)
            self.assertFalse(out["tritpack_status"]["sea_slot_present"])
            self.assertFalse(out["tritpack_status"]["slot26_present"])
            self.assertEqual(out["trit_score"]["land_close"], "8328162180324b3d")
            self.assertEqual(out["trit_score"]["sea_close"], "a310437101d52562")

    def test_activepieces_tritpack_parity_flow_and_mcp_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hub = activepieces_trit_flows.ActivepiecesTritHub(
                mesh_dir=root / "mesh",
                vault_dir=root / "vault",
                write_ledger=False,
            )
            self.assertEqual(len(hub.pieces), 9)
            self.assertIn("tritpack_parity_status", hub.flows)
            tool_names = {t["name"] for t in hub.as_mcp_tools()}
            self.assertIn("ap_flow_tritpack_parity_status", tool_names)

            # Non-quant read-only flow succeeds even inside 07:05-09:05 ET quant window
            res = hub.call_mcp_tool("ap_flow_tritpack_parity_status", {"et_hhmm": "07:30"})
            self.assertTrue(res["ok"])
            self.assertEqual(res["flow_id"], "tritpack_parity_status")
            self.assertEqual(len(res["steps"]), 3)
            tp_out = res["steps"][0]["output"]
            self.assertTrue(tp_out["ok"])
            self.assertEqual(tp_out["modules"], 25)
            self.assertFalse(tp_out["sea_slot_present"])
            self.assertFalse(tp_out["slot26_present"])
            self.assertEqual(tp_out["land_close"], "8328162180324b3d")
            self.assertEqual(tp_out["sea_close"], "a310437101d52562")

            # Quant-guarded flow still blocks inside 07:05-09:05 ET
            blocked = hub.run_flow("pin_registry_quant_guarded_score", et_hhmm="07:30")
            self.assertFalse(blocked["ok"])
            self.assertIn("quant_window", blocked.get("blocked_reason", ""))


if __name__ == "__main__":
    unittest.main()
