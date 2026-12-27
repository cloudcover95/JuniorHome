#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""ports/telemetry_rail.py read-only trit score receipt == GET /api/trit/status == trinity_trit_score."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.ui import desktop_server  # noqa: E402
from ports import mcp_os_mce_rail, telemetry_rail  # noqa: E402


class TelemetryTritReceiptTests(unittest.TestCase):
    def test_receipt_payload_identical_to_builder_and_mcp(self):
        rec = telemetry_rail.trit_score_receipt()
        self.assertEqual(rec["payload"], desktop_server.build_trit_status())
        self.assertEqual(rec["payload"], mcp_os_mce_rail.call_mcp_tool("trinity_trit_score"))
        self.assertIs(rec["read_only"], True)
        self.assertEqual(rec["route"], "/api/trit/status")
        self.assertEqual(rec["mcp_tool"], "trinity_trit_score")
        self.assertEqual(rec["protocol"], "goldend-osai-omega/1")
        self.assertEqual(rec["rate"], 0.05)
        self.assertEqual(rec["bind"], "127.0.0.1")
        self.assertIs(rec["hid_on_equity"], False)
        self.assertIs(rec["sea_slot_present"], True)
        self.assertEqual(rec["lines"], rec["payload"]["telemetry_lines"])
        self.assertEqual(len(rec["lines"]), 2)
        for line in rec["lines"]:
            self.assertTrue(line.startswith("trit_score "), line)

    def test_runtime_counts_from_registry(self):
        rec = telemetry_rail.trit_score_receipt()
        self.assertEqual(
            {k: rec["runtimes"][k] for k in ("vault", "media", "notes", "stock", "cad", "os")},
            {"vault": 4, "media": 3, "notes": 4, "stock": 3, "cad": 3, "os": 11},
        )

    def test_receipt_source_canonical(self):
        rec = telemetry_rail.trit_score_receipt()
        self.assertIn(
            rec["source"],
            ("kernel/bench/trit_desktop_payload.py", "kernel/bench/trit_score_filter.py (fallback)"),
        )

    def test_cli_trit_score_flag(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run(
            [sys.executable, str(REPO_ROOT / "ports" / "telemetry_rail.py"), "--trit-score"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout), json.loads(json.dumps(telemetry_rail.trit_score_receipt())))

    def test_once_snapshot_shape_unchanged(self):
        snap = telemetry_rail.TelemetryEngine().sample_once()
        self.assertNotIn("trit_score_receipt", snap)
        self.assertIn("trit_score", snap)
        self.assertIn("quant", snap)


if __name__ == "__main__":
    unittest.main()
