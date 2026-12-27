#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Unit tests for Activepieces pin_registry + land_pin + sea_domain + trit_score piece, MCP export, and quant-window guard."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ports.workflows.activepieces_trit_flows import ActivepiecesTritHub  # noqa: E402


class TestActivepiecesPinFlows(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self.hub = ActivepiecesTritHub(mesh_dir=root / "m", vault_dir=root / "v", write_ledger=False)

    def tearDown(self):
        self._td.cleanup()

    def test_piece_and_mcp_tools_registered(self):
        self.assertIn("piece:pin-registry-envelope", self.hub.pieces)
        names = {t["name"] for t in self.hub.as_mcp_tools()}
        self.assertIn("ap_flow_pin_registry_land_sea_envelope", names)
        self.assertIn("ap_flow_pin_registry_quant_guarded_score", names)
        self.assertIn("ap_piece_pin_registry_envelope", names)

    def test_read_only_pin_envelope_mcp_tool_and_flow(self):
        piece_res = self.hub.call_mcp_tool("ap_piece_pin_registry_envelope", {"domain": "land"})
        self.assertIs(piece_res["ok"], True)
        self.assertIs(piece_res["read_only"], True)
        self.assertEqual(piece_res["pin_registry"]["module_count"], 25)
        self.assertIs(piece_res["pin_registry"]["sea_slot_present"], False)
        self.assertEqual(piece_res["land_pin"]["slot"], 17)
        self.assertIs(piece_res["land_pin"]["canonical_i2s_parity"], True)
        self.assertIs(piece_res["sea_domain"]["registry_slot"], False)
        self.assertIs(piece_res["trit_score"]["ok"], True)

        flow_res = self.hub.call_mcp_tool("ap_flow_pin_registry_land_sea_envelope", {"et_hhmm": "07:30"})
        self.assertIs(flow_res["ok"], True)
        self.assertEqual(len(flow_res["steps"]), 4)

    def test_quant_window_guard_enforced_when_touches_quant(self):
        blocked = self.hub.call_mcp_tool("ap_flow_pin_registry_quant_guarded_score", {"et_hhmm": "07:30"})
        self.assertIs(blocked["ok"], False)
        self.assertIn("quant_window", blocked["blocked_reason"])

        allowed = self.hub.call_mcp_tool("ap_flow_pin_registry_quant_guarded_score", {"et_hhmm": "10:15"})
        self.assertIs(allowed["ok"], True)
        self.assertEqual(len(allowed["steps"]), 3)


if __name__ == "__main__":
    unittest.main()
