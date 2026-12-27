#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unit tests for ports/mcp_os_mce_rail.py."""
from __future__ import annotations

import unittest

from ports import mcp_os_mce_rail


class McpOsMceRailTests(unittest.TestCase):
    def test_mcp_tools_schema_and_dispatch(self) -> None:
        tools = mcp_os_mce_rail.as_mcp_tools()
        names = [t["name"] for t in tools]
        self.assertEqual(len(tools), 15)
        self.assertIn("trinity_horizon_pack80_status", names)
        self.assertIn("trinity_pack84_status", names)
        self.assertIn("trinity_hardware_layer_status", names)  # + trinity_trit_score + trinity_tritpack_status + trinity_protocol_status
        self.assertIn("trinity_tritpack_status", names)
        self.assertIn("trinity_protocol_status", names)
        self.assertIn("trinity_compute_probe", names)
        self.assertIn("trinity_compute_parity", names)
        self.assertIn("trinity_junioros_gate", names)
        self.assertIn("trinity_juniormce_cycle", names)
        self.assertIn("trinity_status", names)
        self.assertIn("trinity_goldend_agi_run", names)

        for name in ("trinity_compute_probe", "trinity_compute_parity", "trinity_junioros_gate", "trinity_goldend_agi_run"):
            res = mcp_os_mce_rail.call_mcp_tool(name)
            self.assertTrue(res["ok"], f"{name} failed")
            self.assertEqual(res["protocol"], "goldend-osai-omega/1")
            self.assertTrue(res["userspace_only"])
            self.assertFalse(res["bios_kernel_boot"])

        with self.assertRaises(ValueError):
            mcp_os_mce_rail.call_mcp_tool("trinity_nonexistent")

    def test_junior_mcp_pillar(self) -> None:
        res = mcp_os_mce_rail.probe_junior_mcp()
        self.assertTrue(res["ok"])
        self.assertEqual(res["pillar"], "junior_mcp")
        self.assertGreater(res["trit_mcp_tools"], 0)
        self.assertGreater(res["activepieces_mcp_tools"], 0)
        self.assertEqual(res["trinity_mcp_tool_count"], 15)  # + trinity_trit_score + trinity_tritpack_status + trinity_protocol_status
        self.assertEqual(len(res["close"]), 16)

    def test_junior_os_pillar_honest_boundary(self) -> None:
        res = mcp_os_mce_rail.probe_junior_os()
        self.assertTrue(res["ok"])
        self.assertEqual(res["pillar"], "junior_os")
        self.assertTrue(res["control_gate_ready"])
        self.assertTrue(res["negative_capability_ok"])
        kb = res["kernel_boundary"]
        self.assertTrue(kb["userspace_only"])
        self.assertFalse(kb["bios_kernel_boot"])
        self.assertFalse(kb["bios_kernel_v00_ready"])
        self.assertFalse(kb["vmlinuz"])
        self.assertFalse(kb["iso"])

    def test_junior_mce_pillar_and_landsea(self) -> None:
        res = mcp_os_mce_rail.probe_junior_mce(prefer_federated=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["pillar"], "junior_mce")
        self.assertTrue(res["flagstaff_6vote"]["ok"])
        self.assertTrue(res["mce_contract"]["flagstaff_and_pass"])
        self.assertTrue(res["landsea"]["ok"])
        self.assertEqual(res["landsea"]["winner"], "Touring")
        self.assertAlmostEqual(float(res["landsea"]["terminal_speed_ms"]), 7.8802, places=3)

    def test_trinity_status_and_cycle_deterministic(self) -> None:
        c1 = mcp_os_mce_rail.run_trinity_cycle(prefer_federated=True)
        c2 = mcp_os_mce_rail.run_trinity_cycle(prefer_federated=True)
        self.assertTrue(c1["ok"])
        self.assertEqual(c1["close"], c2["close"])
        self.assertEqual(c1["protocol"], "goldend-osai-omega/1")
        self.assertEqual(c1["rate"], 0.05)
        self.assertEqual(c1["bind"], "127.0.0.1")
        self.assertTrue(c1["parity"]["ok"])
        self.assertTrue(all(c1["pillars"].values()))

    def test_trinity_protocol_status_tool(self) -> None:
        from kernel.ui import desktop_server

        res = mcp_os_mce_rail.call_mcp_tool("trinity_protocol_status")
        expected = desktop_server.build_protocol_status()
        self.assertTrue(res["ok"])
        self.assertEqual(res["route"], "/api/protocol/status")
        self.assertEqual(res["protocol"], "goldend-osai-omega/1")
        self.assertIs(res["read_only"], True)
        self.assertIs(res["model_pull"], False)
        self.assertIs(res["no_svd"], True)
        self.assertIs(res["envelope_source"]["dynamic_import"], True)
        self.assertIs(res["identity_drift"]["flagged"], False)
        self.assertEqual(res["close"], expected["close"])

    def test_selftest(self) -> None:
        st = mcp_os_mce_rail.run_selftest()
        self.assertTrue(st["ok"])


if __name__ == "__main__":
    unittest.main()
