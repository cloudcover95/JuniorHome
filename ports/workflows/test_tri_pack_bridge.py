# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ports.workflows.tri_pack_bridge import (  # noqa: E402
    NON_REGISTRY_TREES, audit_registry, bridge_non_registry_trees,
    bridge_remainder, compute_stack_status, selftest, verify_chain,
)

LOCKED_FLAGS = ("mint", "socket", "fetch", "model_pull")


class TestTriPackBridge(unittest.TestCase):
    def assertFlagsLocked(self, flags):
        for key in LOCKED_FLAGS:
            self.assertIs(flags[key], False, key)

    def assertBridgedPass(self, bridged):
        for item in bridged:
            self.assertEqual(item["stellations"]["clones"], 10)
            self.assertEqual(len(item["stellations"]["top3_triad"]), 3)
            self.assertTrue(item["viewports"]["ok"])
            self.assertEqual(item["receipt"]["rate"], 0.05)
            self.assertEqual(item["receipt"]["protocol"],
                             "goldend-osai-omega/1")
            self.assertEqual(len(item["receipt"]["close"]), 16)
            self.assertIn("slot=", item["receipt"]["note"])
            self.assertIn("i2s=", item["receipt"]["note"])
            self.assertFlagsLocked(item["receipt"]["flags"])

    def test_audit_counts(self):
        audit = audit_registry()
        self.assertEqual(audit["registry_count"], 25)
        self.assertEqual(audit["live_count"], 19)
        self.assertEqual(len(audit["bound_live"]) + len(audit["remainder_live"]), 19)
        self.assertEqual(audit["non_registry_trees"], list(NON_REGISTRY_TREES))
        self.assertEqual(len(NON_REGISTRY_TREES), 9)

    def test_bridge_chain_and_flags(self):
        result = bridge_remainder()
        self.assertTrue(result["chain_verified"])
        self.assertTrue(verify_chain(result["bridged"]))
        self.assertEqual(result["rate"], 0.05)
        self.assertFlagsLocked(result["flags"])
        self.assertBridgedPass(result["bridged"])

    def test_non_registry_trees_bridge(self):
        result = bridge_non_registry_trees()
        self.assertEqual(result["trees"], list(NON_REGISTRY_TREES))
        self.assertEqual(result["missing_trees"], [])
        self.assertEqual(len(result["bridged"]), 9)
        self.assertTrue(result["chain_verified"])
        self.assertTrue(verify_chain(result["bridged"]))
        self.assertEqual(result["rate"], 0.05)
        self.assertFlagsLocked(result["flags"])
        self.assertBridgedPass(result["bridged"])
        for item in result["bridged"]:
            self.assertEqual(item["runtime"], "os")
            self.assertEqual(item["pin_status"], "pin:probe-only")
            self.assertEqual(item["slot"], f"tree:{item['tree']}")
            self.assertEqual(item["dir"], item["tree"])
            self.assertGreaterEqual(item["py_files"], 1)

    def test_non_registry_deterministic_tip(self):
        self.assertEqual(bridge_non_registry_trees()["chain_tip"],
                         bridge_non_registry_trees()["chain_tip"])

    def test_compute_stack_status_no_network(self):
        stack = compute_stack_status()
        self.assertTrue(stack["ok"])
        self.assertIs(stack["network"], False)
        self.assertIs(stack["write_ledger"], False)
        self.assertEqual(stack["rate"], 0.05)
        self.assertFlagsLocked(stack["flags"])
        tri_pack = stack["tri_pack"]
        self.assertIs(tri_pack["called"], False)
        self.assertIs(tri_pack["probe_skipped"], True)
        self.assertTrue(tri_pack["temporal"]["present"])
        self.assertTrue(tri_pack["activepieces"]["present"])
        self.assertIsNone(tri_pack["temporal"]["reachable"])
        self.assertIsNone(tri_pack["activepieces"]["reachable"])
        self.assertGreater(tri_pack["mcp_toolkit_count"], 0)
        self.assertTrue(tri_pack["pieces"])
        pillars = stack["juniormce"]["pillars"]
        self.assertEqual(set(pillars), {"mesh", "compute", "envelope"})
        self.assertTrue(all(p["ok"] for p in pillars.values()))
        self.assertTrue(stack["juniormce"]["flagstaff_and_pass"])
        self.assertEqual(stack["juniormce"]["votes_passed"], 6)
        self.assertTrue(stack["envelope"]["present"])
        self.assertTrue(stack["envelope"]["all_negative_tests_pass"])
        self.assertEqual(stack["envelope"]["blocked_verified_count"],
                         stack["envelope"]["blocked_total"])
        self.assertTrue(stack["governor"]["present"])
        self.assertTrue(stack["governor"]["governor_state"])
        self.assertEqual(len(stack["close"]), 16)
        self.assertIn("network=0", stack["note"])
        self.assertIn("rate=0.05", stack["note"])

    def test_selftest_deterministic_tip(self):
        first, second = selftest(), selftest()
        self.assertTrue(first["ok"])
        self.assertEqual(first["chain_tip"], second["chain_tip"])
        self.assertEqual(first["non_registry_chain_tip"],
                         second["non_registry_chain_tip"])
        self.assertTrue(first["chain_verified"])
        self.assertTrue(first["non_registry_chain_verified"])
        self.assertEqual(first["non_registry_bridged"], 9)
        self.assertTrue(first["compute_stack"]["ok"])
        self.assertIs(first["compute_stack"]["network"], False)
        self.assertFlagsLocked(first["flags"])


if __name__ == "__main__":
    unittest.main()
