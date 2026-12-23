"""Unit and C11 integration tests for Linux kernel infrastructure (linux_probe + trit_mcp flagstaff_gate).

Protocol: goldend-osai-omega/1
Run from JuniorHome root: python3 -m unittest discover -s kernel/tests -t .
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernel.runtimes import linux_probe  # noqa: E402
from kernel.trit_mcp import flagstaff_gate  # noqa: E402


class LinuxProbeTests(unittest.TestCase):
    def test_probe_reports_real_linux_telemetry_and_invariants(self):
        snap = linux_probe.probe()
        self.assertEqual(snap["protocol"], "goldend-osai-omega/1")
        self.assertFalse(snap["hid_on_equity"])
        self.assertFalse(snap["model_pull"])
        self.assertEqual(snap["bind"], "127.0.0.1")
        self.assertGreaterEqual(snap["cpu_count"], 1)
        if snap["system"] == "Linux":
            self.assertIn("MemTotal", snap["meminfo_kb"])
            self.assertGreater(snap["meminfo_kb"]["MemTotal"], 0)
            self.assertIsNotNone(snap["loadavg"])


class FlagstaffGateTests(unittest.TestCase):
    def test_canonical_6vote_passes(self):
        res = flagstaff_gate.evaluate_flagstaff_6vote()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["votes"], [True] * 6)
        self.assertEqual(res["failed"], [])

    def test_each_vote_failure_is_caught(self):
        base = flagstaff_gate.default_config()
        bad = [
            ("protocol", {"protocol": "bad/0"}),
            ("rate", {"rate": 0.25}),
            ("mint", {"mint": True}),
            ("socket", {"socket": True}),
            ("model_pull", {"model_pull": True}),
            ("bind", {"bind": "0.0.0.0"}),
        ]
        for name, patch in bad:
            cfg = dict(base)
            cfg.update(patch)
            res = flagstaff_gate.evaluate_flagstaff_6vote(cfg)
            self.assertFalse(res["ok"], res)
            self.assertEqual(res["status"], "FAIL")
            self.assertEqual(res["passed"], 5)
            self.assertEqual([f["check"] for f in res["failed"]], [name])

    def test_c11_trit_kernel_compile_selftest_and_parity(self):
        res = flagstaff_gate.run_c_trit_selftest()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["selftest_rc"], 0)
        self.assertTrue(res["roundtrip_ok"])
        self.assertTrue(res["parity_ok"])

    def test_jsonrpc_dispatcher(self):
        self.assertEqual(flagstaff_gate.handle_request({"id": 7, "method": "ping"})["result"], "pong")
        fs = flagstaff_gate.handle_request({"id": 8, "method": "flagstaff"})["result"]
        self.assertEqual(fs["status"], "PASS")
        bad_fs = flagstaff_gate.handle_request(
            {"id": 9, "method": "flagstaff", "params": {**flagstaff_gate.default_config(), "mint": True}}
        )["result"]
        self.assertEqual(bad_fs["status"], "FAIL")
        err = flagstaff_gate.handle_request({"id": 10, "method": "unknown_xyz"})
        self.assertEqual(err["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
