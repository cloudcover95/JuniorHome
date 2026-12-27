#!/usr/bin/env python3
"""Land vs Sea trit-pack interconnect: deterministic, roundtrip-exact."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tritpack_interconnect import run_interconnect, selftest
from tools import LandSeaTools, TOOL_SCHEMA

class TritpackInterconnect(unittest.TestCase):
    def test_deterministic_roundtrip(self):
        a, b = run_interconnect(), run_interconnect()
        self.assertEqual(a["trit_pack"], b["trit_pack"])
        self.assertEqual(a["samples"], b["samples"])
        self.assertEqual((a["ticks"], len(a["samples"])), (600, 20))
        self.assertEqual(a["trit_pack"]["trits"], 160)
        self.assertTrue(a["trit_pack"]["roundtrip_exact"])
        self.assertTrue(a["receipts"]["verify"])
        self.assertEqual(a["receipts"]["entries"], 21)
        self.assertTrue(all(v is False for v in a["flags"].values()))
    def test_layout_bytes(self):
        d = run_interconnect()["trit_pack"]
        self.assertEqual(d["bytes"], {"i2s": 40, "base243": 32, "bitcos": 31})
        self.assertEqual(d["layout"]["format"], "bitcos")  # z=0.46875 > 0.40
    def test_tool_dispatch_and_schema(self):
        self.assertIn("coord_tritpack_interconnect",
                      [t["name"] for t in TOOL_SCHEMA])
        d = LandSeaTools().dispatch("coord_tritpack_interconnect")
        self.assertEqual(d["desktop_endpoint"], "/api/mce/land-sea/tritpack")
    def test_selftest(self):
        self.assertTrue(selftest()["ok"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
