#!/usr/bin/env python3
"""Tests for ports/landsea_bridge.py (JuniorLand vs JuniorSea span)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ports import landsea_bridge as lb  # noqa: E402
from ports import telemetry_rail as tr  # noqa: E402


class LandSeaBridgeTests(unittest.TestCase):
    def test_land_receipt_is_land(self):
        r = lb.land_step()
        self.assertEqual(r["kingdom"], "Land")
        self.assertEqual(r["vehicle"], "JuniorLandTouring")
        self.assertEqual(r["edge"], "bounded_local_host")
        self.assertIn(r["engine"], ("c11", "python"))
        self.assertEqual(r["terrain_engine"], "python")
        self.assertEqual(sorted(r["slots"].values()), [5, 7, 20])
        self.assertEqual(len(r["close"]), 16)

    def test_sea_receipt_is_sea(self):
        r = lb.sea_step()
        self.assertEqual(r["kingdom"], "Sea")
        self.assertEqual(r["vessel"], "SeaCraft")
        self.assertEqual(r["transport"], "telemetry_sse_stream")
        self.assertEqual(sorted(r["slots"].values()), [10, 11, 12, 13, 14, 19])
        self.assertLess(abs(r["buoyancy_offset"]), 0.05)

    def test_deterministic(self):
        self.assertEqual(lb.span_receipt(), lb.span_receipt())
        self.assertEqual(lb.land_step(), lb.land_step())

    def test_span_mediated_and_chained(self):
        s = lb.span_receipt()
        self.assertTrue(s["mce_bridge_mediated"])
        self.assertEqual(s["kingdom"], "LandxSea/MCE")
        self.assertEqual(s["sea"]["prev"], s["land"]["close"])
        self.assertEqual(s["land_tip"], s["land"]["close"])
        self.assertEqual(s["sea_tip"], s["sea"]["close"])
        combined = bytes.fromhex(s["land"]["i2s_hex"]) + bytes.fromhex(s["sea"]["i2s_hex"])
        span_prev = lb.canonical_close(s["land_tip"], s["sea_tip"].encode(), "land_sea_pair")
        self.assertEqual(s["close"], lb.canonical_close(span_prev, combined, s["note"]))

    def test_pin_formula_and_invariants(self):
        s = lb.span_receipt()
        self.assertEqual(s["pin"], hashlib.sha256(b"landsea|span|land_x_sea").hexdigest()[:16])
        self.assertEqual(lb.pin("a", "b", "c"), hashlib.sha256(b"a|b|c").hexdigest()[:16])
        self.assertEqual(s["protocol"], "goldend-osai-omega/1")
        self.assertEqual(s["rate"], 0.05)
        self.assertEqual(s["bind"], "127.0.0.1")
        self.assertTrue(s["userspace_only"])
        self.assertTrue(s["flags"]["paper"])
        self.assertFalse(any(v for k, v in s["flags"].items() if k != "paper"))

    def test_loopback_rejects_wildcard(self):
        self.assertEqual(lb.require_loopback("127.0.0.1"), "127.0.0.1")
        for bad in ("0.0.0.0", "localhost", "192.168.0.2"):
            with self.assertRaises(ValueError):
                lb.require_loopback(bad)

    def test_trit_validation_and_packing(self):
        self.assertEqual(lb.pack_trits([0, 1, -1, 0]), "24")
        with self.assertRaises(ValueError):
            lb.land_step([1, 2], [0, 0])
        with self.assertRaises(ValueError):
            lb.sea_step([1], [0, 1])

    def test_sea_drift_lowers_trit(self):
        calm = lb.sea_step(current=(0.0, 0.0))
        strong = lb.sea_step(current=(1.5, 0.0))
        self.assertEqual(calm["drift_trit"], 1)
        self.assertEqual(strong["drift_trit"], -1)
        self.assertNotEqual(calm["close"], strong["close"])

    def test_span_check_passes(self):
        res = lb.span_check()
        self.assertTrue(res["ok"], res["checks"])

    def test_cli(self):
        for flag in ("--selftest", "--span-check", "--federation-check"):
            p = subprocess.run([sys.executable, str(ROOT / "ports" / "landsea_bridge.py"), flag],
                               capture_output=True, text=True, timeout=120, cwd=str(ROOT))
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertTrue(json.loads(p.stdout)["ok"])

    def test_telemetry_hook_additive(self):
        snap = tr.TelemetryEngine().sample_once()
        self.assertEqual(set(snap["planes"]), set(tr.PLANES))
        self.assertEqual(len(snap["quant"]["trits"]), len(tr.PLANES))
        ls = snap["land_sea"]
        self.assertEqual(ls["plane"], "land_sea")
        self.assertIn(ls["status"], tr.STATES)
        self.assertIn(ls["trit"], (-1, 0, 1))
        self.assertEqual(ls["trit"], lb.bridge_telemetry_frame()["trit"])
        self.assertEqual(ls["bind"], "127.0.0.1")
        self.assertIn(ls["federation_mode"], ("standalone", "federated"))
        self.assertTrue(ls["coord_handoff_ok"])
        self.assertEqual(ls["touring_vehicle"], "Touring")
        self.assertEqual(ls["seacraft_vessel"], "SeaCraft")
        self.assertAlmostEqual(ls["terminal_speed_ms"], 7.8802, places=3)

    def test_shoreline_handoff_and_federation_check(self):
        sa1 = lb.shoreline_handoff(prefer_federated=False)
        sa2 = lb.shoreline_handoff(prefer_federated=False)
        self.assertEqual(sa1, sa2)
        self.assertTrue(sa1["ok"])
        self.assertEqual(sa1["mode"], "standalone")
        self.assertEqual(sa1["protocol"], "goldend-osai-omega/1")
        self.assertEqual(sa1["bind"], "127.0.0.1")
        self.assertTrue(sa1["userspace_only"])
        self.assertTrue(sa1["flags"]["paper"])
        self.assertFalse(any(v for k, v in sa1["flags"].items() if k != "paper"))
        ch = sa1["coord_handoff"]
        self.assertTrue(ch["ok"] and ch["key_a_left_ok"] and ch["lidar_ttc_brake_ok"])
        self.assertEqual(ch["land_vehicle"], "Touring")
        self.assertEqual(ch["sea_vehicle"], "SeaCraft")
        self.assertEqual(ch["touring_capture_tick"], 484)
        self.assertEqual(ch["seacraft_capture_tick"], 561)
        self.assertAlmostEqual(ch["terminal_speed_ms"], 7.8802, places=3)
        fc = lb.federation_check()
        self.assertTrue(fc["ok"], fc["checks"])


if __name__ == "__main__":
    unittest.main()
