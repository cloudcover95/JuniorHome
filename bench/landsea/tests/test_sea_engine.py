#!/usr/bin/env python3
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # bench/
from landsea.sea_engine import (  # noqa: E402
    BASELINE, buoyancy_accel, drag_accel, koirig_parity, run_sea_mission,
    selftest, terminal_speed)
from landsea.sim import DT, SeaCraft, forward, steer_from_keys  # noqa: E402


class TestSeaEngine(unittest.TestCase):
    def test_baseline_exact(self):
        r = run_sea_mission()
        self.assertEqual(r["capture_tick"], 561)
        self.assertEqual(r["score"], 427.9377)
        self.assertEqual(r["delta_ticks_vs_baseline"], 0)
        self.assertEqual(BASELINE, {"capture_tick": 561, "score": 427.9377})
        self.assertEqual(r["sampler"], {"n": 18, "valid": 18, "invalid": 0,
                                        "max_abs_y": 0.0, "max_abs_vy": 0.0,
                                        "mean_speed": 6.597355})
        self.assertEqual(r["recovery"]["events"], [])

    def test_a_left_dt(self):
        self.assertEqual(steer_from_keys(True, False), 1)
        self.assertEqual(steer_from_keys(False, True), -1)
        self.assertAlmostEqual(DT, 1 / 60)
        c = SeaCraft(); c.speed = 4.0
        for _ in range(60):
            c.step(1, 1, DT)
        self.assertGreater(c.pose.yaw, 0)
        self.assertLess(forward(c.pose.yaw)[0], 0)  # nose screen-left

    def test_hydro_analytic(self):
        self.assertAlmostEqual(terminal_speed(), 7.880168, places=6)
        c = SeaCraft(); c.speed = terminal_speed()
        # thrust 4.0 exactly balances drag at terminal speed
        self.assertAlmostEqual(4.0 + drag_accel(c), 0.0, places=9)
        c.pose.y, c.vy = 0.5, 0.0
        self.assertEqual(buoyancy_accel(c), -9.0)  # -18*0.5
        for _ in range(600):
            c.step(0, 0, DT)
        self.assertLess(abs(c.pose.y), 0.01)  # buoyancy settles
        drift = SeaCraft(current=(0.3, 0.0))
        for _ in range(3600):
            drift.step(0, 0, DT)
        self.assertAlmostEqual(drift.pose.x, 18.0, places=6)  # current only

    def test_disturbance_recovery_cost(self):
        r = run_sea_mission(disturb_tick=180, disturb_y=0.8, disturb_vy=2.5)
        self.assertTrue(r["ok"])
        self.assertEqual([e["event"] for e in r["recovery"]["events"]],
                         ["recover_start", "recover_settled"])
        self.assertEqual(r["recovery"]["events"][1]["duration_ticks"], 72)
        self.assertEqual(r["capture_tick"], 622)
        self.assertEqual(r["delta_ticks_vs_baseline"], 61)
        self.assertEqual(r["score"], 365.8567)
        self.assertEqual(r["sampler"]["invalid"], 2)
        self.assertEqual(r["sampler"]["valid"], 18)
        self.assertEqual(r["recovery"]["final_state"], "cruise")

    def test_receipts_determinism_flags(self):
        a, b = run_sea_mission(), run_sea_mission()
        self.assertEqual(a, b)
        self.assertTrue(a["receipts"]["verify"])
        self.assertEqual(a["protocol"], "goldend-osai-omega/1")
        self.assertEqual(a["rate"], 0.05)
        self.assertEqual(a["bind"], "127.0.0.1")
        self.assertFalse(any(a["flags"].values()))

    def test_koirig_parity_measured(self):
        p = koirig_parity()
        self.assertTrue(p["measured"])
        for k in ("dt_equal", "dt_cap_equal", "turn_equal",
                  "max_speed_equal", "steer_matches_sim"):
            self.assertTrue(p[k], k)
        self.assertEqual((p["steer_A"], p["steer_D"]), (1, -1))
        self.assertLess(p["koirig_A_forward_x"], 0)  # A = left there too
        # Koirig sea drag parity fixed 2026-12-26 (was divergence 2.123548).
        self.assertAlmostEqual(p["speed_divergence"], 0.0, places=9)
        self.assertAlmostEqual(p["sea_speed_600t"], 7.867285, places=6)
        # Step-for-step mixed script (reverse/coast/steer/current/buoyancy).
        self.assertTrue(p["ok"])
        self.assertEqual(p["mixed_ticks"], 390)
        self.assertEqual(p["mixed_max_dev"], 0.0)
        self.assertEqual(p["mixed_final"], {"x": 11.993137, "z": -4.458498,
                                            "yaw": 1.417464, "speed": 0.176383})
        self.assertNotIn("x0.1", p["note"])

    def test_selftest(self):
        self.assertTrue(selftest()["ok"])
        self.assertTrue(math.isfinite(terminal_speed()))


    def test_sea_tools(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from tools import TOOL_SCHEMA, LandSeaTools
        self.assertEqual(len(TOOL_SCHEMA), 12)
        t = LandSeaTools()
        m = t.dispatch("sea_mission")
        self.assertEqual((m["capture_tick"], m["score"]), (561, 427.9377))
        self.assertTrue(m["receipts"]["verify"]); self.assertIn("receipt", m)
        d = t.dispatch("sea_mission", {"disturb_tick": 180, "disturb_y": 0.8,
                                       "disturb_vy": 2.5})
        self.assertEqual(d["capture_tick"], 622)
        p = t.dispatch("sea_koirig_parity")
        self.assertTrue(p["ok"]); self.assertEqual(p["mixed_max_dev"], 0.0)
        self.assertFalse(any(p["flags"].values()))
        for bad in ({"disturb_tick": 0}, {"disturb_tick": True},
                    {"disturb_y": float("nan")}, {"disturb_vy": 99}):
            with self.assertRaises(ValueError):
                t.dispatch("sea_mission", bad)


if __name__ == "__main__":
    unittest.main()
