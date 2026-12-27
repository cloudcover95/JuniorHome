import unittest
#!/usr/bin/env python3
import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from land_terrain import Terrain, JuniorLandTouringTerrain, fabrication_plan, koirig_parity, run_course, selftest
from sim import DT, JuniorLandTouring, Pose, steer_from_keys
from tools import TOOL_SCHEMA, LandSeaTools

class TestLandTerrain(unittest.TestCase):
    def test_flat_reproduces_baseline_484(self):
        r = run_course(Terrain(amplitude=0.0))
        self.assertEqual((r["capture_tick"], r["score"]), (484, 513.1583))
        self.assertTrue(r["verify"]); self.assertEqual(r["sensors"]["traction_mu"], 1.0)
    def test_flat_tick_for_tick_juniorland_touring_a_left(self):
        a, b = JuniorLandTouring(), JuniorLandTouringTerrain(terrain=Terrain(amplitude=0.0))
        for th, st in [(1, steer_from_keys(True, False))]*120 + [(1, -1)]*60:
            a.step(th, st, DT); b.step(th, st, DT)
            self.assertEqual((a.pose.x, a.pose.z, a.pose.yaw, a.speed),
                             (b.pose.x, b.pose.z, b.pose.yaw, b.speed))
        self.assertGreater(b.pose.yaw, -1.7)  # A phase yawed left (+), D partly back
    def test_terrain_costs_ticks_deterministic_receipts(self):
        r, again = run_course(Terrain()), run_course(Terrain())
        self.assertEqual(r, again); self.assertTrue(r["verify"])
        self.assertGreater(r["capture_tick"], 484); self.assertLess(r["score"], 513.1583)
        self.assertTrue(0.35 <= r["sensors"]["traction_mu"] <= 1.0)
    def test_gradient_matches_finite_difference(self):
        t, eps = Terrain(), 1e-6
        gx, gz = t.gradient(3.0, -7.0)
        self.assertAlmostEqual(gx, (t.height(3+eps,-7)-t.height(3-eps,-7))/(2*eps), places=5)
        self.assertAlmostEqual(gz, (t.height(3,-7+eps)-t.height(3,-7-eps))/(2*eps), places=5)
    def test_sensors_left_right_mirror_on_flat(self):
        s = JuniorLandTouringTerrain(terrain=Terrain(amplitude=0.0)).sensors()
        self.assertEqual((s["h_left_2m"], s["h_right_2m"], s["obstacle_trit"]), (0.0, 0.0, 0))
    def test_fabrication_dry_run_deterministic_flags_false(self):
        f, g = fabrication_plan(Terrain()), fabrication_plan(Terrain())
        self.assertEqual(f, g); self.assertTrue(f["dry_run"])
        self.assertFalse(any(f["flags"].values())); self.assertEqual(len(f["gcode_sha256"]), 64)
        self.assertGreater(f["layers"], 1)
    def test_koirig_parity_and_selftest(self):
        p = koirig_parity(); self.assertTrue(p["ok"]); self.assertTrue(selftest()["ok"])
        if p["source"] != "constants":  # step-for-step, not constants-only
            self.assertEqual((p["step_ticks"], p["step_max_dev"], p["step_match"]), (390, 0.0, True))
    def test_terrain_tools_baseline_and_receipts(self):
        t = LandSeaTools()
        flat = t.dispatch("land_terrain_course", {"amplitude": 0})
        self.assertEqual((flat["capture_tick"], flat["score"]), (484, 513.1583))
        hill = t.dispatch("land_terrain_course", {})
        self.assertEqual((hill["capture_tick"], hill["score"], hill["course_tip"]),
                         (491, 506.2482, "6cbeacaf6dd0fad9"))
        s = t.dispatch("land_terrain_sensors", {"amplitude": 0})
        self.assertEqual((s["sensors"]["traction_mu"], s["sensors"]["grade"]), (1.0, 0.0))
        f = t.dispatch("land_fabrication_plan", {})
        self.assertTrue(f["dry_run"]); self.assertEqual(f["layers"], 108)
        self.assertFalse(any(f["flags"].values()))
        self.assertTrue(t.dispatch("coord_receipts")["land"]["verify"])
        self.assertEqual(len(t.land_receipts.entries), 3)  # sensors read-only
    def test_terrain_tools_validation_and_mcp_sync(self):
        t = LandSeaTools()
        for name, args in [("land_terrain_course", {"amplitude": 99}),
                           ("land_terrain_sensors", {"wavelength": 1}),
                           ("land_fabrication_plan", {"grid": 1000}),
                           ("land_fabrication_plan", {"scale": float("nan")})]:
            with self.assertRaises(ValueError): t.dispatch(name, args)
        mcp = json.loads((Path(__file__).resolve().parents[1] / "mcp_tools.json").read_text())
        self.assertEqual(mcp["tools"], TOOL_SCHEMA)
        self.assertEqual(mcp["bind"], "127.0.0.1"); self.assertFalse(any(mcp["flags"].values()))
    def test_trit_validation(self):
        with self.assertRaises(AssertionError):
            JuniorLandTouringTerrain().step(2, 0, DT)

if __name__ == "__main__":
    unittest.main()


class TestTouringRename(unittest.TestCase):
    def test_touring_alias_compat(self):
        from sim import JuniorLandTouring
        from land_terrain import JuniorLandTouringTerrain, TerrainRover
        self.assertEqual(JuniorLandTouring.__name__, "JuniorLandTouring")
        self.assertIs(TerrainRover, JuniorLandTouringTerrain)
