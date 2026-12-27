#!/usr/bin/env python3
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import DT, JuniorLandTouring, Pose, SeaCraft, forward, steer_from_keys  # noqa: E402
from versus import VersusMatch, heading_steer, run_match  # noqa: E402


class TestVersus(unittest.TestCase):
    def test_determinism(self):
        self.assertEqual(run_match(), run_match())

    def test_a_is_left_both_teams(self):
        for cls in (JuniorLandTouring, SeaCraft):
            craft = cls(); craft.speed = 4.0
            for _ in range(60):
                craft.step(1, steer_from_keys(True, False), DT)
            self.assertGreater(craft.pose.yaw, 0)
            self.assertLess(forward(craft.pose.yaw)[0], 0)
        # Controller: target to the left needs A (+1), right needs D (-1).
        self.assertEqual(heading_steer(Pose(), (-10.0, -10.0)), 1)
        self.assertEqual(heading_steer(Pose(), (10.0, -10.0)), -1)
        self.assertEqual(heading_steer(Pose(), (0.0, -10.0)), 0)

    def test_scoring_sane(self):
        r = run_match()
        self.assertTrue(r["ok"])
        self.assertTrue(r["coop_complete"])
        self.assertIn(r["winner"], ("land", "sea", "draw"))
        for team in ("land", "sea"):
            s = r[team]
            self.assertIsNotNone(s["capture_tick"])
            self.assertLessEqual(s["capture_tick"], r["ticks"])
            self.assertGreater(s["score"], 0)
            self.assertGreaterEqual(s["max_cross_track"],
                                    s["mean_cross_track"])
            self.assertGreater(s["receipts"], 0)
        winner_tick = r[r["winner"]]["capture_tick"] \
            if r["winner"] in ("land", "sea") else None
        if winner_tick is not None:
            other = "sea" if r["winner"] == "land" else "land"
            self.assertLess(winner_tick, r[other]["capture_tick"])

    def test_chains_verify_and_tamper_detected(self):
        match = VersusMatch()
        result = match.run()
        for chain in (match.land_receipts, match.sea_receipts,
                      match.coord_receipts):
            self.assertTrue(chain.verify())
            self.assertTrue(all(e["protocol"] == "goldend-osai-omega/1"
                                and e["rate"] == 0.05
                                and e["model_pull"] is False
                                and e["votes_passed"] == 6
                                for e in chain.entries))
        self.assertEqual(result["chain_tip"], match.coord_receipts.tip)
        tampered = copy.deepcopy(match.land_receipts)
        tampered.entries[0]["data"]["tick"] = 999999
        self.assertFalse(tampered.verify())
        # Composite binds both team tips.
        composite = match.coord_receipts.entries[-1]["data"]
        self.assertEqual(composite["land_tip"], match.land_receipts.tip)
        self.assertEqual(composite["sea_tip"], match.sea_receipts.tip)


if __name__ == "__main__":
    unittest.main()
