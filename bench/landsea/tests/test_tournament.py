#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tournament import Tournament, aggregate, run_series, schedule  # noqa: E402
from versus import heading_steer  # noqa: E402
from sim import Pose  # noqa: E402


class TestTournament(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_series()

    def test_determinism(self):
        self.assertEqual(self.result, run_series())

    def test_schedule_varies(self):
        specs = schedule()
        self.assertEqual(len(specs), 9)
        self.assertEqual(sorted({s["current"] for s in specs}), [0.0, 0.3, 0.6])
        self.assertEqual(len({tuple(s["zone"]) for s in specs}), 3)
        self.assertEqual(len({tuple(s["land_start"]) for s in specs}), 3)

    def test_aggregation_math(self):
        matches = self.result["match_results"]
        agg = aggregate(matches)
        self.assertEqual(agg["matches"], 9)
        self.assertEqual(sum(agg["wins"].values()), 9)
        self.assertEqual(agg["wins"], self.result["wins"])
        for team in ("land", "sea"):
            mean = round(sum(m[team]["score"] for m in matches) / 9, 4)
            self.assertEqual(agg[team]["mean_score"], mean)
            self.assertEqual(self.result[team]["mean_score"], mean)
        self.assertEqual(agg["coop_complete"],
                         sum(m["coop_complete"] for m in matches))

    def test_chain_verify_and_tamper(self):
        tourney = Tournament()
        result = tourney.run()
        self.assertTrue(result["ok"])
        self.assertTrue(tourney.coord.verify())
        self.assertEqual(len(tourney.coord.entries), 10)  # 9 matches + series
        series = tourney.coord.entries[-1]
        self.assertEqual(series["action"], "coord_tournament_series")
        self.assertEqual(series["data"]["match_tips"],
                         [m["match_tip"] for m in result["match_results"]])
        tourney.coord.entries[0]["data"]["winner"] = "tampered"
        self.assertFalse(tourney.coord.verify())

    def test_a_is_left(self):
        # Target to screen-left of nose (-Z facing): steer must be +1 (A).
        self.assertEqual(heading_steer(Pose(x=0, z=0, yaw=0), (-10, -10)), 1)
        self.assertEqual(heading_steer(Pose(x=0, z=0, yaw=0), (10, -10)), -1)


if __name__ == "__main__":
    unittest.main()
