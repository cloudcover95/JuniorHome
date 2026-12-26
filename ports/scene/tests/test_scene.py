"""Tests for the scene ports module (2D fight engine and content catalogue).

Protocol: goldend-osai-omega/1
Run from the JuniorHome root:  python3 -m unittest discover -s ports/scene/tests -t .
Every assertion checks real engine state; nothing is stubbed or invented.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "native")):
    if p not in sys.path:
        sys.path.insert(0, p)

_TMP = tempfile.mkdtemp(prefix="jh-scene-test-")
os.environ.setdefault("XDG_DATA_HOME", _TMP)
os.environ["JH_NATIVE_PROFILE"] = "scenetest"

import ports.scene  # noqa: E402
from ports.scene import data, fight  # noqa: E402


def game(**kw):
    c = data.Content()
    args = dict(p1="forge", cpu="vesper", stage="bloomreach", stocks=3, record=False)
    args.update(kw)
    return fight.Game(c, args.pop("p1"), args.pop("cpu"), args.pop("stage"), **args)


class ProtocolAndData(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(ports.scene.PROTOCOL, "goldend-osai-omega/1")

    def test_shipped_roster_and_stages(self):
        c = data.Content()
        self.assertEqual(sorted(c.fighter_ids()), sorted(data.SHIPPED_FIGHTERS))
        self.assertEqual(sorted(c.stages), ["alpine", "bloomreach", "emberfall", "hearth"])
        self.assertEqual(c.errors, [])

    def test_stage_rules_no_walkoffs_walls_hazards(self):
        c = data.Content()
        for sid, st in c.stages.items():
            rules = st.get("rules", {})
            for k in ("walk_offs", "walls", "hazards"):
                self.assertFalse(rules.get(k, False), f"{sid} {k}")

    def test_stage_colors_resolve(self):
        c = data.Content()
        for sid in c.stages:
            cols = c.stage_colors(sid)
            self.assertIn("bg", cols)

    def test_movesets_have_core_moves(self):
        c = data.Content()
        for fid in c.fighter_ids():
            mv = c.moves(fid)
            for m in ("jab", "tilt", "smash"):
                self.assertIn(m, mv, fid)
                self.assertGreater(float(mv[m]["dmg"]), 0)

    def test_kernel_json_loaded(self):
        c = data.Content()
        self.assertIn("fighters", c.kernel)


class Policy(unittest.TestCase):
    def test_policy_scores_intent_only(self):
        d = fight.Policy().describe()
        self.assertEqual(d["role"], "cpu_policy_logits_only")
        self.assertFalse(d["scale_knockback"])

    def test_shipped_policy_absent_uses_ff2d_default(self):
        p = fight.Policy()
        if not p.shipped_meta.get("present"):
            self.assertEqual(p.kind, "ff2d_default")
        lg = p.logits([0] * 16)
        self.assertEqual(len(lg), 8)


class Fight(unittest.TestCase):
    def test_start_state(self):
        g = game()
        self.assertEqual([b.st.stocks for b in g.bodies], [3, 3])
        self.assertEqual([b.st.percent for b in g.bodies], [0, 0])
        self.assertFalse(g.over)

    def test_hit_adds_percent_through_sim(self):
        g = game()
        p, o = g.bodies
        p.st.x, o.st.x, p.st.facing = 0, 12, 1
        g._connect(p, o, "tilt")
        self.assertAlmostEqual(o.st.percent, float(p.moves["tilt"]["dmg"]), places=3)
        self.assertGreater(o.st.hitstun, 0)
        self.assertFalse(o.st.grounded)

    def test_launch_goes_away_from_attacker(self):
        for facing in (1, -1):
            g = game()
            p, o = g.bodies
            p.st.facing = facing
            g._connect(p, o, "smash")
            self.assertGreater(o.st.vx * facing, 0, f"facing {facing}")

    def test_di_is_bounded_per_hit(self):
        # Holding the stick through hitstun must not rotate the launch more than MAX_DI_DEG.
        g = game()
        p, o = g.bodies
        p.st.x, o.st.x, p.st.facing = 0, 12, 1
        o.st.percent = 100
        g._connect(p, o, "smash")
        launch = math.degrees(math.atan2(o.st.vy, o.st.vx))
        orig = fight.Game.cpu_input
        fight.Game.cpu_input = lambda self, b: fight.Input(x=-1)
        try:
            worst = 0.0
            for _ in range(40):
                if o.st.hitstun <= 0:
                    break
                g.step(fight.Input())
                if o.st.hitstun > 0 and math.hypot(o.st.vx, o.st.vy) > 0.01:
                    ang = math.degrees(math.atan2(o.st.vy, o.st.vx))
                    worst = max(worst, abs((ang - launch + 180) % 360 - 180))
        finally:
            fight.Game.cpu_input = orig
        self.assertLessEqual(worst, 18.0 + 1e-6)

    def test_blast_zone_costs_a_stock(self):
        g = game()
        o = g.bodies[1]
        o.st.x = g.blast["right"] + 5
        o.st.grounded = False
        g._blast()
        self.assertEqual(o.st.stocks, 2)
        self.assertIn("Vesper was KO'd", g.events)

    def test_last_stock_ends_match(self):
        g = game(stocks=1)
        o = g.bodies[1]
        o.st.y = g.blast["bottom"] - 5
        g._blast()
        g._check_end()
        self.assertTrue(o.dead)
        self.assertTrue(g.over)
        self.assertEqual(g.result, "You win!")

    def test_no_walk_off_main_platform(self):
        g = game()
        p = g.bodies[0]
        # 100 frames of walking reaches the edge before the CPU can land a hit;
        # a later KO from a CPU hit is a launch, not a walk-off.
        for _ in range(100):
            g.step(fight.Input(x=-1))
        self.assertTrue(p.st.grounded)
        half = float(g.main["w"]) / 2
        self.assertGreaterEqual(p.st.x, float(g.main["x"]) - half - fight.BODY_W)
        self.assertEqual(p.st.stocks, 3)

    def test_time_limit_ends_match_with_result(self):
        g = game(time_limit_s=2)
        for _ in range(120 * 3):
            g.step(fight.Input())
            if g.over:
                break
        self.assertTrue(g.over)
        self.assertIn(g.result, ("You win!", "CPU wins", "Draw"))

    def test_cpu_intent_recorded_and_match_runs(self):
        g = game()
        for _ in range(600):
            g.step(fight.Input(x=1))
        self.assertIn("logits", g.cpu_last_intent)
        snap = g.snapshot()
        self.assertEqual(len(snap["fighters"]), 2)

    def test_pause_freezes_frames(self):
        g = game()
        g.paused = True
        g.step(fight.Input(x=1))
        self.assertEqual(g.frame, 0)


if __name__ == "__main__":
    unittest.main()
