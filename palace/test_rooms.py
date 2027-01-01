# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from rooms import (Room, bench, record, room_bounds, scene_ops,
                   step_carve, step_place, summary, verify)
Q = ((1 << 20) - 1, ((1 << 16) - 1) << 32)

class T(unittest.TestCase):
    def test_place_bounds(self):
        w = step_place(7, 32, 24, 8, "s")
        self.assertTrue(w.rooms)
        for r in w.rooms:
            self.assertEqual(room_bounds(r, 32, 24), 0)
    def test_bounds_codes(self):
        self.assertEqual(room_bounds(Room("os", 0, 0, 1, 4, 4, 4), 32, 24), 1)
        self.assertEqual(room_bounds(Room("os", 0, 1, 1, 2, 4, 4), 32, 24), 2)
        self.assertEqual(room_bounds(Room("os", 0, 1, 1, 4, 4, 99), 32, 24), 3)
    def test_no_overlap_gap(self):
        w = step_place(11, 32, 24, 10, "s")
        cells = sum(r.w * r.h for r in w.rooms)
        self.assertEqual(sum(x.bit_count() for x in w.rows), cells)
    def test_carve_doors(self):
        w = step_carve(step_place(3, 32, 24, 8, "s"))
        self.assertGreaterEqual(len(w.doors), 0)
        self.assertEqual(sum(x.bit_count() for x in w.rows),
                         sum(r.w * r.h for r in w.rooms) + len(w.doors))
    def test_deterministic(self):
        a = summary(42, 32, 24, 8, "s", Q)
        self.assertEqual(a, summary(42, 32, 24, 8, "s", Q))
        self.assertIsNone(a["close"])
    def test_record_verify(self):
        body, st = record(42, 32, 24, 8, "s", Q)
        self.assertTrue(verify(body)); self.assertEqual(st.step, 1)
        self.assertFalse(any(body["flags"].values()))
        self.assertEqual(len(body["packed_gaia"]), 32)
    def test_ops_milli(self):
        w = step_place(5, 32, 24, 6, "s")
        for op in scene_ops(w):
            self.assertEqual(op["op"], "box")
            self.assertEqual(op["dx_mm"] % 1000, 0)
    def test_refusals(self):
        with self.assertRaises(ValueError):
            step_place(1.5, 32, 24, 8, "s")
        with self.assertRaises(ValueError):
            step_place(1, 4, 24, 8, "s")
        with self.assertRaises(ValueError):
            step_place(1, 32, 24, 8, "")
    def test_bench(self):
        b = bench(400)
        self.assertEqual(b["denominator"], 400)
        self.assertEqual(b["etched"] + b["photon"] + b["passed"]
                         + b["held"], 400)
        self.assertEqual(b, bench(400))
    def test_present_mask(self):
        s = summary(9, 32, 24, 8, "s", Q)
        self.assertTrue(0 < s["present_mask"] <= 63)

if __name__ == "__main__":
    unittest.main()
