# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tool as T

def plan(**kw):
    base = [{"board": "pi5", "rail": "i2c",
             "strand": "mce:temporals", "peer_mv": 3300,
             "gnd": 1, "ident": 0x68, "watts_mw": 500,
             "value_milli": 120},
            {"board": "pi5", "rail": "gpio",
             "strand": "mce:actives", "peer_mv": 3300,
             "gnd": 1, "ident": 17, "watts_mw": 100,
             "value_milli": -40}]
    for k, v in kw.items(): base[0][k] = v
    return base

class Tool(unittest.TestCase):
    def test_catalog(self):
        d = T.describe(); self.assertEqual(len(d), 6)
        self.assertTrue(all(x["license"] == "MIT" for x in d))
        self.assertTrue(all(not any(x["flags"].values()) for x in d))
        self.assertEqual(T.describe("i2c")[0]["strand"],
                         "mce:temporals")
    def test_bare_mce_refused(self):
        with self.assertRaises(ValueError): T.strand("mce")
        self.assertEqual(T.strand("mce:actives"), "actives")
    def test_run_record_verify(self):
        rec, st = T.run(plan(), "s1")
        self.assertTrue(T.verify(rec)); self.assertEqual(st.step, 1)
        self.assertIn(rec["decision"],
                      ("etched", "photon", "passed", "held"))
        self.assertEqual(rec["float_bytes"], 0)
        self.assertTrue(rec["weights_absent"])
        self.assertFalse(any(rec["flags"].values()))
    def test_level_deny_held(self):
        rec, _ = T.run(plan(peer_mv=5000), "s1")
        self.assertEqual(rec["decision"], "held")
        self.assertFalse(rec["vote_mask"] & 4)
        rec2, _ = T.run(plan(peer_mv=5000, shift=1), "s1")
        self.assertTrue(rec2["vote_mask"] & 4)
    def test_conflict_and_watts_held(self):
        p = plan(); p[1].update(rail="i2c",
            strand="mce:temporals", ident=0x68)
        rec, _ = T.run(p, "s1")
        self.assertEqual(rec["decision"], "held")
        self.assertEqual(len(rec["conflicts"]), 1)
        rec2, _ = T.run(plan(watts_mw=99999), "s1")
        self.assertEqual(rec2["decision"], "held")
    def test_float_bool_personal_refused(self):
        with self.assertRaises(ValueError):
            T.run(plan(watts_mw=1.5), "s1")
        with self.assertRaises(ValueError):
            T.run(plan(gnd=True), "s1")
        p = plan(); p[0]["email"] = "x"
        with self.assertRaises(ValueError): T.run(p, "s1")
        with self.assertRaises(ValueError): T.run(plan(), "")
    def test_gaia_vectors(self):
        # [0,+1,-1,0] -> gaia 0x24, ms 0x49 in first byte
        pos, neg = 1 << 1, 1 << 2
        self.assertEqual(T.pack(pos, neg)[:2], "24")
        self.assertEqual(T.pack(pos, neg, True)[:2], "49")
    def test_score_identity(self):
        pos, neg, _ = T.packet(T.link(plan()[0]))
        self.assertEqual(T.score(pos, neg, pos, neg),
                         11 * (pos.bit_count() + neg.bit_count()))
    def test_summary_not_record(self):
        s = T.summary(plan(), "s1")
        self.assertIsNone(s["close"]); self.assertFalse(s["record"])
        self.assertEqual(len(T.batch([plan(), plan()], "s1")), 2)
    def test_protect_probe(self):
        self.assertEqual(T.protect("plan")["class"], "etched")
        self.assertEqual(T.protect("actuate")["class"], "held")
        self.assertEqual(T.protect("plan", {"vin": 1})["class"],
                         "held")
        self.assertEqual(T.protect("wat")["class"], "photon")
        self.assertEqual(T.probe("gpio")["state"], "skip_absent")
    def test_variables_sealed(self):
        with self.assertRaises(ValueError):
            T.variables({"train": 1})
        with self.assertRaises(ValueError):
            T.variables({"nope": 1})
        self.assertEqual(T.variables({"margin_thr": 1})
                         ["margin_thr"], 1)
    def test_bench_deterministic(self):
        a, b = T.bench(400), T.bench(400)
        self.assertEqual(a, b); self.assertEqual(a["denominator"], 400)
        self.assertEqual(a["etched"] + a["photon"] + a["passed"]
                         + a["held"], 400)
    def test_telemetry(self):
        rec, _ = T.run(plan(), "s1"); row = T.telemetry(rec)
        self.assertEqual(row["tab"], "rails")
        self.assertEqual(row["float_bytes"], 0)

if __name__ == "__main__":
    unittest.main()
