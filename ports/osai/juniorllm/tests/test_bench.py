import unittest
from ports.osai.juniorllm.bench import SIGNALS, run_matrix
from brain.stellation_gravity import STELLATIONS, TOP3_TRIAD

R = run_matrix()

class T(unittest.TestCase):
    def test_identities_10(self):
        self.assertEqual(len(R["identities"]), 10)
        self.assertEqual(set(R["identities"]), set(STELLATIONS))
        for slug, r in R["identities"].items():
            self.assertEqual(r["top3"], slug in TOP3_TRIAD)
            self.assertEqual(len(r["i2s_hex"]), 16)  # 32 trits gaia
            self.assertTrue(0 <= r["ham_pq_vs_base"] <= 64)
            self.assertEqual(len(r["arc_key"]), 64)
    def test_matrix_3_signals(self):
        self.assertEqual(set(R["matrix"]), set(SIGNALS))
        for m in R["matrix"].values():
            self.assertEqual(len(m["ham_vs_base"]), 10)
            self.assertTrue(m["adapter"]["parity"])
    def test_top3_consensus(self):
        for m in R["matrix"].values():
            self.assertEqual(m["top3_consensus"]["members"], list(TOP3_TRIAD))
            self.assertTrue(0 < m["top3_consensus"]["mean_agreement"] <= 1)
            self.assertTrue(0 <= m["top3_vs_all10_ham"] <= 32)
    def test_deterministic_flags(self):
        self.assertEqual(run_matrix()["close"], R["close"])
        self.assertFalse(any(R["flags"].values()))
        self.assertTrue(R["stock_gate"]["paper_only"])
        self.assertLessEqual(R["stock_gate"]["notional_c"], R["stock_gate"]["cap_c"])
    def test_scorer_identity(self):
        for r in R["identities"].values():
            if "domain_scores" in r["scorer"]:
                self.assertEqual(len(r["scorer"]["domain_scores"]), 6)

if __name__ == "__main__":
    unittest.main()
