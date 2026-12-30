import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kernel.ledgers.ledger_pool import LedgerPool

PAYLOAD = {"module": "web3node.inference_viewports",
           "viewports": ["rotations", "state", "phase",
                         "integrity", "match"],
           "svd_removed": True,
           "float_exception_scope": "web3node_stellations_only",
           "trit_pack_score": {"svd_removed": True,
                               "mean_ham_pq_coherence": 0.5677,
                               "energy_density": 0.6875,
                               "composite_score": 0.6156},
           "paper_only": True,
           "arc_key_16": "637f2bd55fdede2f"}


class LedgerPoolTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.pool = LedgerPool(self.dir)

    def test_pasted_payload_pools_everywhere_but_etches_nowhere(self):
        r = self.pool.ingest(PAYLOAD, ts=1000.0)
        s = self.pool.status()
        self.assertEqual((s["runs"], s["lake"], s["quant_feed"]), (1, 1, 1))
        self.assertEqual(s["etched"], 0)       # 0.6156 < 0.85
        self.assertFalse(r["etched"])
        # the given arc was sealed by another side's pack
        # string; the pool records that honestly
        self.assertFalse(r["arc_verified"])

    def test_etch_fires_at_threshold(self):
        p2 = dict(PAYLOAD)
        p2["trit_pack_score"] = {"composite_score": 0.90,
                                 "mean_ham_pq_coherence": 0.9,
                                 "energy_density": 0.9}
        r = self.pool.ingest(p2, ts=1001.0)
        self.assertTrue(r["etched"])
        self.assertEqual(self.pool.status()["etched"], 1)

    def test_chain_verifies_and_tamper_fails(self):
        self.pool.ingest(PAYLOAD, ts=1000.0)
        self.pool.ingest(PAYLOAD, ts=1002.0)
        self.assertTrue(self.pool.verify_chain()["ok"])
        path = Path(self.dir) / "runs.jsonl"
        lines = path.read_text().splitlines()
        bad = json.loads(lines[0]); bad["payload"]["paper_only"] = False
        lines[0] = json.dumps(bad, sort_keys=True)
        path.write_text("\n".join(lines) + "\n")
        self.assertFalse(LedgerPool(self.dir).verify_chain()["ok"])


if __name__ == "__main__":
    unittest.main()
