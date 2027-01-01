# SPDX-License-Identifier: MIT
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import quant as q  # noqa: E402

VALS = [((j * 13) % 17 - 8) * 125 for j in range(64)]
PREV = "00" * 32


class Quant(unittest.TestCase):
    def test_gaia(self):
        self.assertEqual(q.pack_gaia((0, 1, -1, 0)), b"\x24")
        self.assertEqual(q.pack_gaia((0, 1, -1, 0), ms=True), b"\x49")

    def test_quantize_integer(self):
        vec, gamma = q.quantize_row(VALS)
        self.assertEqual(len(vec), 64)
        self.assertTrue(all(t in (-1, 0, 1) for t in vec))
        self.assertGreater(gamma, 0)
        self.assertEqual(q.quantize_row([0] * 64), ((0,) * 64, 0))
        with self.assertRaises(ValueError):
            q.quantize_row([1.5] * 64)

    def test_dial(self):
        d, dev = q.check_dial({}, "s1")
        self.assertEqual(dev, [])
        _, dev = q.check_dial({"embed_mode": "f16",
                               "gamma_scope": "per_tensor"}, "s1")
        self.assertEqual(dev, ["gamma_per_tensor",
                               "float_embedding_tail"])
        with self.assertRaises(ValueError):
            q.check_dial({}, "")
        with self.assertRaises(ValueError):
            q.check_dial({"template_overlap": 1}, "s1")
        with self.assertRaises(ValueError):
            q.check_dial({"bogus": 1}, "s1")

    def test_embed_bytes(self):
        self.assertEqual(q.embed_bytes(259, 64, "tied")["float_bytes"], 0)
        self.assertEqual(q.embed_bytes(259, 64, "f16")["float_bytes"],
                         259 * 128)

    def test_promote(self):
        self.assertTrue(q.promote(3000, 340, 3100, 338, 122)["promoted"])
        # run001 collapse shape: loss-only promotion refused
        p = q.promote(3000, 122, 3100, 338, 122)
        self.assertFalse(p["promoted"])
        self.assertIn("beats_majority", p["failing"])

    def test_record_chain(self):
        r1 = q.record("juniorhome", "notes", VALS, "s1", PREV)
        r2 = q.record("bitnet_mlx", "notes", VALS, "s1", r1["close_256"])
        v = q.verify([r1, r2])
        self.assertEqual(v["records"], 2)
        self.assertEqual(v["unscored"], 2)
        bad = dict(r2, gamma_milli=999)
        with self.assertRaises(ValueError):
            q.verify([r1, bad])

    def test_align(self):
        trio = [q.record(repo, "os", VALS, "s1", PREV)
                for repo in ("juniorhome", "bitnet_mlx", "junioragi_sdk")]
        self.assertTrue(q.align(trio)["aligned"])
        trio[1] = q.record("bitnet_mlx", "os", VALS, "s2", PREV)
        a = q.align(trio)
        self.assertFalse(a["aligned"])
        self.assertIn("bitnet_mlx:split_id", a["divergences"])

    def test_gate(self):
        self.assertEqual(q.classify(-319), "etched")
        self.assertEqual(q.classify(-320), "photon")
        self.assertEqual(q.classify(-321), "passed")

    def test_telemetry_status(self):
        r = q.record("junioragi_sdk", "stock", VALS, "s1", PREV)
        t = q.telemetry(r, "pin226")
        self.assertEqual(t["float_bytes"], 0)
        self.assertTrue(t["read_only"])
        s = q.status("juniorhome")
        self.assertEqual(s["slot"], 1)
        self.assertFalse(s["train"])
        self.assertEqual(s["junior_svd"], 0)

    def test_bench(self):
        b = q.bench()
        self.assertEqual(b, q.bench())
        self.assertEqual(b["records"], 1200)
        self.assertEqual(b["aligned_trios"], 400)
        self.assertEqual(b["etched"] + b["photon"] + b["passed"], 1200)


if __name__ == "__main__":
    unittest.main()
