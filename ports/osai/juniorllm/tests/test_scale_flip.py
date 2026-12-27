import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "goldend"))
from ports.osai.juniorllm.engine import flip_scale, SCALE_CONFIGS
try:
    from goldend.scaling import CONFIGS, budget
except ImportError:  # sandbox: goldend not mounted, parity checked host-side
    CONFIGS = budget = None
class T(unittest.TestCase):
    def test_config_parity_goldend(self):
        if CONFIGS is None: self.skipTest("goldend not mounted in sandbox")
        self.assertEqual(SCALE_CONFIGS, CONFIGS)
        for k in CONFIGS:
            e, g = flip_scale(k), budget(k)
            self.assertEqual(e["total_params"], g["total_params"], k)
            self.assertEqual(e["model_tq2_gib"], g["model_tq2_gib"], k)
            self.assertTrue(e["adapter"]["parity"], k)
    def test_gate_and_receipt(self):
        self.assertTrue(flip_scale("6M")["accepted"])
        self.assertFalse(flip_scale("6M", generator=lambda c: [1, 1, 1, 1])["accepted"])
        self.assertFalse(any(flip_scale("24B+")["receipt"]["flags"].values()))
if __name__ == "__main__":
    unittest.main()
