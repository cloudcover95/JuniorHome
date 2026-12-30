import os, sys, tempfile, unittest
os.environ["JUNIORHOME_LEDGER_ROOT"] = tempfile.mkdtemp()
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kernel.plugins import cad_design, blender_sceneforge


class Plugins(unittest.TestCase):
    def test_cad_deterministic_token(self):
        a = cad_design.design({"units": "mm", "material": "petg"})
        b = cad_design.design({"units": "mm", "material": "petg"})
        self.assertTrue(a["ok"])
        self.assertEqual(a["design_token"], b["design_token"])

    def test_cad_rejects_unknown_option(self):
        r = cad_design.design({"material": "unobtanium"})
        self.assertFalse(r["ok"])

    def test_blender_scene_seed_deterministic(self):
        a = blender_sceneforge.generate({"seed_text": "golden shore",
                                         "biome": "shore"})
        b = blender_sceneforge.generate({"seed_text": "golden shore",
                                         "biome": "shore"})
        self.assertTrue(a["ok"])
        self.assertEqual(a["scene_seed"], b["scene_seed"])
        self.assertTrue(a["generation"]["water"])

    def test_blender_new_filter_axes(self):
        a = blender_sceneforge.generate({"seed_text": "s", "weather": "fog",
                                         "relief": "rugged", "palette": "golden"})
        self.assertTrue(a["ok"])
        self.assertEqual(a["generation"]["weather"], "fog")
        self.assertFalse(blender_sceneforge.generate(
            {"weather": "hail"})["ok"])

    def test_blender_rejects_unknown_biome(self):
        self.assertFalse(blender_sceneforge.generate(
            {"biome": "moon"})["ok"])


if __name__ == "__main__":
    unittest.main()
