#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Tests for ports/sceneforge_agi.py (SceneForge local generative AGI)."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ports import sceneforge_agi as sf  # noqa: E402
from ports.brain import obsidian_ledger  # noqa: E402


class SceneForgeCatalogue(unittest.TestCase):
    def test_catalogue_is_scene_kernel(self):
        cat = sf.load_scene_catalogue()
        self.assertEqual(sorted(cat["stages"]), ["alpine_glass", "bloomreach", "neon_hearth", "sunarch"])
        self.assertEqual(cat["hz"], 60)
        self.assertGreaterEqual(len(cat["platforms"]), 1)

    def test_trit_conditioning_ternary(self):
        c = sf.trit_condition(sf.DEFAULT_PROMPT)
        self.assertEqual(len(c["trits"]), 32)
        self.assertTrue(all(t in (-1, 0, 1) for t in c["trits"]))
        self.assertEqual(c["pos"] + c["neg"] + c["zero"], 32)
        self.assertEqual(c, sf.trit_condition(sf.DEFAULT_PROMPT))


class SceneForgeGraph(unittest.TestCase):
    def test_deterministic_and_seed_replay(self):
        a = sf.synthesize_scene_graph("ridge", 3)
        b = sf.synthesize_scene_graph("ridge", 3)
        self.assertEqual(a["scene_close"], b["scene_close"])
        self.assertEqual(sf.canonical_json(a), sf.canonical_json(b))

    def test_prompt_changes_conditioning(self):
        a = sf.synthesize_scene_graph("ridge", None)
        b = sf.synthesize_scene_graph("harbour", None)
        self.assertNotEqual(a["conditioning"]["pack_hex"], b["conditioning"]["pack_hex"])

    def test_constraints_pass_and_detect_violation(self):
        g = sf.synthesize_scene_graph()
        self.assertTrue(sf.verify_spatial_constraints(g)["ok"])
        bad = copy.deepcopy(g)
        for n in bad["nodes"]:
            if n["kind"] == "platform":
                n["x"] = 10_000
                break
        res = sf.verify_spatial_constraints(bad)
        self.assertFalse(res["ok"])
        self.assertTrue(any(e.startswith("platform_outside_blast_zone_x") for e in res["errors"]))

    def test_shoreline_couples_landsea(self):
        g = sf.synthesize_scene_graph()
        shore = next(n for n in g["nodes"] if n["id"] == "shoreline")
        self.assertEqual(shore["touring_capture_tick"], 484)
        self.assertEqual(shore["seacraft_capture_tick"], 561)
        self.assertAlmostEqual(shore["terminal_speed_ms"], 7.8802, places=3)
        terr = next(n for n in g["nodes"] if n["id"] == "terrain")["samples"]
        self.assertTrue(any(s["domain"] == "land" for s in terr))
        self.assertTrue(any(s["domain"] == "sea" for s in terr))

    def test_five_viewport_seal_stable(self):
        g = sf.synthesize_scene_graph()
        v1 = sf.seal_viewports(g)
        v2 = sf.seal_viewports(sf.synthesize_scene_graph())
        self.assertEqual(v1["viewports"], ["rotations", "state", "phase", "integrity", "match"])
        self.assertEqual(v1["viewport_close"], v2["viewport_close"])
        self.assertEqual(len(set(v1["seals"].values())), 5)


class SceneForgeGenerate(unittest.TestCase):
    def test_generate_ok_standalone_and_ledger(self):
        r = sf.generate_scene(prefer_federated=False)
        self.assertTrue(r["ok"])
        self.assertTrue(r["deterministic"])
        self.assertTrue(r["ledger"]["verified"])
        self.assertTrue(r["omega_terrain"]["ok"])
        self.assertFalse(r["omega_terrain"]["launch"])
        for k, v in {"userspace_only": True, "bios_kernel_boot": False, "model_pull": False,
                     "ue5_launch": False, "ml_kem": False, "paper_only": True}.items():
            self.assertIs(r[k], v)
        self.assertEqual(r["bind"], "127.0.0.1")

    def test_ledger_file_append_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "scene.jsonl"
            r = sf.generate_scene(ledger_path=p, run_agi_dag=False)
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            self.assertEqual(len(rows), r["ledger"]["entries"])
            self.assertTrue(obsidian_ledger.verify_inference_chain(rows)["ok"])
            rows[0]["payload"] += "tamper"
            self.assertFalse(obsidian_ledger.verify_inference_chain(rows)["ok"])

    def test_roadmap_contract_phases(self):
        c = sf.roadmap_contract()
        self.assertEqual([p["phase"] for p in c["phases"]], [1, 2, 3, 4])
        self.assertEqual(c["roadmap_doc"], "docs/ROADMAP.md")

    def test_cli_selftest(self):
        out = subprocess.run([sys.executable, str(ROOT / "ports" / "sceneforge_agi.py"), "--selftest"],
                             capture_output=True, text=True, cwd=str(ROOT), timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue(json.loads(out.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
