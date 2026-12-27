#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Additive unit tests for bench/landsea/envelope.py and bench/results/ marker."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
ENVELOPE_PATH = REPO_ROOT / "bench" / "landsea" / "envelope.py"


def _load_envelope():
    spec = importlib.util.spec_from_file_location("_landsea_envelope", ENVELOPE_PATH)
    mod = importlib.util.module_from_spec(spec)
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    finally:
        sys.dont_write_bytecode = prev
    return mod


envelope = _load_envelope()


class LandseaEnvelopeTests(unittest.TestCase):
    def test_placement_invariants_match_goldend(self):
        env = envelope.build_placement_envelope()
        self.assertIs(env["ok"], True)
        self.assertIs(env["read_only"], True)
        self.assertEqual(env["protocol"], "goldend-osai-omega/1")
        self.assertEqual(env["rate"], 0.05)
        self.assertEqual(env["bind"], "127.0.0.1")
        self.assertEqual(env["reference_impl"], "python")
        self.assertEqual(env["c_kernel_role"], "optional_parity_accelerator")
        self.assertEqual(env["c_kernel_owner"], "goldend")
        self.assertIs(env["land_is_c_kernel"], False)
        self.assertIs(env["sea_is_c_kernel"], False)
        self.assertIs(env["home_is_linux_kernel_tree"], False)
        self.assertIs(env["sea_registry_slot"], False)
        self.assertIs(env["model_pull"], False)
        self.assertIs(env["watts_measured"], False)
        self.assertIs(env["hid_on_equity"], False)
        self.assertIs(env["use_svd"], False)
        self.assertIs(env["no_svd"], True)
        self.assertIs(env["flags_all_false"], True)
        self.assertTrue(all(v is False for v in env["flags"].values()))

        pl = env["placement"]
        self.assertEqual(pl["land"]["required"], "L0")
        self.assertIn("L1", pl["land"]["optional"])
        self.assertIs(pl["land"]["c_kernel"], False)
        self.assertEqual(pl["sea"]["required"], "L0")
        self.assertIn("L1", pl["sea"]["optional"])
        self.assertIs(pl["sea"]["c_kernel"], False)
        self.assertIs(pl["sea"]["registry_slot"], False)
        self.assertEqual(pl["trit_inference"]["default"], "L0")
        self.assertIn("L3", pl["trit_inference"]["optional"])
        self.assertEqual(pl["trit_inference"]["owner"], "goldend")
        self.assertIs(pl["home"]["c_kernel"], False)
        self.assertIs(env["land_cpu_bound"], True)
        self.assertIs(env["sea_cpu_bound"], True)

    def test_place_alias_trit_infer(self):
        row = envelope.place("trit_infer", present={"L0": True, "L1": False, "L2": False, "L3": False})
        self.assertEqual(row["domain"], "trit_inference")
        self.assertEqual(row["chosen"], "L0")
        self.assertEqual(row["owner"], "goldend")
        self.assertIs(row["bench_claimed"], False)

    def test_selftest_cli(self):
        proc = subprocess.run(
            [sys.executable, str(ENVELOPE_PATH), "--selftest"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertIs(data["ok"], True)
        self.assertEqual(data["selftest"], "PASS")
        self.assertEqual(len(data["close"]), 16)

    def test_bench_results_dir_present_for_kernel_bench(self):
        results_dir = REPO_ROOT / "bench" / "results"
        self.assertTrue(results_dir.is_dir())
        self.assertTrue((results_dir / ".gitkeep").is_file())


if __name__ == "__main__":
    unittest.main()
