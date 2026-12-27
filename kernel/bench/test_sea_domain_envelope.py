#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Unit tests for kernel/bench/sea_domain_envelope.py (Sea envelope wiring)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent
HOME = BENCH.parents[1]
MOD_PATH = BENCH / "sea_domain_envelope.py"
REGISTRY = HOME / "config" / "pin_registry.toml"

_spec = importlib.util.spec_from_file_location("sea_domain_envelope", MOD_PATH)
sde = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sde)

SEA_SLOT = '''
[[modules]]
slot = 26
slug = "JuniorSea"
runtime = "os"
'''


def _find_sea_checkout() -> Path | None:
    env = os.environ.get("JUNIORSEA_ROOT")
    cands = [Path(env)] if env else []
    cands += [HOME.parent / "inspect-JuniorSea", HOME.parent / "JuniorSea"]
    for c in cands:
        if (c / "src" / "juniorsea" / "domain_envelope.py").is_file():
            return c
    return None


def _run_cli(*args: str, pythonpath: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("JUNIORSEA_ROOT", None)
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    return subprocess.run([sys.executable, str(MOD_PATH), *args], cwd=HOME, env=env,
                          capture_output=True, text=True, timeout=120)


class ReportInvariants(unittest.TestCase):
    def test_report_fields(self):
        r = sde.envelope_report()
        self.assertEqual(r["domain"], "sea")
        self.assertIs(r["registry_slot"], False)
        self.assertEqual(r["default_layer"], "L0")
        self.assertEqual(r["optional_layers"], ["L1"])
        self.assertIs(r["c_kernel"], False)
        self.assertEqual(r["c_kernel_owner"], "goldend")
        self.assertIs(r["cpu_bound"], True)
        self.assertEqual(r["protocol"], "goldend-osai-omega/1")
        self.assertEqual(r["rate"], 0.05)
        self.assertIs(r["model_pull"], False)
        self.assertEqual(r["bind"], "127.0.0.1")
        self.assertIs(r["hid_on_equity"], False)
        self.assertIs(r["home_is_linux_kernel_tree"], False)
        self.assertIs(r["watts_measured"], False)
        self.assertIs(r["m4_claim_used"], False)
        self.assertEqual(r["boundary"], "user-space")
        self.assertTrue(r["host_arch"])
        self.assertIn(r["source_mode"], ("imported_juniorsea", "mirrored_standalone"))

    def test_mirror_place_contract(self):
        p = sde.place()
        self.assertEqual(p["domain"], "sea")
        self.assertIs(p["registry_slot"], False)
        self.assertEqual(p["default"], "L0")
        self.assertEqual(p["optional"], ["L1"])
        self.assertIs(p["c_kernel"], False)
        self.assertIn(p["chosen"], ("L0", "L1"))
        self.assertEqual(set(sde.probe()), {"L0", "L1"})

    def test_mirror_close_matches_landed_sea(self):
        # JuniorSea 65c87eb selftest close on L1 with exact parity.
        if sde.probe()["L1"]:
            self.assertEqual(sde.execute()["close"], "52dc66eb3b9f4878")
        self.assertEqual(sde.execute(force_l0=True)["layer_used"], "L0")


class Registry(unittest.TestCase):
    def test_real_registry_has_no_sea_slot(self):
        reg = sde.check_registry(REGISTRY)
        self.assertTrue(reg["ok"], reg)
        self.assertIs(reg["sea_slot_present"], False)
        self.assertEqual(reg["sea_hits"], [])
        self.assertEqual(reg["land_pins_found"], list(sde.LAND_PINS))
        self.assertEqual(reg["module_count"], 25)

    def test_research_substring_is_not_sea(self):
        self.assertFalse(sde._is_sea_name("kernel/stock/consume_research.py"))
        self.assertTrue(sde._is_sea_name("JuniorSea"))
        self.assertTrue(sde._is_sea_name("sea"))

    def test_negative_sea_slot_fails(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "pin_registry.toml"
            bad.write_text(REGISTRY.read_text(encoding="utf-8") + SEA_SLOT, encoding="utf-8")
            reg = sde.check_registry(bad)
            self.assertFalse(reg["ok"])
            self.assertIs(reg["sea_slot_present"], True)
            self.assertTrue(any("JuniorSea" in h for h in reg["sea_hits"]))
            row = sde.selftest(registry=bad)
            self.assertFalse(row["ok"])
            self.assertEqual(row["selftest"], "FAIL")
            self.assertIn("sea_slot_in_pin_registry", row["errors"])

    def test_negative_sea_table_fails(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "pin_registry.toml"
            bad.write_text(REGISTRY.read_text(encoding="utf-8") + "\n[sea]\nslot = 26\n", encoding="utf-8")
            self.assertIs(sde.check_registry(bad)["sea_slot_present"], True)

    def test_negative_cli_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "pin_registry.toml"
            bad.write_text(REGISTRY.read_text(encoding="utf-8") + SEA_SLOT, encoding="utf-8")
            cp = _run_cli("--selftest", "--json", "--pin-registry", str(bad))
            self.assertEqual(cp.returncode, 1, cp.stdout + cp.stderr)
            self.assertEqual(json.loads(cp.stdout)["selftest"], "FAIL")

    def test_missing_registry_fails(self):
        self.assertFalse(sde.check_registry(HOME / "config" / "does_not_exist.toml")["ok"])


class Placement(unittest.TestCase):
    def test_force_l0(self):
        r = sde.envelope_report(force_l0=True)
        self.assertEqual(r["placed_layer"], "L0")
        self.assertEqual(r["layer_used"], "L0")
        self.assertEqual(r["fallback_reason"], "force_l0")
        self.assertTrue(sde.selftest(force_l0=True)["ok"])

    def test_blocked_numpy_falls_back_to_l0(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "numpy.py").write_text("raise ImportError('numpy blocked for test')\n", encoding="utf-8")
            cp = _run_cli("--selftest", "--json", pythonpath=d)
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
            out = json.loads(cp.stdout)
            self.assertEqual(out["selftest"], "PASS")
            self.assertEqual(out["placed_layer"], "L0")
            self.assertEqual(out["layer_used"], "L0")
            self.assertEqual(out["fallback_reason"], "l1_numpy_absent")

    def test_cli_standalone_selftest(self):
        cp = _run_cli("--selftest", "--json")
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        out = json.loads(cp.stdout)
        self.assertEqual(out["selftest"], "PASS")
        self.assertIs(out["registry_slot"], False)


class JuniorSeaLink(unittest.TestCase):
    def test_live_link_agrees(self):
        root = _find_sea_checkout()
        if root is None:
            self.skipTest("no JuniorSea checkout found")
        r = sde.envelope_report(juniorsea_root=root)
        self.assertEqual(r["source_mode"], "imported_juniorsea")
        self.assertIs(r["juniorsea_link"]["agree"], True, r["juniorsea_link"])
        self.assertEqual(r["sea_close"], r["mirror_close"])
        self.assertTrue(sde.selftest(juniorsea_root=root)["ok"])
        f = sde.envelope_report(force_l0=True, juniorsea_root=root)
        self.assertEqual(f["layer_used"], "L0")
        self.assertIs(f["juniorsea_link"]["agree"], True)

    def test_missing_root_fails(self):
        r = sde.selftest(juniorsea_root=HOME / "no_such_juniorsea")
        self.assertFalse(r["ok"])
        self.assertIn("juniorsea_root_not_found", r["errors"])


if __name__ == "__main__":
    unittest.main()
