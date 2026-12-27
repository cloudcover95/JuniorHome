#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Unit tests for pin_state, Rail #15 pin_registry_rail, rail_dispatcher,
iterative_package_pipeline, and GET /api/registry/pin-state."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kernel.engines import pin_registry_rail as rail15
from kernel.harness import rail_dispatcher
from kernel.registry import pin_state
from scripts import iterative_package_pipeline as iter_pkg


class TestPinStateAndRails(unittest.TestCase):
    def test_pin_state_25_modules_and_invariants(self) -> None:
        st = pin_state.build_pin_state()
        self.assertTrue(st["ok"])
        inv = st["invariants"]
        self.assertEqual(inv["module_count"], 25)
        self.assertEqual(inv["slot5_slug"], "JuniorMemSys")
        self.assertFalse(inv["sea_slot_present"])
        self.assertFalse(inv["slot26"])
        self.assertEqual(inv["bind_host"], "127.0.0.1")
        self.assertTrue(inv["userspace_only"])
        self.assertFalse(inv["bios_kernel_boot"])
        self.assertFalse(inv["bios_kernel_v00_ready"])
        self.assertFalse(inv["watts_measured"])
        self.assertFalse(inv["model_pull"])
        self.assertFalse(inv["ml_kem"])
        self.assertTrue(inv["svd_removed"])
        self.assertEqual(sum(st["runtime_counts"].values()), 25)
        slot25 = [m for m in st["modules"] if m["slot"] == 25][0]
        self.assertEqual(slot25["slug"], "JuniorSolana")
        self.assertEqual(slot25["state"], "ARCHIVED_BLOCKED")
        self.assertFalse(slot25["build_allowed"])
        fed_slugs = {p["slug"] for p in st["federation_peers"]}
        self.assertTrue({"goldend", "JuniorLand", "JuniorSea", "JuniorDeck"}.issubset(fed_slugs))
        for peer in st["federation_peers"]:
            self.assertIsNone(peer["slot"])
            self.assertFalse(peer["registry_slot"])
        self.assertEqual(st["pack87_manifest_ref"]["close"], "56a47c33ff43e6de")
        self.assertEqual(st["pack87_manifest_ref"]["files"], 353)

    def test_zero_trust_blocks(self) -> None:
        self.assertTrue(pin_state.is_zero_trust_blocked("01_Legal/doc.md"))
        self.assertTrue(pin_state.is_zero_trust_blocked("02_Assets/img.png"))
        self.assertTrue(pin_state.is_zero_trust_blocked("JuniorSolana/legacy.py"))
        self.assertFalse(pin_state.is_zero_trust_blocked("kernel/registry/pin_state.py"))

    def test_rail15_dual_i2s_golden_and_negative_checks(self) -> None:
        self.assertEqual(rail15.pack_i2s([0, 1, -1, 0], "gaia_i2s"), "24")
        self.assertEqual(rail15.pack_i2s([0, 1, -1, 0], "ms_i2s"), "49")
        self.assertEqual(rail15.translate_i2s("24", "gaia_i2s", "ms_i2s", 4), "49")
        self.assertEqual(rail15.translate_i2s("49", "ms_i2s", "gaia_i2s", 4), "24")
        with self.assertRaises(ValueError):
            rail15.unpack_i2s("ff", "gaia_i2s")
        with self.assertRaises(ValueError):
            rail15.unpack_i2s("ff", "ms_i2s")
        with self.assertRaises(ValueError):
            rail15.junior_absmean_quantize([0.1, float("nan"), 0.2, -0.3])
        with self.assertRaises(ValueError):
            rail15.junior_absmean_quantize([0.1, float("inf"), 0.2, -0.3])
        res = rail15.run_pin_registry_rail()
        self.assertTrue(res["ok"])
        self.assertEqual(res["dual_i2s_parity"]["dual_encoding_max_diff"], 0.0)
        self.assertEqual(res["refined_filter_policy"]["dim32"]["transform"], "stell-02-great-icosa")
        self.assertEqual(res["refined_filter_policy"]["dim64"]["transform"], "identity")
        self.assertFalse(res["refined_filter_policy"]["dim64"]["dim64_stellation_routing"])

    def test_rail_dispatcher_nominal_thermal_and_runtime_filter(self) -> None:
        nom = rail_dispatcher.dispatch_rails(thermal_c=55.0)
        self.assertTrue(nom["ok"])
        self.assertFalse(nom["thermal_shedding_active"])
        self.assertEqual(nom["admitted_count"], len(rail_dispatcher.DEFAULT_RAILS))
        self.assertEqual(nom["shed_count"], 0)

        hot = rail_dispatcher.dispatch_rails(thermal_c=92.0)
        self.assertTrue(hot["ok"])
        self.assertTrue(hot["thermal_shedding_active"])
        self.assertGreater(hot["shed_count"], 0)
        admitted_ids = {r["rail_id"] for r in hot["admitted_rails"]}
        self.assertIn("rail_15_pin_registry_i2s", admitted_ids)
        self.assertIn("rail_01_sovereign_bus", admitted_ids)

        cad = rail_dispatcher.dispatch_rails(runtime_filter="cad", thermal_c=55.0)
        self.assertTrue(all(r["runtime"] == "cad" for r in cad["admitted_rails"]))
        with self.assertRaises(ValueError):
            rail_dispatcher.dispatch_rails(runtime_filter="nonexistent")

    def test_iterative_package_reproducibility_hygiene_and_ast_closure(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        paths = [
            "kernel/registry/pin_state.py",
            "kernel/engines/pin_registry_rail.py",
            "kernel/harness/rail_dispatcher.py",
            "01_Legal/secret.md",
            "02_Assets/big.bin",
            "JuniorSolana/old.py",
            "model.gguf",
            ".env",
        ]
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.tar.gz"
            b = Path(td) / "b.tar.gz"
            ra = iter_pkg.build_iterative_delta_pack(repo_root, paths, a, base_commit="test")
            rb = iter_pkg.build_iterative_delta_pack(repo_root, paths, b, base_commit="test")
            self.assertTrue(ra["ok"])
            self.assertEqual(ra["archive_sha256"], rb["archive_sha256"])
            self.assertEqual(ra["file_count"], 3)
            self.assertEqual(len(ra["rejected"]), 5)
            self.assertTrue(ra["ast_import_closure"]["ok"])
            ver = iter_pkg.verify_delta_pack(a)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["verified_entries"], 3)

    def test_desktop_server_has_read_only_pin_state_route(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src = (repo_root / "kernel" / "ui" / "desktop_server.py").read_text(encoding="utf-8")
        self.assertIn('"/api/registry/pin-state"', src)
        payload = pin_state.build_pin_state()
        raw = json.dumps(payload)
        self.assertIn("JuniorMemSys", raw)


if __name__ == "__main__":
    unittest.main()
