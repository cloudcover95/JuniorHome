#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Tests for the read-only Sea shoreline handoff, the JuniorDrive land-pin envelope surface,
and the trit-score close citations in the roadmap docs."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kernel.bench import trit_score_filter as tsf  # noqa: E402
from kernel.engines import drive_adapter, fsd_drive_rail  # noqa: E402
from ports import landsea_bridge as lb  # noqa: E402

JUNIORSEA = Path("/workspace/juniorcloud-builder/sea-envelope-wire/inspect-JuniorSea")
JUNIORDRIVE = Path("/workspace/juniorcloud-builder/cross-report/federation/JuniorDrive")


class RoadmapCloseTests(unittest.TestCase):
    def test_roadmap_cites_current_closes_and_kept_counts(self):
        land = tsf.execute("land")
        sea = tsf.execute("sea")
        text = (ROOT / "docs" / "ROADMAP.md").read_text(encoding="utf-8")
        self.assertIn(land["close"], text)
        self.assertIn(sea["close"], text)
        self.assertIn(f"{land['kept']}/{land['total']}", text)
        self.assertIn(f"{sea['kept']}/{sea['total']}", text)
        # the closes main records are the current ones, not the staged-slice 39/46 closes
        self.assertNotIn("d41cbaadc1de6146", text)
        trit_doc = (ROOT / "docs" / "TRIT_SCORE_ROADMAP.md").read_text(encoding="utf-8")
        self.assertIn(land["close"], trit_doc)
        self.assertIn(sea["close"], trit_doc)
        self.assertIn(f"{land['kept']}/{land['total']}", trit_doc)

    def test_trit_score_roadmap_does_not_cite_stale_closes_as_current(self):
        text = (ROOT / "docs" / "TRIT_SCORE_ROADMAP.md").read_text(encoding="utf-8")
        self.assertNotIn("d41cbaadc1de6146", text)


class SeaShorelineHandoffTests(unittest.TestCase):
    def test_handoff_contract(self):
        r = lb.sea_domain_envelope_shoreline_handoff()
        self.assertTrue(r["ok"], r["errors"])
        self.assertEqual(r["domain"], "sea")
        self.assertIs(r["registry_slot"], False)
        self.assertIs(r["sea_slot_present"], False)
        self.assertIs(r["c_kernel"], False)
        self.assertEqual(r["c_kernel_owner"], "goldend")
        self.assertEqual(r["default_layer"], "L0")
        self.assertEqual(r["optional_layers"], ["L1"])
        self.assertEqual(r["protocol"], "goldend-osai-omega/1")
        self.assertEqual(r["rate"], 0.05)
        self.assertIs(r["model_pull"], False)
        self.assertEqual(r["bind"], "127.0.0.1")
        self.assertIs(r["watts_measured"], False)
        self.assertIs(r["hid_on_equity"], False)
        self.assertIs(r["home_is_linux_kernel_tree"], False)
        self.assertIs(r["read_only"], True)
        self.assertEqual(r["handoff"], "shoreline")
        self.assertEqual(r["pin_registry"]["module_count"], 25)

    @unittest.skipUnless((JUNIORSEA / "src/juniorsea/domain_envelope.py").is_file(), "JuniorSea checkout absent")
    def test_handoff_from_juniorsea_checkout(self):
        r = lb.sea_domain_envelope_shoreline_handoff(juniorsea_root=JUNIORSEA)
        self.assertTrue(r["ok"], r["errors"])
        self.assertEqual(r["source_mode"], "juniorsea_root")
        self.assertEqual(r["domain"], "sea")
        self.assertIs(r["registry_slot"], False)

    def test_missing_juniorsea_root_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            r = lb.sea_domain_envelope_shoreline_handoff(juniorsea_root=Path(td) / "nope")
            self.assertFalse(r["ok"])
            self.assertIn("juniorsea_root_not_found", r["errors"])
            self.assertEqual(r["source_mode"], "mirrored_contract")
            self.assertIs(r["registry_slot"], False)

    def test_temp_registry_with_sea_slot_fails(self):
        base = (ROOT / "config" / "pin_registry.toml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            reg = Path(td) / "pin_registry.toml"
            reg.write_text(base + '\n[[modules]]\nslug = "JuniorSea"\nruntime = "stock"\n', encoding="utf-8")
            r = lb.sea_domain_envelope_shoreline_handoff(registry=reg)
            self.assertFalse(r["ok"])
            self.assertIs(r["sea_slot_present"], True)
            self.assertIn("sea_slot_in_pin_registry", r["errors"])
            self.assertIs(r["registry_slot"], False)

    def test_registry_untouched(self):
        text = (ROOT / "config" / "pin_registry.toml").read_text(encoding="utf-8")
        self.assertNotIn('slug = "JuniorSea"', text)


class DriveLandPinEnvelopeTests(unittest.TestCase):
    def _check(self, r):
        self.assertTrue(r["ok"], r["errors"])
        self.assertEqual(r["repo"], "JuniorDrive")
        self.assertEqual(r["domain"], "land")
        self.assertEqual(r["registry_side"], "land")
        self.assertEqual(r["runtime"], "cad")
        self.assertEqual(r["default_layer"], "L0")
        self.assertEqual(r["optional_layers"], ["L1"])
        self.assertIs(r["c_kernel"], False)
        self.assertEqual(r["c_kernel_owner"], "goldend")
        self.assertEqual(r["envelope_commit"], "64083f3")
        self.assertEqual(r["protocol"], "goldend-osai-omega/1")
        self.assertEqual(r["rate"], 0.05)
        self.assertIs(r["model_pull"], False)
        self.assertEqual(r["bind"], "127.0.0.1")
        self.assertIs(r["watts_measured"], False)
        self.assertEqual(r["landrover_hits"], 0)
        self.assertIs(r["actuation"], False)

    def test_fsd_drive_rail_standalone_mirror(self):
        r = fsd_drive_rail.junior_drive_land_pin_envelope()
        self._check(r)
        self.assertIn(r["source_mode"], ("mirrored_standalone", "imported_junior_drive"))

    @unittest.skipUnless((JUNIORDRIVE / "core/land_pin_envelope.py").is_file(), "JuniorDrive checkout absent")
    def test_fsd_drive_rail_imports_junior_drive(self):
        r = fsd_drive_rail.junior_drive_land_pin_envelope(JUNIORDRIVE)
        self._check(r)
        self.assertEqual(r["source_mode"], "imported_junior_drive")
        self.assertIn(r["layer_used"], ("L0", "L1"))
        self.assertEqual(len(r["close"]), 16)

    def test_drive_adapter_surfaces_same_envelope(self):
        a = drive_adapter.land_pin_envelope_report()
        b = fsd_drive_rail.junior_drive_land_pin_envelope()
        self._check(a)
        self.assertEqual(a["surfaced_via"], "kernel.engines.drive_adapter")
        a.pop("surfaced_via")
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_missing_junior_drive_root_reported(self):
        with tempfile.TemporaryDirectory() as td:
            r = fsd_drive_rail.junior_drive_land_pin_envelope(Path(td) / "nope")
            self.assertFalse(r["ok"])
            self.assertIn("junior_drive_root_not_found", r["errors"])
            self.assertEqual(r["landrover_hits"], 0)

    def test_existing_summary_still_reports_hygiene(self):
        s = fsd_drive_rail.land_pin_envelope_summary()
        self.assertTrue(s["trademark_hygiene_ok"])
        self.assertEqual(s["domain"], "land")


if __name__ == "__main__":
    unittest.main()
