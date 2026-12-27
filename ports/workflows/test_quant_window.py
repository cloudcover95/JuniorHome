# SPDX-License-Identifier: MIT
"""Quant-window lock: every trigger type blocked 07:05-09:05 ET for
touches_quant flows; strict HH:MM validation. Hermetic, loopback only."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ports.workflows.activepieces_trit_flows import (  # noqa: E402
    TRIGGER_TYPES,
    ActivepiecesTritHub,
    is_in_quant_window_et,
    probe_activepieces_loopback,
)


class TestQuantWindow(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self.hub = ActivepiecesTritHub(mesh_dir=root / "m", vault_dir=root / "v")

    def tearDown(self):
        self._td.cleanup()

    def test_all_triggers_blocked_in_window(self):
        for trig in TRIGGER_TYPES:
            r = self.hub.run_flow("quant_paper_tick", trigger_type=trig, et_hhmm="07:30")
            self.assertFalse(r["ok"], trig)
            self.assertIn("quant_window", r["blocked_reason"], trig)

    def test_window_edges(self):
        self.assertFalse(is_in_quant_window_et("07:04"))
        self.assertTrue(is_in_quant_window_et("07:05"))
        self.assertTrue(is_in_quant_window_et("09:05"))
        self.assertFalse(is_in_quant_window_et("09:06"))

    def test_quant_allowed_outside_window_all_triggers(self):
        for trig in TRIGGER_TYPES:
            r = self.hub.run_flow("quant_paper_tick", trigger_type=trig, et_hhmm="10:15")
            self.assertTrue(r["ok"], trig)

    def test_non_quant_flow_runs_in_window(self):
        r = self.hub.run_flow("calc_vault_sync", trigger_type="webhook_loopback", et_hhmm="07:30")
        self.assertTrue(r["ok"])

    def test_malformed_hhmm_rejected(self):
        for bad in ("7", "7:30", "25:99", "-1:00", "ab:cd", "07:60", "", "07:30:00"):
            with self.assertRaises(ValueError, msg=bad):
                is_in_quant_window_et(bad)

    def test_probe_loopback_only(self):
        with self.assertRaises(ValueError):
            probe_activepieces_loopback(host="8.8.8.8")


if __name__ == "__main__":
    unittest.main()
