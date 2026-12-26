# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Hermetic governor tests: synthetic load/thermal only, never host state."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from junioros import thermal_power_governor as gov  # noqa: E402

NOMINAL_FRAME = "V\t51400\nI\t-1250\nSOC\t840\nP\t64\nT\t29\n"


class TestThermalPowerGovernorHermetic(unittest.TestCase):
    def test_selftest_passes_under_synthetic_host_load(self):
        # Regression: selftest used to read live loadavg, so host
        # load_ratio >= 0.90 flipped NOMINAL -> THERMAL_GUARD and failed.
        with mock.patch.object(gov, "read_host_load_ratio", return_value=1.25), \
                mock.patch.object(gov, "read_host_thermal_c", return_value=95.0):
            result = gov.selftest()
        self.assertEqual(result["selftest"], "PASS")
        self.assertEqual(result["nominal_state"], "NOMINAL")
        self.assertEqual(result["low_power_state"], "LOW_POWER_SURVIVAL")

    def test_load_override_drives_guard_at_threshold(self):
        # Governor logic not weakened: synthetic load still trips the guard.
        for load_ratio, expected in ((0.10, "NOMINAL"), (0.89, "NOMINAL"),
                                     (0.90, "THERMAL_GUARD"),
                                     (1.25, "THERMAL_GUARD")):
            rec = gov.evaluate_thermal_power_envelope(
                temp_c_override=29.0, load_ratio_override=load_ratio)
            self.assertEqual(rec["governor_state"], expected, load_ratio)
            self.assertEqual(rec["telemetry"]["load_ratio"], load_ratio)
            self.assertEqual(rec["telemetry"]["temp_c"], 29.0)

    def test_bms_ingest_threads_load_override(self):
        rec = gov.ingest_bms_to_governor(NOMINAL_FRAME, load_ratio_override=0.95)
        self.assertEqual(rec["governor"]["governor_state"], "THERMAL_GUARD")
        rec = gov.ingest_bms_to_governor(NOMINAL_FRAME, load_ratio_override=0.10)
        self.assertEqual(rec["governor"]["governor_state"], "NOMINAL")

    def test_production_default_still_reads_host(self):
        # No override -> live host readers (production path unchanged).
        with mock.patch.object(gov, "read_host_load_ratio",
                               return_value=0.95) as load_mock, \
                mock.patch.object(gov, "read_host_thermal_c",
                                  return_value=30.0) as temp_mock:
            rec = gov.evaluate_thermal_power_envelope()
        load_mock.assert_called_once_with()
        temp_mock.assert_called_once_with()
        self.assertEqual(rec["governor_state"], "THERMAL_GUARD")
        self.assertEqual(rec["telemetry"]["load_ratio"], 0.95)


if __name__ == "__main__":
    unittest.main()
