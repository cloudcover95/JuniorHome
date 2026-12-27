#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Tests for canonical Winsor-P95 I2_S parity, drops, ledger close, and cross-rail hooks."""
from __future__ import annotations

import hashlib
import random
import unittest

from kernel.bench import trit_score_filter as tsf
from kernel.engines import fsd_drive_rail
from ports import landsea_bridge, telemetry_rail


class TritScoreCanonicalTests(unittest.TestCase):
    def test_canonical_i2s_parity_with_fsd_drive_rail(self) -> None:
        rng = random.Random(20261227)
        for _ in range(300):
            n = rng.choice([3, 4, 5, 7, 8, 12])
            vec = [round(rng.uniform(-10.0, 10.0), 4) for _ in range(n)]
            a = tsf.score(vec)
            b = fsd_drive_rail._pack_trit_i2s(vec)
            self.assertEqual(a["trits"], b["trits"])
            self.assertEqual(a["i2s_hex"], b["i2s_hex"])

    def test_execute_exercises_drops_and_obsidian_close(self) -> None:
        res = tsf.execute("land")
        self.assertTrue(res["ok"])
        self.assertEqual(res["total"], 40)
        self.assertGreater(res["kept"], 0)
        self.assertLess(res["kept"], res["total"])
        self.assertEqual(res["dropped"], res["total"] - res["kept"])
        expected = hashlib.sha256((res["prev"] + res["pack"] + res["note"]).encode("utf-8")).hexdigest()[:16]
        self.assertEqual(res["close"], expected)

    def test_telemetry_landsea_and_fsd_hooks(self) -> None:
        span = telemetry_rail.trit_score_span()
        self.assertEqual(span["status"], "ok")
        self.assertTrue(span["canonical_i2s"])

        sea_sum = landsea_bridge.sea_envelope_summary()
        self.assertTrue(sea_sum["ok"])
        self.assertIs(sea_sum["registry_slot"], False)
        self.assertEqual(len(sea_sum["ledger_close"]), 16)

        drive_sum = fsd_drive_rail.land_pin_envelope_summary()
        self.assertEqual(drive_sum["slot"], 17)
        self.assertTrue(drive_sum["trademark_hygiene_ok"])
        self.assertTrue(drive_sum["canonical_i2s_parity"])


if __name__ == "__main__":
    unittest.main()
