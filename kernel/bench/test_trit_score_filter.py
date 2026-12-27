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


    def test_winsor_p95_edge_case_parity_across_all_packers(self):
        from brain import gaia_bus
        from kernel.trit_mcp.trit_mcp_server import NativeTritBridge

        tk = NativeTritBridge()
        edge_vectors = [
            [0.0, 0.0, 0.0, 0.0],
            [0.0],
            [0.0, 0.0, 0.0],
            [1e-11, -2e-11, 5e-12, 0.0],
            [0.5],
            [0.5, -0.5],
            [0.5, -0.5, 0.1],
            [0.1, -0.2, 0.9, -0.4, 0.3],
            [1.0, -2.0, 0.5, 0.0, -0.7, 3.5, 0.2],
            [0.04, 0.65, 8.2, -0.02, -0.08, 0.72, 8.9, 0.05, -1.3, 0.4, 2.1, -0.6, 0.9],
        ]
        for vec in edge_vectors:
            a = tsf.score(vec)
            b = fsd_drive_rail._pack_trit_i2s(vec)
            c = gaia_bus.junior_absmean(vec, winsor_p95=True)
            d = tk.winsor_p95_pack(vec)
            self.assertEqual(a["trits"], b["trits"], f"tsf vs fsd trits: {vec}")
            self.assertEqual(a["trits"], c["trits"], f"tsf vs gaia trits: {vec}")
            self.assertEqual(a["i2s_hex"], b["i2s_hex"], f"tsf vs fsd hex: {vec}")
            self.assertEqual(a["i2s_hex"], c["i2s_hex"], f"tsf vs gaia hex: {vec}")
            self.assertEqual(a["i2s_hex"], d["i2s_hex"], f"tsf vs trit_mcp hex: {vec}")
        zero_a = tsf.score([0.0, 0.0, 0.0, 0.0])
        zero_b = fsd_drive_rail._pack_trit_i2s([0.0, 0.0, 0.0, 0.0])
        zero_c = gaia_bus.junior_absmean([0.0, 0.0, 0.0, 0.0], winsor_p95=True)
        self.assertEqual(zero_a["gamma"], 0.0)
        self.assertEqual(zero_b["scale"], 0.0)
        self.assertEqual(zero_c["scale"], 0.0)
        self.assertEqual(zero_a["i2s_hex"], "00")


if __name__ == "__main__":
    unittest.main()
