# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""pack_4b_slices must pass with and without the BitNet-mlx sibling.

Bundle context (suite image) has no sibling bitnet_mlx at all; the sibling
checkout has no bitnet_mlx.core.trit_pack_4b either. Both must land on the
labelled Gaia junior_absmean local fallback, never ModuleNotFoundError.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ports.workflows.temporal_trit_durable import pack_4b_slices, selftest  # noqa: E402


def _absent(tier="T0", seed=4):
    raise ModuleNotFoundError("No module named 'bitnet_mlx'")


def _broken(tier="T0", seed=4):
    raise RuntimeError("sibling present but unusable")


def _malformed(tier="T0", seed=4):
    return {"total_trits": "not-a-number"}


def _healthy(tier="T0", seed=4):
    return {"total_trits": 128, "sha256": "a" * 64, "close": "b" * 16}


class TestPack4bFallback(unittest.TestCase):
    def assertFallback(self, out, err_name):
        self.assertIs(out["ok"], True)
        self.assertEqual(out["source"], "gaia_junior_absmean_local_fallback")
        self.assertIn("bitnet_mlx.core.trit_pack_4b unavailable", out["fallback"])
        self.assertIn(err_name, out["fallback"])
        self.assertEqual(len(out["close"]), 16)
        self.assertEqual(len(out["sha256_16"]), 16)
        self.assertGreater(out["total_trits"], 0)

    def test_absent_sibling_falls_back_labelled(self):
        self.assertFallback(pack_4b_slices(manifest_fn=_absent),
                            "ModuleNotFoundError")

    def test_broken_sibling_falls_back_labelled(self):
        self.assertFallback(pack_4b_slices(manifest_fn=_broken),
                            "RuntimeError")

    def test_malformed_manifest_falls_back_labelled(self):
        out = pack_4b_slices(manifest_fn=_malformed)
        self.assertEqual(out["source"], "gaia_junior_absmean_local_fallback")
        self.assertIs(out["ok"], True)

    def test_healthy_sibling_used_and_labelled(self):
        out = pack_4b_slices(manifest_fn=_healthy)
        self.assertIs(out["ok"], True)
        self.assertEqual(out["source"], "bitnet_mlx.core.trit_pack_4b")
        self.assertIsNone(out["fallback"])
        self.assertEqual(out["total_trits"], 128)

    def test_fallback_deterministic(self):
        self.assertEqual(pack_4b_slices(manifest_fn=_absent),
                         pack_4b_slices(manifest_fn=_absent))

    def test_selftest_passes_and_labels_pack_source(self):
        # Passes in this tree (sibling auto-registered by gaia_bus but lacking
        # trit_pack_4b) and would pass in bundle (no sibling): either source
        # is acceptable, both must be labelled.
        r = selftest()
        self.assertEqual(r["protocol"], "goldend-osai-omega/1")
        self.assertEqual(r["selftest"], "PASS")
        self.assertIs(r["campaign_ok"], True)
        self.assertIn(r["pack_4b_source"], (
            "bitnet_mlx.core.trit_pack_4b",
            "gaia_junior_absmean_local_fallback",
        ))
        self.assertIn("rate=0.05", r["note"])
        self.assertEqual(r["probe"]["host"], "127.0.0.1")


    def test_pin_registry_durable_envelope_wal_and_zero_drift_replay(self):
        import tempfile
        from ports.workflows.temporal_trit_durable import run_pin_registry_durable_envelope

        with tempfile.TemporaryDirectory() as td:
            res = run_pin_registry_durable_envelope(Path(td) / "pin_envelope.sqlite3")
            self.assertIs(res["ok"], True)
            self.assertEqual(res["journal_mode"], "wal")
            self.assertEqual(res["executed_steps"], 4)
            self.assertEqual(res["replayed_steps"], 4)
            self.assertEqual(res["ham_pq_drift"], 0)
            self.assertIs(res["event_chain_ok"], True)
            self.assertEqual(res["pin_registry"]["module_count"], 25)
            self.assertIs(res["pin_registry"]["sea_slot_present"], False)
            self.assertIs(res["sea_envelope"]["registry_slot"], False)
            self.assertEqual(len(res["close"]), 16)


if __name__ == "__main__":
    unittest.main()
