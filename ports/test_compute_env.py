#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unit tests for ports/compute_env.py."""
from __future__ import annotations

import unittest

from ports import compute_env


class ComputeEnvTests(unittest.TestCase):
    def test_profile_classification_matrix(self) -> None:
        p, avail = compute_env.classify_profile("Darwin", "arm64", compiler_ok=True, mlx_available=True)
        self.assertEqual(p, "apple_silicon_mlx")
        self.assertIn("portable_python", avail)

        p, avail = compute_env.classify_profile("Linux", "aarch64", asahi=True, compiler_ok=True)
        self.assertEqual(p, "asahi_linux_arm64")
        self.assertIn("linux_arm64_neon", avail)
        self.assertIn("portable_python", avail)

        p, avail = compute_env.classify_profile("Linux", "aarch64", asahi=False, compiler_ok=True)
        self.assertEqual(p, "linux_arm64_neon")
        self.assertIn("portable_python", avail)

        p, avail = compute_env.classify_profile("Linux", "x86_64", compiler_ok=True)
        self.assertEqual(p, "linux_x86_64_simd")
        self.assertIn("portable_python", avail)

        p, avail = compute_env.classify_profile("Linux", "x86_64", compiler_ok=False)
        self.assertEqual(p, "portable_python")
        self.assertEqual(avail, ["portable_python"])

    def test_real_host_probe_invariants(self) -> None:
        res = compute_env.probe_compute_env()
        self.assertTrue(res["ok"])
        self.assertEqual(res["protocol"], "goldend-osai-omega/1")
        self.assertEqual(res["rate"], 0.05)
        self.assertEqual(res["bind"], "127.0.0.1")
        self.assertTrue(res["userspace_only"])
        self.assertFalse(res["bios_kernel_boot"])
        self.assertTrue(res["paper_only"])
        self.assertFalse(res["model_pull"])
        self.assertFalse(res["ue5_launch"])
        self.assertFalse(res["ml_kem"])
        self.assertIn(res["active_profile"], compute_env.PROFILES)
        self.assertEqual(len(res["all_profiles"]), 5)
        self.assertEqual(len(res["close"]), 16)
        self.assertEqual(res["thermal_power"]["power_cap_w"], 45.0)
        self.assertEqual(res["memory"]["brain_4b_residency_32k_gb"], 3.657)

    def test_i2s_pack_unpack_and_matvec(self) -> None:
        trits = [(i % 3) - 1 for i in range(64)]
        packed = compute_env.i2s_pack_py(trits)
        self.assertEqual(len(packed), 16)
        self.assertEqual(compute_env.i2s_unpack_py(packed, 64), trits)
        out = compute_env.i2s_matvec_py([trits, [-t for t in trits]], trits)
        self.assertEqual(out[0], -out[1])
        self.assertGreater(out[0], 0)

    def test_parity_check_deterministic(self) -> None:
        r1 = compute_env.run_parity_check()
        r2 = compute_env.run_parity_check()
        self.assertTrue(r1["ok"])
        self.assertTrue(r1["ternary_i2s"]["ok"])
        self.assertTrue(r1["landsea_kernel"]["ok"])
        self.assertEqual(r1["close"], r2["close"])
        self.assertEqual(r1["landsea_kernel"]["py_close"], r1["landsea_kernel"]["c11_close"])
        self.assertLessEqual(r1["landsea_kernel"]["max_abs_diff"], 1e-12)

    def test_dispatch_and_fallback(self) -> None:
        d1 = compute_env.dispatch_compute("ternary_matvec")
        self.assertTrue(d1["ok"])
        self.assertFalse(d1["fallback_used"])
        d2 = compute_env.dispatch_compute("landsea_rollout", backend="portable_python")
        self.assertTrue(d2["ok"])
        self.assertEqual(d2["backend_used"], "portable_python")
        d3 = compute_env.dispatch_compute("profile_probe", backend="nonexistent_backend")
        self.assertTrue(d3["ok"])
        self.assertTrue(d3["fallback_used"])
        with self.assertRaises(ValueError):
            compute_env.dispatch_compute("unknown_task")

    def test_selftest(self) -> None:
        st = compute_env.run_selftest()
        self.assertTrue(st["ok"])
        self.assertTrue(st["parity_ok"])


if __name__ == "__main__":
    unittest.main()
