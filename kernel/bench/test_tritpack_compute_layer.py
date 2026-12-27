#!/usr/bin/env python3
"""Unit tests for the full-stack x hardware layer design (C11 L1 optional + L0 Python + control-plane wrapper)."""
from __future__ import annotations

import random
import unittest
from pathlib import Path

from kernel.bench import bench_tritpack_codify, tritpack_compute_layer as tcl
from kernel.ui import desktop_server, juniorhome_tritpack_wrapper as wrapper
from ports import compute_env, mcp_os_mce_rail, telemetry_rail

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestTritpackHardwareLayer(unittest.TestCase):
    def test_dual_mode_i2s_and_rejections(self) -> None:
        v = [0, 1, -1, 0]
        g = tcl.pack_i2s(v, tcl.GAIA_MAP)
        m = tcl.pack_i2s(v, tcl.MS_MAP)
        self.assertEqual(g.hex(), "24")
        self.assertEqual(m.hex(), "49")
        self.assertEqual(tcl.translate_i2s(g, 4, tcl.GAIA_MAP, tcl.MS_MAP), m)
        self.assertEqual(tcl.unpack_i2s(g, 4, tcl.GAIA_MAP), tuple(v))
        self.assertEqual(tcl.unpack_i2s(m, 4, tcl.MS_MAP), tuple(v))
        with self.assertRaises(ValueError):
            tcl.unpack_i2s(bytes([0x03]), 4, tcl.GAIA_MAP)
        with self.assertRaises(ValueError):
            tcl.junior_absmean([0.1, float("nan"), -0.2, 0.3])
        with self.assertRaises(ValueError):
            tcl.junior_absmean([0.1, float("inf"), 0.0, 0.0])
        # Canonical 1e-9 zero-gamma floor
        self.assertEqual(tcl.junior_absmean([1e-12, -1e-12, 0.0, 0.0]), (0, 0, 0, 0))

    def test_l0_l1_exact_parity_and_tie_keeps_first(self) -> None:
        rt = tcl.LayeredComputeRuntime()
        try:
            st = rt.status
            self.assertTrue(st["userspace_only"])
            self.assertFalse(st["bios_kernel_boot"])
            self.assertFalse(st["bios_kernel_v00_ready"])
            self.assertFalse(st["watts_measured"])
            self.assertEqual(st["c_kernel_owner"], "goldend")

            ident = bench_tritpack_codify.verify_all_math_identities(rt)
            self.assertTrue(ident["l0_l1_exact_parity"])
            self.assertEqual(ident["checked_pairs"], 1000)

            # Tie-keeps-first parity between L0 and L1
            row_a = [1, 0, -1, 1] * 16
            mat = tcl.build_packed_matrix([row_a, list(row_a), [-1, 1, 0, -1] * 16])
            a0 = rt.pure_dist_argmin(row_a, mat, force_l0=True)
            a1 = rt.pure_dist_argmin(row_a, mat, force_l0=False)
            self.assertEqual(a0["best_idx"], 0)
            self.assertEqual(a1["best_idx"], 0)
            self.assertEqual(a0["best_dist"], a1["best_dist"])

            # Invalid 0b11 byte rejected by C11 L1 (if active)
            if rt.active_layer == "L1":
                bad_mat = tcl.build_packed_matrix([row_a])
                bad_mat.rows_i2s = bytes([0x03]) + bad_mat.rows_i2s[1:]
                bad_mat._c_rows_i2s = None
                with self.assertRaises(ValueError):
                    rt.pure_dist_argmin(row_a, bad_mat, force_l0=False)
        finally:
            rt.close()

        # Verify zero .so files left inside kernel/c11
        self.assertEqual(list((REPO_ROOT / "kernel" / "c11").glob("*.so")), [])

    def test_l0_fallback_mode(self) -> None:
        rt = tcl.LayeredComputeRuntime(force_l0=True)
        try:
            self.assertEqual(rt.active_layer, "L0")
            res = bench_tritpack_codify.verify_all_math_identities(rt)
            self.assertTrue(res["l0_l1_exact_parity"])
        finally:
            rt.close()

    def test_slice1_and_slice3_invariants(self) -> None:
        rng = random.Random(42)
        rows = [tuple(rng.choice((-1, 0, 1)) for _ in range(64)) for _ in range(24)]
        centroids = tcl.soft_meteor_native_centroids({"land": rows[:12], "sea": rows[12:]})
        self.assertEqual(sorted(centroids.keys()), ["land", "sea"])
        self.assertEqual(len(centroids["land"]), 64)

        # Duplicate rows get deduped, and retrieval_index_forbidden is strictly True
        curated = tcl.curate_training_dedupe_f5([("land", rows[0]), ("land", rows[0]), ("sea", rows[1])], ham_threshold=20)
        self.assertTrue(curated["retrieval_index_forbidden"])
        self.assertEqual(curated["purpose"], "training_diversity_only")
        self.assertLessEqual(curated["kept"], 2)

    def test_wrapper_registry_and_identity_v2_drift_detection(self) -> None:
        reg = wrapper.check_pin_registry_25()
        self.assertTrue(reg["ok"])
        self.assertEqual(reg["modules"], 25)
        self.assertFalse(reg["sea_slot_present"])
        self.assertFalse(reg["slot26_present"])
        self.assertEqual(reg["slot5_slug"], "JuniorMemSys")

        # Clean identity_v2 seal
        clean = wrapper.compute_identity_v2_seal(dict(wrapper.EXPECTED_IDENTITY_V2))
        self.assertTrue(clean["ok"])
        self.assertEqual(clean["drifted_fields"], [])
        self.assertEqual(len(bytes.fromhex(clean["drift_mask_i2s_hex"])), 3)

        # Mutate each of the 11 fields and assert drift is detected and never repaired
        for k in sorted(wrapper.EXPECTED_IDENTITY_V2.keys()):
            mut = dict(wrapper.EXPECTED_IDENTITY_V2)
            mut[k] = "__DRIFT__"
            res = wrapper.compute_identity_v2_seal(mut)
            self.assertFalse(res["ok"])
            self.assertEqual(res["drifted_fields"], [k])
            self.assertEqual(mut[k], "__DRIFT__")

        # Thread-safe deep-copy cache returns independent objects
        s1 = wrapper.build_integrated_tritpack_status()
        s1["flags"]["svd"] = True
        s2 = wrapper.build_integrated_tritpack_status()
        self.assertFalse(s2["flags"]["svd"])
        self.assertTrue(s2["ok"])
        self.assertTrue(s2["userspace_only"])
        self.assertFalse(s2["bios_kernel_boot"])
        self.assertFalse(s2["bios_kernel_v00_ready"])

    def test_additive_home_hooks(self) -> None:
        # 1. Desktop server builder
        ds = desktop_server.build_tritpack_hardware_layer_status()
        self.assertTrue(ds["ok"])
        self.assertEqual(ds["route"], "/api/tritpack/hardware-layer")
        self.assertTrue(ds["userspace_only"])
        self.assertFalse(ds["bios_kernel_boot"])

        # 2. compute_env dispatch
        ce = compute_env.dispatch_compute("tritpack_hardware_layer")
        self.assertTrue(ce["ok"])
        self.assertTrue(ce["result"]["l0_l1_parity_exact"])

        # 3. telemetry_rail receipt
        tr = telemetry_rail.tritpack_hardware_layer_receipt()
        self.assertTrue(tr["ok"])
        self.assertEqual(tr["route"], "/api/tritpack/hardware-layer")
        self.assertEqual(tr["mcp_tool"], "trinity_hardware_layer_status")

        # 4. MCP tool
        tools = [t["name"] for t in mcp_os_mce_rail.as_mcp_tools()]
        self.assertIn("trinity_hardware_layer_status", tools)
        mres = mcp_os_mce_rail.call_mcp_tool("trinity_hardware_layer_status")
        self.assertTrue(mres["ok"])
        self.assertEqual(mres["bind"], "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
