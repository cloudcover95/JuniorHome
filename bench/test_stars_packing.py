#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Unit tests for STARS Phase 1: Adaptive Trit-Pack Core & Exact Energy-Bound Pruning."""
from __future__ import annotations

import random
import struct
import unittest

from goldend.stars import bitcos_codec as bc
from goldend.stars import trit_layout_router as router


class TestStarsBitcosCodec(unittest.TestCase):
    def test_i2s_golden_vectors_and_lossless_translation(self) -> None:
        golden = [0, 1, -1, 0]
        gaia = bc.pack_i2s(golden, mode="gaia_i2s")
        ms = bc.pack_i2s(golden, mode="ms_i2s")
        self.assertEqual(gaia.hex(), "24")
        self.assertEqual(ms.hex(), "49")
        self.assertEqual(bc.unpack_i2s(gaia, mode="gaia_i2s", n_trits=4), golden)
        self.assertEqual(bc.unpack_i2s(ms, mode="ms_i2s", n_trits=4), golden)
        self.assertEqual(bc.translate_i2s(gaia, "gaia_i2s", "ms_i2s", n_trits=4), ms)
        self.assertEqual(bc.translate_i2s(ms, "ms_i2s", "gaia_i2s", n_trits=4), gaia)

    def test_i2s_fail_closed_rejections(self) -> None:
        with self.assertRaises(ValueError):
            bc.unpack_i2s(b"\xff", mode="gaia_i2s")
        with self.assertRaises(ValueError):
            bc.unpack_i2s(b"\x03", mode="ms_i2s")
        with self.assertRaises(ValueError):
            bc.pack_i2s([0, True, -1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            bc.pack_i2s([0, 2, -1])
        with self.assertRaises(ValueError):
            bc.unpack_i2s(b"\x24", mode="gaia_i2s", n_trits=8)

    def test_base243_exhaustive_and_noncanonical_rejected(self) -> None:
        for val in range(243):
            digits = []
            v = val
            for _ in range(5):
                digits.append(bc.BASE243_DIGIT_DEC[v % 3])
                v //= 3
            packed = bc.pack_base243(digits)
            self.assertEqual(packed, bytes([val]))
            self.assertEqual(bc.unpack_base243(packed, n_trits=5), digits)
        for bad in range(243, 256):
            with self.assertRaises(ValueError):
                bc.unpack_base243(bytes([bad]), n_trits=5)

    def test_bitcos_and_csr_roundtrip_all_edge_lengths(self) -> None:
        rng = random.Random(20261227)
        for n in (0, 1, 2, 4, 5, 7, 8, 9, 15, 16, 63, 64, 65, 256, 513):
            for p_zero in (0.0, 0.33, 0.50, 0.92, 1.0):
                vec = [
                    0 if rng.random() < p_zero else rng.choice((-1, 1))
                    for _ in range(n)
                ]
                self.assertEqual(bc.unpack_i2s(bc.pack_i2s(vec, "gaia_i2s"), "gaia_i2s", n_trits=n), vec)
                self.assertEqual(bc.unpack_i2s(bc.pack_i2s(vec, "ms_i2s"), "ms_i2s", n_trits=n), vec)
                self.assertEqual(bc.unpack_base243(bc.pack_base243(vec), n_trits=n), vec)
                self.assertEqual(bc.unpack_bitcos(bc.pack_bitcos(vec)), vec)
                self.assertEqual(bc.unpack_csr_ternary(bc.pack_csr_ternary(vec)), vec)

    def test_bitcos_crossover_beats_base243_above_z_040(self) -> None:
        n = 24576
        # Pack 93 dense manifest density z ~ 0.333 -> base243 wins
        dense = [0 if (i % 3 == 0) else (1 if i % 3 == 1 else -1) for i in range(n)]
        b243_dense = len(bc.pack_base243(dense))
        bcos_dense = bc.bitcos_payload_bytes(n, sum(1 for t in dense if t != 0))
        self.assertEqual(b243_dense, 4916)
        self.assertLess(b243_dense, bcos_dense)

        # Sparse weights z = 0.50 -> BITCOS strictly beats base243
        sparse50 = [0 if (i % 2 == 0) else (1 if i % 4 == 1 else -1) for i in range(n)]
        b243_sp = len(bc.pack_base243(sparse50))
        bcos_sp = bc.bitcos_payload_bytes(n, sum(1 for t in sparse50 if t != 0))
        self.assertEqual(b243_sp, 4916)
        self.assertEqual(bcos_sp, 4608)
        self.assertLess(bcos_sp, b243_sp)

        # Ultra-sparse z = 0.95 -> CSR-Ternary beats 1.0 bpw
        ultra = [1 if (i % 20 == 0) else 0 for i in range(4096)]
        csr_wire = bc.pack_csr_ternary(ultra)
        self.assertEqual(bc.unpack_csr_ternary(csr_wire), ultra)
        csr_bpw = (8.0 * (len(csr_wire) - 13)) / len(ultra)
        self.assertLess(csr_bpw, 1.0)

    def test_bitcos_and_csr_fail_closed_corruption(self) -> None:
        # Bad magic
        with self.assertRaises(ValueError):
            bc.unpack_bitcos(b"NOPE" + struct.pack("<II", 4, 0))
        # Popcount mismatch
        valid = bytearray(bc.pack_bitcos([1, 0, -1, 0]))
        valid[12] = 0b00000001  # only 1 bit set while nnz == 2
        with self.assertRaises(ValueError):
            bc.unpack_bitcos(bytes(valid))
        # Non-canonical trailing padding bit
        valid2 = bytearray(bc.pack_bitcos([1, 0, -1]))  # n=3, nnz=2
        valid2[12] |= 0b10000000  # unused high bit set
        with self.assertRaises(ValueError):
            bc.unpack_bitcos(bytes(valid2))
        # CSR non-increasing indices
        bad_csr = b"CSRT" + struct.pack("<BII", 2, 10, 2) + struct.pack("<HH", 5, 5) + bytes([0])
        with self.assertRaises(ValueError):
            bc.unpack_csr_ternary(bad_csr)

    def test_codec_selftest_pass(self) -> None:
        res = bc.selftest()
        self.assertEqual(res["selftest"], "PASS")
        self.assertEqual(len(res["close_256"]), 64)
        self.assertEqual(res["close"], res["close_256"][:16])


class TestStarsLayoutRouterAndPruning(unittest.TestCase):
    def test_hysteresis_layout_routing(self) -> None:
        self.assertEqual(router.select_layout(0.335)["layout"], "base243")
        self.assertEqual(router.select_layout(0.39, prev_layout="base243")["layout"], "base243")
        self.assertEqual(router.select_layout(0.39, prev_layout="bitcos")["layout"], "bitcos")
        self.assertEqual(router.select_layout(0.40, prev_layout="bitcos")["layout"], "bitcos")
        self.assertEqual(router.select_layout(0.401)["layout"], "bitcos")
        self.assertEqual(router.select_layout(0.90)["layout"], "csr_ternary")
        self.assertEqual(router.select_layout(0.90, allow_csr=False)["layout"], "bitcos")
        self.assertEqual(router.select_layout(0.90, hot_arena=True)["layout"], "i2_s")

        # Fail-closed on invalid zero_density
        for bad in (float("nan"), float("inf"), -0.01, 1.01, True):
            with self.assertRaises(ValueError):
                router.select_layout(bad)  # type: ignore[arg-type]

    def test_adaptive_pack_unpack_all_layouts(self) -> None:
        vec_dense = [((i * 5 + 1) % 3) - 1 for i in range(64)]
        vec_sparse = [0 if (i % 2 == 0) else (1 if i % 4 == 1 else -1) for i in range(64)]
        vec_ultra = [1 if i in (2, 17, 55) else 0 for i in range(64)]

        e_dense = router.pack_adaptive(vec_dense)
        e_sparse = router.pack_adaptive(vec_sparse)
        e_ultra = router.pack_adaptive(vec_ultra)
        e_hot = router.pack_adaptive(vec_sparse, hot_arena=True)

        self.assertEqual(e_dense["layout"], "base243")
        self.assertEqual(e_sparse["layout"], "bitcos")
        self.assertEqual(e_ultra["layout"], "csr_ternary")
        self.assertEqual(e_hot["layout"], "i2_s")

        self.assertEqual(router.unpack_adaptive(e_dense), vec_dense)
        self.assertEqual(router.unpack_adaptive(e_sparse), vec_sparse)
        self.assertEqual(router.unpack_adaptive(e_ultra), vec_ultra)
        self.assertEqual(router.unpack_adaptive(e_hot), vec_sparse)

    def test_exact_energy_bound_search_zero_false_negatives(self) -> None:
        rng = random.Random(9393)
        dim = 64
        q = [1 if i < 28 else (-1 if i < 36 else 0) for i in range(dim)]
        catalog = []
        for idx in range(120):
            # Mix of dense, medium, and low-energy records so upper-bound prunes heavily
            p_zero = 0.94 if (idx % 3 == 0) else (0.70 if (idx % 3 == 1) else 0.35)
            vec = [0 if rng.random() < p_zero else rng.choice((-1, 1)) for _ in range(dim)]
            catalog.append({"id": f"rec_{idx:03d}", "trits": vec, "path": f"docs/note_{idx:03d}.md"})
        # Inject an exact high-match binary_opaque artifact that must be skipped
        catalog.append({"id": "opaque_gguf", "trits": list(q), "path": "models/local_4b.gguf"})

        for min_dot, top_k in ((4, 5), (6, 3), (10, 10)):
            res = router.exact_energy_bound_search(q, catalog, min_dot=min_dot, top_k=top_k)
            stats = res["filter_stats"]
            self.assertGreater(stats["pruned"], 0)
            self.assertEqual(stats["opaque_skipped"], 1)
            self.assertTrue(stats["exact_zero_fn"])

            # Brute-force oracle over non-opaque entries
            bf = sorted(
                (
                    (router.trit_dot(q, item["trits"]), item["id"])
                    for item in catalog
                    if not router.is_binary_opaque(item["path"])
                    and router.trit_dot(q, item["trits"]) >= min_dot
                ),
                key=lambda x: (-x[0], x[1]),
            )[:top_k]
            got = [(m["dot"], m["id"]) for m in res["matches"]]
            self.assertEqual(got, bf)

    def test_forbidden_paths_and_binary_opaque_guard(self) -> None:
        self.assertTrue(router.is_binary_opaque("models/qwen_4b.gguf"))
        self.assertTrue(router.is_binary_opaque("cache/records.int8"))
        self.assertTrue(router.is_binary_opaque("scenes/track.blend"))
        self.assertFalse(router.is_binary_opaque("docs/ROADMAP.md"))

        for bad_path in (
            "01_Legal/contract.pdf",
            "vault/02_Assets/keys.txt",
            "repos/JuniorSolana/lib.rs",
            "../etc/passwd",
        ):
            with self.assertRaises(ValueError):
                router.assert_safe_stars_path(bad_path)

        with self.assertRaises(ValueError):
            router.assert_safe_stars_path("models/shard.gguf", reject_binary_opaque=True)

    def test_stars_phase1_status_and_control_surface_wiring(self) -> None:
        st = router.stars_phase1_status()
        self.assertTrue(st["ok"])
        self.assertEqual(st["protocol"], "goldend-osai-omega/1")
        self.assertEqual(st["rate"], 0.05)
        self.assertEqual(st["bind"], "127.0.0.1")
        self.assertEqual(st["registry_slots"], 28)
        self.assertFalse(st["registry_slot"])
        inv = st["invariants"]
        self.assertFalse(inv["model_pull"])
        self.assertFalse(inv["watts_measured"])
        self.assertTrue(inv["userspace_only"])
        self.assertFalse(inv["bios_kernel_boot"])
        self.assertFalse(inv["bios_kernel_v00_ready"])
        self.assertFalse(inv["svd"])
        self.assertFalse(inv["parquet"])

        # Additive control-plane hooks agree on stars_phase1 close
        from kernel.engines import pin_registry_rail
        from ports import compute_env, telemetry_rail

        ctrl = pin_registry_rail.build_pin_registry_control_status()
        self.assertTrue(ctrl["ok"])
        self.assertTrue(ctrl["stars_phase1"]["ok"])
        self.assertEqual(ctrl["stars_phase1"]["close"], st["close"])

        harness = pin_registry_rail.build_rail_harness_status()
        self.assertTrue(harness["stars_phase1_ok"])
        self.assertEqual(harness["stars_phase1_close"], st["close"])

        tr = telemetry_rail.pin_registry_rail_receipt()
        self.assertTrue(tr["stars_phase1_ok"])
        self.assertEqual(tr["stars_phase1_close"], st["close"])

        ce = compute_env.pin_registry_rail_summary()
        self.assertTrue(ce["stars_phase1_ok"])
        self.assertEqual(ce["stars_phase1_close"], st["close"])


if __name__ == "__main__":
    unittest.main()
