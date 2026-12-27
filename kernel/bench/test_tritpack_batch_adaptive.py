# kernel/bench/test_tritpack_batch_adaptive.py
from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path

from kernel.bench.bench_adaptive_l1_and_slices import (
    _TpbBatchStats,
    choose_l1_strategy,
    cross_check_identity_surfaces,
    load_batch_lib,
    run_batch_parity_and_bench,
)
from kernel.bench.tritpack_compute_layer import build_packed_matrix, to_bitplanes
from kernel.c11.l1_cache import compile_l1_cached

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "kernel" / "c11" / "tritpack_batch_adaptive.c"
HDR = REPO_ROOT / "kernel" / "c11" / "tritpack_batch_adaptive.h"


class TritpackBatchAdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_batch_lib()

    def test_strict_c11_compile_outside_tree(self):
        with tempfile.TemporaryDirectory(prefix="jc-tritpack-batch-") as td:
            so = Path(td) / "libtritpack_batch_adaptive.so"
            cp = subprocess.run(
                [
                    "cc", "-O2", "-ffp-contract=off", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", "-o", str(so), str(SRC),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(cp.returncode, 0, cp.stderr)
            self.assertTrue(so.is_file())
            self.assertFalse(str(so.resolve()).startswith(str(REPO_ROOT.resolve())))
        cached = compile_l1_cached(SRC, HDR)
        self.assertTrue(cached.is_file())
        self.assertFalse(str(cached.resolve()).startswith(str(REPO_ROOT.resolve())))
        self.assertIn("juniorhome", str(cached))
        again = compile_l1_cached(SRC, HDR)
        self.assertEqual(cached, again)

    def test_choose_l1_strategy(self):
        self.assertEqual(choose_l1_strategy(64, 5), "l1_2bitcount_word_matrix")
        self.assertEqual(choose_l1_strategy(32, 5), "l1_2bitcount_word_matrix")
        self.assertEqual(choose_l1_strategy(65, 5), "l1_pure_dist_topk_k5")
        self.assertEqual(choose_l1_strategy(256, 5), "l1_pure_dist_topk_k5")

    def test_exact_topk_parity_both_shapes(self):
        a = run_batch_parity_and_bench(64, 384, 32, 5, False, self.lib)
        b = run_batch_parity_and_bench(256, 1024, 16, 5, True, self.lib)
        self.assertTrue(a["exact_topk_parity"])
        self.assertTrue(b["exact_topk_parity"])
        self.assertEqual(a["adaptive_pick"], "l1_2bitcount_word_matrix")
        self.assertEqual(b["adaptive_pick"], "l1_pure_dist_topk_k5")

    def test_invalid_trit_and_arg_rejection(self):
        lib = self.lib
        rows = [[1, 0, -1, 1], [0, 1, 0, -1], [-1, -1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0]]
        mat = build_packed_matrix(rows)
        n_rows = len(rows)
        dim = 4
        k_top = 2
        q = [1, 0, -1, 1]
        q_i8 = (ctypes.c_int8 * dim)(*q)
        raw = bytearray(mat.rows_i2s)
        r_u8 = (ctypes.c_uint8 * len(raw)).from_buffer_copy(bytes(raw))
        out_idx = (ctypes.c_int64 * k_top)()
        out_keys = (ctypes.c_int64 * k_top)()
        stats = _TpbBatchStats()
        rc = lib.tp_pure_dist_topk_batch_i2s(q_i8, 1, r_u8, n_rows, dim, k_top, out_idx, out_keys, ctypes.byref(stats))
        self.assertEqual(rc, 0)

        bad_q = (ctypes.c_int8 * dim)(1, 2, -1, 0)
        rc = lib.tp_pure_dist_topk_batch_i2s(bad_q, 1, r_u8, n_rows, dim, k_top, out_idx, out_keys, ctypes.byref(stats))
        self.assertEqual(rc, -2)

        bad_rows = bytearray(mat.rows_i2s)
        bad_rows[0] |= 0x03  # first trit code 0b11
        bad_u8 = (ctypes.c_uint8 * len(bad_rows)).from_buffer_copy(bytes(bad_rows))
        rc = lib.tp_pure_dist_topk_batch_i2s(q_i8, 1, bad_u8, n_rows, dim, k_top, out_idx, out_keys, ctypes.byref(stats))
        self.assertEqual(rc, -2)

        rc = lib.tp_pure_dist_topk_batch_i2s(q_i8, 1, r_u8, n_rows, dim, 0, out_idx, out_keys, ctypes.byref(stats))
        self.assertEqual(rc, -1)
        rc = lib.tp_pure_dist_topk_batch_i2s(q_i8, 1, r_u8, n_rows, dim, 6, out_idx, out_keys, ctypes.byref(stats))
        self.assertEqual(rc, -3)

        rc = lib.tp_route_key_matrix_planes(None, None, None, 1, None, None, None, 1, 1, None)
        self.assertEqual(rc, -1)

        p, n, e = to_bitplanes(q)
        qp = (ctypes.c_uint64 * 1)(p)
        qn = (ctypes.c_uint64 * 1)(n)
        eq = (ctypes.c_int64 * 1)(e)
        rp = (ctypes.c_uint64 * len(mat.rp_words))(*mat.rp_words)
        rn = (ctypes.c_uint64 * len(mat.rn_words))(*mat.rn_words)
        er = (ctypes.c_int64 * n_rows)(*mat.energies)
        keys = (ctypes.c_int64 * n_rows)()
        rc = lib.tp_route_key_matrix_planes(qp, qn, eq, 1, rp, rn, er, n_rows, 0, keys)
        self.assertEqual(rc, -1)

    def test_three_surface_identity_convergence(self):
        rep = cross_check_identity_surfaces()
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["modules"], 28)
        self.assertIs(rep["auto_repair"], False)
        self.assertEqual(rep["status"], "no_drift")
        self.assertEqual(rep["identity_seal_16"], "d8df6485f6644e34")


if __name__ == "__main__":
    unittest.main()
