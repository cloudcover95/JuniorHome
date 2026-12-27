#!/usr/bin/env python3
"""Tests for ports/tile32k. Protocol goldend-osai-omega/1. User-space only."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOD = HERE.parent
REPO = MOD.parents[1]
sys.path.insert(0, str(MOD))

import tile32k as t  # noqa: E402


class Tile32kTests(unittest.TestCase):
    def test_config_invariants(self):
        conf = t.load_conf()
        self.assertEqual(conf["protocol"], "goldend-osai-omega/1")
        self.assertEqual(conf["bind"], "127.0.0.1")
        self.assertEqual(conf["rate"], "0.05")
        self.assertEqual(conf["model_pull"], "false")
        self.assertEqual(int(conf["tile_bytes"]), 32768)

    def test_profile_counts(self):
        expect = {
            "6m": 5639424,
            "4b": 4018105344,
            "12b": 12323804160,
            "24b": 23791000064,
            "24b+": 70553706496,
        }
        for name, n in expect.items():
            self.assertEqual(t.footprint(name)["total_params"], n, name)

    def test_unknown_scale(self):
        with self.assertRaises(ValueError):
            t.footprint("70b")

    def test_i2s_denser_and_tile_fit(self):
        rows = t.run_bench(elems=4096, reps=2)
        by = {(r["fmt"], r["layers"]): r for r in rows}
        self.assertEqual(len(rows), 16)
        for layers in (8, 16, 32, 64):
            checks = {by[(f, layers)]["checksum"] for f in ("fp32", "fp16", "int8", "i2s")}
            self.assertEqual(len(checks), 1)
            self.assertLess(by[("i2s", layers)]["total_bytes"], by[("int8", layers)]["total_bytes"])
            self.assertLess(by[("int8", layers)]["total_bytes"], by[("fp16", layers)]["total_bytes"])
            self.assertLess(by[("fp16", layers)]["total_bytes"], by[("fp32", layers)]["total_bytes"])
        self.assertTrue(by[("i2s", 16)]["fit"])
        self.assertFalse(by[("i2s", 32)]["fit"])
        self.assertEqual(by[("fp32", 64)]["tiles_needed"], 32)
        self.assertEqual(by[("i2s", 8)]["spill_bytes"], 0)

    def test_flip_rails_userspace(self):
        body = t.flip("12b", "both")
        self.assertEqual(body["scale"], "12b")
        self.assertFalse(body["kernel_boundary"])
        self.assertEqual(body["privilege"], "ring3_userspace")
        self.assertTrue(body["llm"]["goldend_local_infer_present"])
        self.assertTrue(body["web3node"]["trit_cache_present"])
        self.assertFalse(body["model_pull"])
        self.assertEqual(body["bind"], "127.0.0.1")

    def test_fetch_and_memsys(self):
        chunks = t.fetch_chunks("tile budget " * 200)
        self.assertGreater(len(chunks), 1)
        drift = t.memsys_layer_drift(layers=4, dim=32)
        self.assertEqual(len(drift["pairs"]), 3)
        self.assertGreaterEqual(drift["pairs"][0]["drift"], 0.0)
        self.assertLessEqual(drift["pairs"][0]["drift"], 1.0)

    def test_no_javascript(self):
        bad = [p.name for p in MOD.rglob("*") if p.suffix.lower() in {".js", ".mjs", ".cjs"}]
        self.assertEqual(bad, [])

    def test_arm64_checksum_parity(self):
        if not shutil.which("aarch64-linux-gnu-gcc") or not shutil.which("qemu-aarch64"):
            self.skipTest("aarch64 cross tools not installed")
        xbin = t.build_bin("gcc")
        abin = Path(str(xbin) + ".arm")
        try:
            t.build_bin("aarch64-linux-gnu-gcc", out=abin, extra=["-static"])
            x = t.run_bench(elems=4096, reps=1, binary=xbin)
            a = t.run_bench(elems=4096, reps=1, runner=["qemu-aarch64"], binary=abin)
        finally:
            for p in (xbin, abin):
                try:
                    p.unlink()
                except OSError:
                    pass
        self.assertEqual(
            [(r["fmt"], r["layers"], r["checksum"], r["total_bytes"], r["spill_bytes"]) for r in x],
            [(r["fmt"], r["layers"], r["checksum"], r["total_bytes"], r["spill_bytes"]) for r in a],
        )


if __name__ == "__main__":
    unittest.main()
