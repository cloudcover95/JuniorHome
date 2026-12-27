#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Focused unit tests for MemSys operability, I2_S protocol optimization, and JuniorFetch/JuniorLLM adjacency."""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.bench import i2s_protocol_opt  # noqa: E402
from kernel.bench import trit_score_filter  # noqa: E402
from kernel.engines import fetch_adapter  # noqa: E402
from kernel.ui import desktop_server  # noqa: E402


class TestI2SProtocolOptimization(unittest.TestCase):
    def test_exact_parity_and_selftest(self) -> None:
        parity = i2s_protocol_opt.verify_parity()
        self.assertTrue(parity["ok"])
        self.assertEqual(parity["mismatches"], 0)
        self.assertEqual(parity["max_dev"], 0.0)
        self.assertTrue(parity["junior_absmean_reference_ok"])

        st = i2s_protocol_opt.selftest()
        self.assertEqual(st["selftest"], "PASS")
        self.assertEqual(st["protocol"], "goldend-osai-omega/1")
        self.assertEqual(st["rate"], 0.05)
        self.assertFalse(st["watts_measured"])
        self.assertFalse(st["m4_claimed"])
        self.assertEqual(st["c_kernel_owner"], "goldend")

    def test_batch_matches_reference_exact(self) -> None:
        q = fetch_adapter.text_to_i2s_hex("memsys palace juniorfetch i2s hamming query")
        cands = [
            "",
            "00",
            "ff55aa",
            fetch_adapter.text_to_i2s_hex("memsys topological knowledge graph"),
            fetch_adapter.text_to_i2s_hex("juniorfetch offline rag adapter"),
            q,
        ]
        ref = [fetch_adapter.i2s_hamming(q, c) for c in cands]
        opt = i2s_protocol_opt.i2s_hamming_batch(q, cands)
        self.assertEqual(ref, opt)

    def test_host_benchmark_schema_honest(self) -> None:
        res = i2s_protocol_opt.run_host_benchmark(iterations=200, batch_size=16, batch_rounds=5)
        self.assertTrue(res["ok"])
        self.assertEqual(res["protocol"], "goldend-osai-omega/1")
        self.assertEqual(res["rate"], 0.05)
        self.assertEqual(res["bind"], "127.0.0.1")
        self.assertFalse(res["model_pull"])
        self.assertFalse(res["watts_measured"])
        self.assertFalse(res["m4_claimed"])
        self.assertFalse(res["svd"])
        self.assertEqual(res["c_kernel_owner"], "goldend")
        self.assertEqual(res["parity"]["mismatches"], 0)
        self.assertGreater(res["pairwise"]["reference_ms"], 0.0)
        self.assertGreater(res["pairwise"]["optimized_ms"], 0.0)
        self.assertEqual(len(res["close"]), 16)


class TestMemsysAndAdjacencyLoopbackSurface(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        port_box = {"port": 0}
        handler_cls = desktop_server.make_handler(port_box)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        cls.port = cls.httpd.server_address[1]
        port_box["port"] = cls.port
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _get(self, path: str) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        with urllib.request.urlopen(url, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_status(self, path: str) -> int:
        url = f"http://127.0.0.1:{self.port}{path}"
        req = urllib.request.Request(
            url,
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            return exc.code

    def test_memsys_status_get_200_and_post_404(self) -> None:
        status, data = self._get("/api/memsys/status")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertTrue(data["read_only"])
        self.assertEqual(data["protocol"], "goldend-osai-omega/1")
        self.assertEqual(data["rate"], 0.05)
        self.assertEqual(data["bind"], "127.0.0.1")
        self.assertFalse(data["model_pull"])
        self.assertFalse(data["daemon_started"])
        self.assertFalse(data["watts_measured"])
        self.assertFalse(data["svd"])
        self.assertFalse(data["hid_on_equity"])
        self.assertFalse(data["home_is_linux_kernel_tree"])
        self.assertEqual(data["c_kernel_owner"], "goldend")
        self.assertFalse(data["land_is_c_kernel"])
        self.assertFalse(data["sea_is_c_kernel"])
        self.assertFalse(data["sea_registry_slot"])
        self.assertEqual(data["registry_module"]["slot"], 5)
        self.assertEqual(data["registry_module"]["slug"], "JuniorMemSys")
        self.assertEqual(data["pin_registry"]["modules"], 25)
        self.assertFalse(data["pin_registry"]["sea_slot_present"])
        self.assertFalse(data["pin_registry"]["slot26_present"])
        self.assertTrue(data["surfaces"]["memsys_palace"]["msis_verified"])
        self.assertFalse(data["surfaces"]["memsys_palace"]["ml_kem"])
        self.assertEqual(data["surfaces"]["juniorllm_memory_backend"]["status"], "stub_unconnected")
        self.assertTrue(data["surfaces"]["i2s_protocol_opt"]["parity_ok"])
        self.assertEqual(len(data["close"]), 16)

        # Deterministic close across calls
        _, data2 = self._get("/api/memsys/status")
        self.assertEqual(data["close"], data2["close"])

        # Read-only: POST rejected with 404
        self.assertEqual(self._post_status("/api/memsys/status"), 404)

    def test_adjacency_status_get_200_and_post_404(self) -> None:
        status, data = self._get("/api/adjacency/status")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertTrue(data["read_only"])
        self.assertEqual(data["protocol"], "goldend-osai-omega/1")
        self.assertEqual(data["rate"], 0.05)
        self.assertEqual(data["bind"], "127.0.0.1")
        self.assertFalse(data["model_pull"])
        self.assertFalse(data["daemon_started"])
        self.assertFalse(data["watts_measured"])
        self.assertFalse(data["svd"])
        self.assertEqual(data["c_kernel_owner"], "goldend")
        self.assertFalse(data["sea_registry_slot"])

        jf = data["junior_fetch"]
        self.assertEqual(jf["slot"], 6)
        self.assertEqual(jf["visibility"], "public")
        self.assertTrue(jf["binding_present"])
        self.assertTrue(jf["offline_rag_ready"])
        self.assertFalse(jf["model_pull"])
        self.assertEqual(len(jf["gaia_receipt"]["close"]), 16)

        jl = data["junior_llm"]
        self.assertEqual(jl["visibility"], "private_companion")
        self.assertTrue(jl["companion_overlay_declared"])
        self.assertFalse(jl["in_25_public_registry"])
        self.assertFalse(jl["cloned"])
        self.assertFalse(jl["clone_attempted"])
        self.assertFalse(jl["model_pull"])
        self.assertFalse(jl["daemon_started"])
        self.assertFalse(jl["pointers_module"]["runtime_active"])

        # Deterministic close across calls
        _, data2 = self._get("/api/adjacency/status")
        self.assertEqual(data["close"], data2["close"])

        # Read-only: POST rejected with 404
        self.assertEqual(self._post_status("/api/adjacency/status"), 404)

    def test_trit_score_filter_chained_closes_untouched(self) -> None:
        land = trit_score_filter.execute("land")
        sea = trit_score_filter.execute("sea")
        self.assertEqual((land["kept"], land["total"], land["close"]), (33, 40, "8328162180324b3d"))
        self.assertEqual((sea["kept"], sea["total"], sea["close"]), (33, 40, "a310437101d52562"))


if __name__ == "__main__":
    unittest.main()
