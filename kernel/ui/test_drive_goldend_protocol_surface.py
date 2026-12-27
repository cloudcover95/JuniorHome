#!/usr/bin/env python3
"""Tests for read-only GET /api/drive/status and GET /api/protocol/status on 127.0.0.1 desktop_server."""
from __future__ import annotations

import importlib.util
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

from kernel.bench import i2s_protocol_opt, trit_score_filter
from kernel.ui import desktop_server


def _load_envelope_module():
    env_path = REPO_ROOT / "bench" / "landsea" / "envelope.py"
    spec = importlib.util.spec_from_file_location("test_bench_landsea_envelope", env_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class DriveAndGoldendProtocolSurfaceTests(unittest.TestCase):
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
        cls.thread.join(timeout=2)

    def _get(self, path: str):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_status(self, path: str) -> int:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            return exc.code

    def test_drive_status_get_200_and_post_404(self) -> None:
        code, data = self._get("/api/drive/status")
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["route"], "/api/drive/status")
        self.assertTrue(data["read_only"])
        self.assertEqual(data["protocol"], "goldend-osai-omega/1")
        self.assertEqual(data["rate"], 0.05)
        self.assertEqual(data["bind"], "127.0.0.1")
        self.assertFalse(data["model_pull"])
        self.assertFalse(data["daemon_started"])
        self.assertFalse(data["watts_measured"])
        self.assertFalse(data["m4_claimed"])
        self.assertFalse(data["svd"])
        self.assertTrue(data["no_svd"])
        self.assertFalse(data["hid_on_equity"])
        self.assertFalse(data["equity_path"])
        self.assertFalse(data["actuation"])
        self.assertFalse(data["home_is_linux_kernel_tree"])
        self.assertFalse(data["land_is_c_kernel"])
        self.assertFalse(data["sea_is_c_kernel"])
        self.assertFalse(data["sea_registry_slot"])
        self.assertEqual(data["c_kernel_owner"], "goldend")

        self.assertEqual(data["pin_registry"]["modules"], 25)
        self.assertFalse(data["pin_registry"]["sea_slot_present"])
        self.assertFalse(data["pin_registry"]["slot26_present"])
        self.assertEqual(data["registry_module"]["slot"], 17)
        self.assertEqual(data["registry_module"]["slug"], "JuniorDrive")

        env = data["land_pin_envelope"]
        self.assertEqual(env["repo"], "JuniorDrive")
        self.assertEqual(env["envelope_commit"], "64083f3")
        self.assertEqual(env["domain"], "land")
        self.assertEqual(env["runtime"], "cad")
        self.assertEqual(env["slot"], 17)
        self.assertEqual(env["land" + "rover_hits"], 0)
        self.assertTrue(env["trademark_hygiene_ok"])
        self.assertFalse(env["c_kernel"])
        self.assertEqual(env["c_kernel_owner"], "goldend")
        self.assertFalse(env["actuation"])
        self.assertFalse(env["hid_on_equity"])

        self.assertEqual(data["drive_adapter_report"]["envelope_commit"], "64083f3")
        self.assertEqual(data["compute_env_summary"]["repo"], "JuniorDrive")
        self.assertEqual(len(data["close"]), 16)

        # Deterministic close across repeated calls
        _, data2 = self._get("/api/drive/status")
        self.assertEqual(data["close"], data2["close"])

        # Read-only: POST rejected
        self.assertEqual(self._post_status("/api/drive/status"), 404)

    def test_protocol_status_dynamic_envelope_drift_and_i2s_close(self) -> None:
        code, data = self._get("/api/protocol/status")
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["route"], "/api/protocol/status")
        self.assertTrue(data["read_only"])
        self.assertEqual(data["protocol"], "goldend-osai-omega/1")
        self.assertEqual(data["rate"], 0.05)
        self.assertEqual(data["bind"], "127.0.0.1")
        self.assertFalse(data["model_pull"])
        self.assertFalse(data["daemon_started"])
        self.assertFalse(data["watts_measured"])
        self.assertFalse(data["m4_claimed"])
        self.assertFalse(data["svd"])
        self.assertTrue(data["no_svd"])
        self.assertFalse(data["hid_on_equity"])
        self.assertFalse(data["home_is_linux_kernel_tree"])
        self.assertFalse(data["land_is_c_kernel"])
        self.assertFalse(data["sea_is_c_kernel"])
        self.assertFalse(data["sea_registry_slot"])
        self.assertEqual(data["c_kernel_owner"], "goldend")

        # Dynamic import of bench/landsea/envelope.py verified against direct call
        env_mod = _load_envelope_module()
        expected_env = env_mod.build_placement_envelope()
        self.assertTrue(data["envelope_source"]["dynamic_import"])
        self.assertEqual(data["envelope_source"]["source_path"], "bench/landsea/envelope.py")
        self.assertEqual(data["envelope_source"]["close"], expected_env["close"])
        self.assertEqual(data["envelope_placement"], expected_env)

        placement = data["envelope_placement"]["placement"]
        self.assertEqual(placement["land"]["required"], "L0")
        self.assertIn("L1", placement["land"]["optional"])
        self.assertEqual(placement["sea"]["required"], "L0")
        self.assertIn("L1", placement["sea"]["optional"])
        self.assertFalse(placement["sea"]["registry_slot"])
        self.assertEqual(placement["trit_inference"]["default"], "L0")
        self.assertIn("L3", placement["trit_inference"]["optional"])
        self.assertEqual(placement["trit_inference"]["owner"], "goldend")
        self.assertTrue(data["envelope_placement"]["flags_all_false"])
        self.assertTrue(data["envelope_placement"]["no_svd"])

        # identity_drift == false
        drift = data["identity_drift"]
        self.assertFalse(drift["flagged"])
        self.assertFalse(drift["has_drift"])
        self.assertEqual(drift["canonical_registry_slots"], 25)
        self.assertFalse(drift["sea_registry_slot"])

        # I2_S Hamming optimization close
        expected_i2s = i2s_protocol_opt.selftest()
        i2s = data["i2s_hamming_opt"]
        self.assertEqual(i2s["selftest"], "PASS")
        self.assertEqual(i2s["close"], "d67cfd6206ee7d67")
        self.assertEqual(i2s["close"], expected_i2s["close"])
        self.assertEqual(i2s["parity"]["mismatches"], 0)
        self.assertEqual(i2s["parity"]["max_dev"], 0.0)
        self.assertFalse(i2s["watts_measured"])
        self.assertFalse(i2s["m4_claimed"])
        self.assertFalse(i2s["svd"])

        self.assertEqual(len(data["close"]), 16)
        _, data2 = self._get("/api/protocol/status")
        self.assertEqual(data["close"], data2["close"])

        # Read-only: POST rejected
        self.assertEqual(self._post_status("/api/protocol/status"), 404)

    def test_trit_score_filter_closes_unchanged(self) -> None:
        land = trit_score_filter.execute("land")
        sea = trit_score_filter.execute("sea")
        self.assertEqual(land["kept"], 33)
        self.assertEqual(land["total"], 40)
        self.assertEqual(land["close"], "8328162180324b3d")
        self.assertEqual(sea["close"], "a310437101d52562")


if __name__ == "__main__":
    unittest.main()
