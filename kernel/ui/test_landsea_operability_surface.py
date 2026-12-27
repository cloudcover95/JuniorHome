#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Tests for LandvsSea architecture optimizations, C11 probe caching,
GET /api/landsea/operability, GET/POST /api/landsea/handoff, and desktop UI ties."""
from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from kernel.engines import drive_adapter, fsd_drive_rail
from kernel.ui import desktop_server
from ports import landsea_bridge

REPO_ROOT = Path(__file__).resolve().parents[2]
DESKTOP = REPO_ROOT / "ui" / "desktop.html"
ROOT_TOKENS = {
    "--bg": "#0c0f14",
    "--text": "#dce3ec",
    "--cyan": "#58c4dd",
    "--maroon": "#8b2346",
    "--gold": "#d4af37",
    "--sea-purple": "#7c4dff",
    "--sea-violet": "#b78cff",
    "--sea-cyan": "#4fe3d0",
}


class _Server:
    def __enter__(self):
        box = {"port": 0}
        self.server = ThreadingHTTPServer((desktop_server.HOST, 0), desktop_server.make_handler(box))
        self.port = int(self.server.server_address[1])
        box["port"] = self.port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)

    def req(self, method: str, path: str, body: dict | None = None):
        conn = http.client.HTTPConnection(desktop_server.HOST, self.port, timeout=60)
        headers = {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()
        return resp.status, json.loads(raw)


class LandvsSeaOptimizationTests(unittest.TestCase):
    def test_unified_sea_envelope_parity(self):
        summary = landsea_bridge.sea_envelope_summary()
        handoff = landsea_bridge.sea_domain_envelope_shoreline_handoff()
        self.assertTrue(summary["ok"])
        self.assertTrue(handoff["ok"])
        self.assertFalse(summary["registry_slot"])
        self.assertFalse(handoff["registry_slot"])
        self.assertEqual(summary["layer_used"], handoff["layer_used"])
        self.assertEqual(summary["close"], handoff["close"])
        self.assertEqual(summary["ledger_close"], handoff["ledger_close"])

    def test_unified_junior_drive_slot17_envelopes(self):
        fsd_sum = fsd_drive_rail.land_pin_envelope_summary()
        fsd_rep = fsd_drive_rail.junior_drive_land_pin_envelope()
        da_sum = drive_adapter.land_pin_envelope_summary()
        da_rep = drive_adapter.land_pin_envelope_report()
        self.assertEqual(fsd_sum["slot"], 17)
        self.assertEqual(fsd_rep["slot"], 17)
        self.assertTrue(fsd_sum["canonical_i2s_parity"])
        self.assertTrue(fsd_rep["canonical_i2s_parity"])
        self.assertEqual(fsd_sum["sample_i2s_hex"], fsd_rep["sample_i2s_hex"])
        self.assertEqual(da_sum["sample_i2s_hex"], da_rep["sample_i2s_hex"])
        self.assertEqual(da_sum["kinematic_safety"], "ackermann_bicycle_lidar_ttc")
        self.assertEqual(da_rep["surfaced_via"], "kernel.engines.drive_adapter")
        self.assertTrue(fsd_sum["touring_canonical"])
        self.assertTrue(fsd_rep["touring_canonical"])

    def test_landsea_operability_snapshot_single_pass(self):
        snap = landsea_bridge.landsea_operability_snapshot()
        self.assertTrue(snap["ok"])
        self.assertTrue(snap["read_only"])
        self.assertFalse(snap["actuation"])
        self.assertFalse(snap["model_pull"])
        self.assertFalse(snap["watts_measured"])
        self.assertTrue(snap["userspace_only"])
        self.assertFalse(snap["bios_kernel_boot"])
        self.assertEqual(snap["touring_vehicle"], "Touring")
        self.assertEqual(snap["seacraft_vessel"], "SeaCraft")
        self.assertRegex(snap["close"], r"^[0-9a-f]{16}$")
        self.assertEqual(snap["prev"], snap["shoreline_handoff"]["close"])

    def test_c11_probe_bounded_cache_and_refresh(self):
        desktop_server._TRITPACK_PROBE_CACHE.clear()
        p1 = desktop_server.landsea_c_parity_probe(refresh=False)
        self.assertFalse(p1.get("cache_hit"))
        p2 = desktop_server.landsea_c_parity_probe(refresh=False)
        if p1.get("parity_checked"):
            self.assertTrue(p2.get("cache_hit"))
            self.assertEqual(p2["max_dev"], 0.0)
            p3 = desktop_server.landsea_c_parity_probe(refresh=True)
            self.assertFalse(p3.get("cache_hit"))
            self.assertEqual(p3["max_dev"], 0.0)
        self.assertEqual(p1["c_kernel_owner"], "goldend")
        self.assertTrue(p1["compiled_outside_repo"])


class DesktopLandvsSeaOperabilityRouteTests(unittest.TestCase):
    def test_operability_and_handoff_routes(self):
        with _Server() as srv:
            st, op = srv.req("GET", "/api/landsea/operability")
            self.assertEqual(st, 200)
            self.assertTrue(op["ok"])
            self.assertTrue(op["read_only"])
            self.assertFalse(op["actuation"])
            self.assertEqual(op["bind"], "127.0.0.1")
            self.assertEqual(op["touring_vehicle"], "Touring")
            self.assertEqual(op["seacraft_vessel"], "SeaCraft")
            reg = op["pin_registry"]
            self.assertEqual(reg["total_modules"], 25)
            self.assertFalse(reg["sea_slot_present"])
            self.assertFalse(reg["slot26_present"])
            self.assertEqual(
                reg["runtime_counts"],
                {"vault": 4, "media": 3, "notes": 4, "stock": 3, "cad": 3, "os": 8},
            )
            self.assertTrue(op["mcp_readiness"]["ok"])
            self.assertGreaterEqual(op["mcp_readiness"]["trinity_count"], 8)
            self.assertGreaterEqual(op["mcp_readiness"]["ap_count"], 11)

            # Runtime bucket filter
            st_cad, op_cad = srv.req("GET", "/api/landsea/operability?runtime=cad")
            self.assertEqual(st_cad, 200)
            self.assertEqual(op_cad["pin_registry"]["total_modules"], 25)
            self.assertEqual(op_cad["pin_registry"]["filtered_count"], 3)
            self.assertIn("JuniorDrive", [m["slug"] for m in op_cad["pin_registry"]["modules"]])

            # Additive enrichment of /api/landsea/status
            st_ls, ls = srv.req("GET", "/api/landsea/status")
            self.assertEqual(st_ls, 200)
            self.assertTrue(ls["ok"])
            self.assertIn("sea_envelope", ls)
            self.assertIn("land_pin_envelope", ls)
            self.assertFalse(ls["sea_envelope"]["registry_slot"])
            self.assertEqual(ls["land_pin_envelope"]["slot"], 17)

            # Read-only GET & POST /api/landsea/handoff
            st_hg, hg = srv.req("GET", "/api/landsea/handoff")
            self.assertEqual(st_hg, 200)
            self.assertTrue(hg["ok"])
            self.assertFalse(hg["actuation"])
            self.assertFalse(hg["sea_registry_slot"])
            st_hp, hp = srv.req("POST", "/api/landsea/handoff", {"prefer_federated": True})
            self.assertEqual(st_hp, 200)
            self.assertTrue(hp["ok"])
            self.assertEqual(hp["touring_vehicle"], "Touring")
            self.assertEqual(hp["seacraft_vessel"], "SeaCraft")
            self.assertEqual(hp["close"], hg["close"])

            # /api/tritpack/status?refresh=1
            st_tp, tp = srv.req("GET", "/api/tritpack/status?refresh=1")
            self.assertEqual(st_tp, 200)
            self.assertTrue(tp["ok"])
            if tp["landsea_c_accelerator"].get("parity_checked"):
                self.assertFalse(tp["landsea_c_accelerator"].get("cache_hit"))

    def test_desktop_html_tokens_operability_and_js_syntax(self):
        html = DESKTOP.read_text(encoding="utf-8")
        self.assertNotIn("land" + "rover", html.lower())
        for tok, val in ROOT_TOKENS.items():
            self.assertIn(f"{tok}: {val};", html)
        for elem_id in (
            'id="landsea-operability-surface"',
            'id="ops-bucket-bar"',
            'id="ops-module-list"',
            'id="btn-ops-c11-refresh"',
            'id="btn-ops-handoff"',
            'id="btn-ops-mcp"',
            'id="ops-result-line"',
        ):
            self.assertIn(elem_id, html)
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
        self.assertEqual(len(scripts), 2)
        node = shutil.which("node")
        if node:
            for idx, body in enumerate(scripts):
                cp = subprocess.run([node, "--check"], input=body, text=True, capture_output=True, timeout=15)
                self.assertEqual(cp.returncode, 0, f"script[{idx}] failed node --check: {cp.stderr}")


if __name__ == "__main__":
    unittest.main()
