#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Additive tests for read-only GET /api/tritpack/status and the desktop Inference & TritPack panel."""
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
from unittest import mock

from kernel.ui import desktop_server

REPO_ROOT = Path(__file__).resolve().parents[2]
DESKTOP = REPO_ROOT / "ui" / "desktop.html"
ROOT_TOKENS = {
    "--bg": "#0c0f14", "--text": "#dce3ec", "--cyan": "#58c4dd",
    "--maroon": "#8b2346", "--gold": "#d4af37",
    "--sea-purple": "#7c4dff", "--sea-violet": "#b78cff", "--sea-cyan": "#4fe3d0",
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

    def get(self, path, headers=None):
        conn = http.client.HTTPConnection(desktop_server.HOST, self.port, timeout=60)
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, data


def _artifacts():
    return sorted(str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.rglob("*")
                  if p.suffix == ".so" or p.name == "__pycache__")


class TritpackStatusRouteTests(unittest.TestCase):
    def test_route_same_loopback_server_and_invariants(self):
        self.assertEqual(desktop_server.HOST, "127.0.0.1")
        with _Server() as srv:
            for path in ("/api/audit/status", "/api/landsea/status", "/api/telemetry/status",
                         "/api/ecosystem/status", "/api/trit/status", "/api/trit-score/status"):
                self.assertEqual(srv.get(path)[0], 200, path)
            status, data = srv.get("/api/tritpack/status")
        self.assertEqual(status, 200)
        p = json.loads(data)
        self.assertEqual(p["route"], "/api/tritpack/status")
        self.assertTrue(p["read_only"])
        self.assertEqual(p["protocol"], "goldend-osai-omega/1")
        self.assertEqual(p["rate"], 0.05)
        self.assertIs(p["model_pull"], False)
        self.assertEqual(p["bind"], "127.0.0.1")
        self.assertIs(p["hid_on_equity"], False)
        self.assertIs(p["home_is_linux_kernel_tree"], False)
        self.assertIs(p["watts_measured"], False)
        self.assertIs(p["svd"], False)
        self.assertEqual(p["c_kernel_owner"], "goldend")
        self.assertIs(p["land_is_c_kernel"], False)
        self.assertIs(p["sea_is_c_kernel"], False)

    def test_registry_25_no_sea_no_slot26(self):
        p = desktop_server.build_tritpack_status()
        reg = p["pin_registry"]
        self.assertEqual(reg["modules"], 25)
        self.assertIs(reg["sea_slot_present"], False)
        self.assertIs(reg["slot26_present"], False)
        self.assertNotIn(26, reg["slots"])
        self.assertIs(p["identity_note"]["slot26_added_to_pin_registry"], False)

    def test_filter_closes_unchanged(self):
        f = desktop_server.build_tritpack_status()["trit_score_filter"]
        self.assertEqual((f["land"]["kept"], f["land"]["total"], f["land"]["close"]), (33, 40, "8328162180324b3d"))
        self.assertEqual((f["sea"]["kept"], f["sea"]["total"], f["sea"]["close"]), (33, 40, "a310437101d52562"))

    def test_envelope_placement(self):
        e = desktop_server.build_tritpack_status()["envelope_placement"]
        self.assertEqual(e["land"]["required"], "L0")
        self.assertEqual(e["sea"]["required"], "L0")
        self.assertIs(e["sea"]["registry_slot"], False)
        self.assertIn("L3", e["trit_inference"]["optional"])
        self.assertEqual(e["trit_inference"]["owner"], "goldend")
        self.assertIs(e["no_svd"], True)
        self.assertIs(e["flags_all_false"], True)

    def test_route_rejects_foreign_host(self):
        with _Server() as srv:
            status, _ = srv.get("/api/tritpack/status", headers={"Host": "rebind.attacker.example"})
        self.assertNotEqual(status, 200)

    def test_route_is_deterministic(self):
        a = desktop_server.build_tritpack_status()
        b = desktop_server.build_tritpack_status()
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))


class LandseaCParityTests(unittest.TestCase):
    def test_c11_parity_vs_python_reference(self):
        before = _artifacts()
        k = desktop_server.landsea_c_parity_probe()
        self.assertIs(k["optional_accelerator"], True)
        self.assertEqual(k["reference"], "python")
        self.assertEqual(k["c_kernel_owner"], "goldend")
        self.assertIs(k["watts_measured"], False)
        self.assertIs(k["m4_claim_used"], False)
        self.assertIs(k["speedup_claimed"], False)
        if shutil.which("cc") or shutil.which("gcc"):
            self.assertTrue(k["parity_checked"], k)
            self.assertEqual(k["engine"], "c11")
            self.assertEqual(k["max_dev"], 0.0)
            self.assertTrue(k["rollout_parity_exact"])
            self.assertEqual(len(k["cases"]), 4)
            self.assertTrue(all(c["ticks"] == 600 for c in k["cases"].values()))
            self.assertTrue(k["packed_flat_trit_filter"]["exact"])
            self.assertFalse(k["identity_claims_slot26"])  # slot26 drift remediated to no-slot/probe-only
            self.assertIn("|no-slot|", k["identity_string"])
        else:
            self.assertEqual(k["engine"], "python")
        self.assertEqual(_artifacts(), before, "probe must not leave .so or __pycache__ in the repo")

    def test_python_fallback_without_compiler(self):
        desktop_server._TRITPACK_PROBE_CACHE.clear()
        with mock.patch.object(shutil, "which", return_value=None):
            k = desktop_server.landsea_c_parity_probe()
        desktop_server._TRITPACK_PROBE_CACHE.clear()
        self.assertEqual(k["engine"], "python")
        self.assertFalse(k["parity_checked"])
        self.assertEqual(k["reference"], "python")


class DesktopTritpackPanelTests(unittest.TestCase):
    def setUp(self):
        self.html = DESKTOP.read_text(encoding="utf-8")

    def test_single_file_zero_cdn_closed(self):
        self.assertNotRegex(self.html, r"<link[^>]+stylesheet")
        self.assertNotRegex(self.html, r"<script[^>]+src=")
        self.assertNotRegex(self.html, r"""(?:src|href)\s*=\s*["'](?:https?:)?//""")
        self.assertTrue(self.html.rstrip().endswith("</html>"))
        self.assertNotIn("<\\/script>", self.html)

    def test_root_tokens_unchanged(self):
        m = re.search(r":root\s*\{(.*?)\}", self.html, re.S)
        toks = {k: v.lower() for k, v in re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{3,8})\s*;", m.group(1))}
        for k, v in ROOT_TOKENS.items():
            self.assertEqual(toks.get(k), v, k)
        self.assertNotIn("#22d3ee", self.html.lower())

    def test_panel_live_and_offline_fallback(self):
        self.assertIn('id="tritpack-surface"', self.html)
        self.assertIn("Inference &amp; TritPack Interconnect", self.html)
        self.assertIn('fetch("/api/tritpack/status"', self.html)
        self.assertIn('location.protocol === "file:"', self.html)
        self.assertIn("Offline static snapshot (not live): trit_score_filter land 33/40 close 8328162180324b3d", self.html)
        self.assertIn('id="stonefield-toggle"', self.html)
        self.assertIn("env(safe-area-inset-top", self.html)
        self.assertIn("min-height: 44px", self.html)
        self.assertIn('id="trit-surface"', self.html)

    def test_scripts_parse_with_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        blocks = re.findall(r"<script[^>]*>(.*?)</script>", self.html, re.S)
        self.assertEqual(len(blocks), 2)
        import tempfile
        for i, b in enumerate(blocks):
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
                fh.write(b)
            r = subprocess.run([node, "--check", fh.name], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"script {i}: {r.stderr}")



class MceLandSeaRoutesAndRemediationTests(unittest.TestCase):
    def _post(self, srv, path):
        conn = http.client.HTTPConnection(desktop_server.HOST, srv.port, timeout=30)
        conn.request("POST", path, body="{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        return resp.status

    def test_mce_landsea_tritpack_get_readonly_and_post_rejected(self):
        with _Server() as srv:
            status, raw = srv.get("/api/mce/land-sea/tritpack")
            self.assertEqual(status, 200)
            p = json.loads(raw.decode("utf-8"))
            self.assertIs(p["ok"], True)
            self.assertEqual(p["route"], "/api/mce/land-sea/tritpack")
            self.assertIs(p["read_only"], True)
            self.assertEqual(p["protocol"], "goldend-osai-omega/1")
            self.assertEqual(p["rate"], 0.05)
            self.assertEqual(p["bind"], "127.0.0.1")
            self.assertIs(p["model_pull"], False)
            self.assertIs(p["watts_measured"], False)
            self.assertEqual(p["c_kernel_owner"], "goldend")
            drift = p["identity_drift"]
            self.assertIs(drift["has_drift"], False)
            self.assertIs(drift["flagged"], False)
            self.assertEqual(drift["canonical_registry_slots"], 25)
            self.assertIs(drift["sea_registry_slot"], False)
            self.assertIs(drift["slot26_in_pin_registry"], False)
            self.assertEqual(self._post(srv, "/api/mce/land-sea/tritpack"), 404)

    def test_mce_landsea_identity_and_batch_readonly(self):
        before = _artifacts()
        with _Server() as srv:
            status, raw = srv.get("/api/mce/land-sea/identity")
            self.assertEqual(status, 200)
            ident = json.loads(raw.decode("utf-8"))
            self.assertIs(ident["ok"], True)
            self.assertEqual(ident["route"], "/api/mce/land-sea/identity")
            self.assertIs(ident["read_only"], True)
            self.assertEqual(ident["canonical_registry_slots"], 25)
            self.assertIs(ident["sea_registry_slot"], False)
            self.assertIs(ident["slot26_in_pin_registry"], False)
            self.assertEqual(ident["identity"]["slot"], "no-slot")
            self.assertIs(ident["identity"]["registry_slot"], False)
            self.assertIs(ident["identity_drift"]["has_drift"], False)

            status, raw = srv.get("/api/mce/land-sea/batch")
            self.assertEqual(status, 200)
            batch = json.loads(raw.decode("utf-8"))
            self.assertIs(batch["ok"], True)
            self.assertEqual(batch["route"], "/api/mce/land-sea/batch")
            self.assertIs(batch["read_only"], True)
            self.assertIs(batch["post_mutation_disabled"], True)
            self.assertEqual(batch["batch_size"], 2)
            self.assertEqual(batch["ticks_per_case"], 60)
            self.assertEqual(batch["c_kernel_owner"], "goldend")

            for ep in ("/api/mce/land-sea/identity", "/api/mce/land-sea/batch"):
                self.assertEqual(self._post(srv, ep), 404)
        self.assertEqual(_artifacts(), before, "GET /api/mce/land-sea/* must not leave .so or __pycache__")

    def test_tritpack_status_drift_cleared_and_bench_results_ready(self):
        p = desktop_server.build_tritpack_status()
        self.assertIs(p["ok"], True)
        self.assertIs(p["envelope_placement"]["milestone_envelope_present"], True)
        drift = p["identity_drift"]
        self.assertIs(drift["has_drift"], False)
        self.assertIs(drift["flagged"], False)
        self.assertEqual(drift["canonical_registry_slots"], 25)
        self.assertIs(drift["sea_registry_slot"], False)
        self.assertIs(drift["slot26_in_pin_registry"], False)
        self.assertTrue((REPO_ROOT / "bench" / "results" / ".gitkeep").is_file())
        bench_src = (REPO_ROOT / "bench" / "landsea" / "kernel_bench.py").read_text(encoding="utf-8")
        self.assertIn("OUT.parent.mkdir(parents=True, exist_ok=True)", bench_src)

if __name__ == "__main__":
    unittest.main()
