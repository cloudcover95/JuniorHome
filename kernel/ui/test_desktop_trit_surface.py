#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Additive tests for the read-only GET /api/trit/status route and the desktop trit surface."""
from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from kernel.ui import desktop_server

REPO_ROOT = Path(__file__).resolve().parents[2]
DESKTOP = REPO_ROOT / "ui" / "desktop.html"
RUNTIMES = ["vault", "media", "notes", "stock", "cad", "os"]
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

    def req(self, method, path, headers=None):
        conn = http.client.HTTPConnection(desktop_server.HOST, self.port, timeout=30)
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, hdrs, data


def _root_tokens(html: str) -> dict:
    m = re.search(r":root\s*\{(.*?)\}", html, re.S)
    return {k: v.lower() for k, v in re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{3,8})\s*;", m.group(1) if m else "")}


class TritStatusRouteTests(unittest.TestCase):
    def _assert_payload(self, p):
        self.assertTrue(p["ok"])
        self.assertEqual(p["route"], "/api/trit/status")
        self.assertEqual(p["protocol"], "goldend-osai-omega/1")
        self.assertEqual(p["rate"], 0.05)
        self.assertIs(p["model_pull"], False)
        self.assertEqual(p["bind"], "127.0.0.1")
        self.assertIs(p["read_only"], True)
        self.assertEqual(p["runtimes"], RUNTIMES)
        self.assertIs(p["sea_slot_present"], False)
        self.assertEqual(p["c_kernel_owner"], "goldend")
        self.assertIs(p["land_is_c_kernel"], False)
        self.assertIs(p["sea_is_c_kernel"], False)
        self.assertIs(p["hid_on_equity"], False)
        self.assertIs(p["home_is_linux_kernel_tree"], False)
        self.assertIs(p["watts_measured"], False)
        self.assertTrue(p["tokens"]["ok"])
        self.assertEqual(p["tokens"]["tokens"]["sea_cyan"]["desktop_root"], "#4fe3d0")
        land, sea = p["trit_score"]["land"], p["trit_score"]["sea"]
        self.assertEqual((land["desktop"]["fill"], land["desktop"]["accent"]), ("#8b2346", "#d4af37"))
        self.assertEqual((sea["desktop"]["fill"], sea["desktop"]["accent"]), ("#7c4dff", "#b78cff"))
        self.assertIs(p["ecosystem"]["sea"]["registry_slot"], False)
        self.assertEqual([x["repo"] for x in p["ecosystem"]["land_pins"]],
                         ["JuniorOmega", "JuniorEngrTools", "JuniorClimbs", "JuniorDrive"])
        self.assertIs(p["pin_roles"]["JuniorDrive"]["storage"], False)
        self.assertEqual(p["pin_roles"]["JuniorDrive"]["runtime"], "cad")
        self.assertIs(p["pin_roles"]["JuniorSea"]["registry_slot"], False)

    def test_route_fallback_payload(self):
        with _Server() as s:
            code, hdrs, raw = s.req("GET", "/api/trit/status")
        self.assertEqual(code, 200)
        self.assertIn("application/json", hdrs.get("content-type", ""))
        self._assert_payload(json.loads(raw))

    def test_route_is_deterministic_and_read_only(self):
        with _Server() as s:
            a = json.loads(s.req("GET", "/api/trit/status")[2])
            b = json.loads(s.req("GET", "/api/trit/status")[2])
            post = s.req("POST", "/api/trit/status")[0]
            rebind = s.req("GET", "/api/trit/status", headers={"Host": "evil.example:1"})[0]
        self.assertEqual(a, b)
        self.assertNotEqual(post, 200)
        self.assertEqual(rebind, 403)

    def test_route_delegates_to_trit_desktop_payload_when_present(self):
        staged = REPO_ROOT / "kernel" / "bench" / "trit_desktop_payload.py"
        target = REPO_ROOT / "kernel" / "bench" / "trit_desktop_payload.py"
        if not staged.is_file() or target.exists():
            self.skipTest("staged trit_desktop_payload unavailable or already in tree")
        shutil.copyfile(staged, target)
        try:
            with _Server() as s:
                p = json.loads(s.req("GET", "/api/trit/status")[2])
        finally:
            target.unlink()
        self.assertEqual(p["source"], "kernel/bench/trit_desktop_payload.py")
        from kernel.bench import trit_desktop_payload as tdp
        self.assertEqual(p["digest"], tdp.build_payload()["digest"])
        self._assert_payload(p)


class DesktopTritSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = DESKTOP.read_text(encoding="utf-8")

    def test_single_file_zero_cdn_and_closed(self):
        self.assertIsNone(re.search(r"<(?:script|link)[^>]+https?://", self.html, re.I))
        self.assertNotIn("<link", self.html.lower())
        self.assertNotIn("@import", self.html)
        self.assertEqual(self.html.count("<style>"), 1)
        self.assertIn("</html>", self.html)
        self.assertEqual(self.html.count("<script>"), self.html.count("</script>"))

    def test_root_tokens_unchanged(self):
        root = _root_tokens(self.html)
        for k, v in ROOT_TOKENS.items():
            self.assertEqual(root.get(k), v, k)
        self.assertNotIn("#22d3ee", self.html)

    def test_ipad_safe_area_and_tap_targets(self):
        self.assertIn("viewport-fit=cover", self.html)
        self.assertIn("env(safe-area-inset-", self.html)
        self.assertRegex(self.html, r"min-height:\s*44px")

    def test_stonefield_toggle_in_file(self):
        self.assertIn('id="stonefield-toggle"', self.html)
        self.assertIn("body.theme-stonefield", self.html)
        self.assertIn('body[data-theme="stonefield"]', self.html)
        self.assertIn("localStorage", self.html)
        self.assertRegex(self.html, r"try \{[^\n]*localStorage")

    def test_trit_surface_and_offline_fallback(self):
        self.assertIn('id="trit-surface"', self.html)
        self.assertIn('fetch("/api/trit/status"', self.html)
        self.assertIn('location.protocol === "file:"', self.html)
        self.assertIn("OFFLINE_TRIT", self.html)
        for rt in RUNTIMES:
            self.assertRegex(self.html, rf'<span class="trit-runtime">{rt}(?: · \d+)?</span>')
        self.assertIn("not storage", self.html)
        self.assertIn("registry_slot=false", self.html)

    def test_offline_static_runtime_snapshot(self):
        counts = {"vault": 4, "media": 3, "notes": 4, "stock": 3, "cad": 3, "os": 8}
        for rt, n in counts.items():
            self.assertIn(f'<span class="trit-runtime">{rt} · {n}</span>', self.html)
            self.assertIn(f'{{ runtime: "{rt}", module_count: {n} }}', self.html)
        self.assertIn('id="trit-runtime-snapshot"', self.html)
        self.assertIn("Offline static snapshot (not live): vault 4 · media 3 · notes 4 · stock 3 · cad 3 · os 8", self.html)
        self.assertIn("offline static snapshot (last verified counts, not live)", self.html)
        self.assertIn("offline_static_snapshot: true", self.html)
        self.assertIn("kept: 33, total: 40", self.html)

    def test_existing_ids_preserved(self):
        for req_id in ('id="svd-canvas"', 'id="eff-canvas"', 'id="pwr-canvas"', 'id="calendar-table"',
                       'id="sandbox-form"', 'id="hw-list"', 'id="telem-log"', 'id="landsea-card"',
                       'id="engine-rails-grid"', 'id="telemetry-planes-grid"', 'id="seal-count-badge"'):
            self.assertIn(req_id, self.html)

    def test_scripts_parse_with_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        scripts = re.findall(r"<script>(.*?)<\/script>", self.html, re.S)
        self.assertEqual(len(scripts), 2)
        with tempfile.TemporaryDirectory() as d:
            for i, src in enumerate(scripts):
                f = Path(d) / f"s{i}.js"
                f.write_text(src, encoding="utf-8")
                r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
