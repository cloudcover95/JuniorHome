#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Additive tests: registry-derived runtimes on GET /api/trit/status and the read-only trinity_trit_score MCP tool."""
from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import tempfile
import threading
import tomllib
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from kernel.ui import desktop_server
from ports import mcp_os_mce_rail

REPO_ROOT = Path(__file__).resolve().parents[1]
DESKTOP = REPO_ROOT / "ui" / "desktop.html"
REGISTRY = REPO_ROOT / "config" / "pin_registry.toml"
ROUTES = ["/api/audit/status", "/api/landsea/status", "/api/telemetry/status", "/api/ecosystem/status", "/api/trit/status"]
SIX = ["vault", "media", "notes", "stock", "cad", "os"]
# On main these two modules are present (landed in ff57f45); the standalone fallback is
# exercised by making trit_desktop_payload fail to import, without touching the files.
MAIN_MODULES = ["kernel/bench/trit_desktop_payload.py", "kernel/bench/sea_domain_envelope.py"]


class _BrokenPayload:
    """Module stand-in whose build_payload() fails, forcing desktop_server's fallback path."""

    @staticmethod
    def build_payload():
        raise RuntimeError("forced fallback for test")


class _ForceFallback:
    def __enter__(self):
        import sys
        self._sys = sys
        self._saved = {k: sys.modules[k] for k in list(sys.modules) if k == "kernel.bench.trit_desktop_payload"}
        sys.modules["kernel.bench.trit_desktop_payload"] = _BrokenPayload
        # the from-import returns the package attribute when the module is already imported
        self._pkg = sys.modules.get("kernel.bench")
        self._had_attr = self._pkg is not None and hasattr(self._pkg, "trit_desktop_payload")
        self._saved_attr = getattr(self._pkg, "trit_desktop_payload", None)
        if self._pkg is not None:
            self._pkg.trit_desktop_payload = _BrokenPayload
        return self

    def __exit__(self, *exc):
        self._sys.modules.pop("kernel.bench.trit_desktop_payload", None)
        self._sys.modules.update(self._saved)
        if self._pkg is not None:
            if self._had_attr:
                self._pkg.trit_desktop_payload = self._saved_attr
            elif hasattr(self._pkg, "trit_desktop_payload"):
                delattr(self._pkg, "trit_desktop_payload")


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

    def req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection(desktop_server.HOST, self.port, timeout=60)
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, raw


def _expected_from_toml(path: Path):
    mods = tomllib.loads(path.read_text(encoding="utf-8")).get("modules", [])
    groups = {}
    for m in mods:
        rt = m.get("runtime")
        if isinstance(rt, str) and rt:
            groups.setdefault(rt, []).append(m.get("slug"))
    names = [r for r in SIX if r in groups] + [r for r in groups if r not in SIX]
    return names, {r: len(groups[r]) for r in names}


class SameLoopbackServerTests(unittest.TestCase):
    def test_five_routes_on_one_loopback_server_and_port(self):
        self.assertEqual(desktop_server.HOST, "127.0.0.1")
        with _Server() as s:
            self.assertEqual(s.server.server_address[0], "127.0.0.1")
            results = {r: s.req("GET", r) for r in ROUTES}
            ports = {s.server.server_address[1]}
        for r, (code, raw) in results.items():
            self.assertEqual(code, 200, r)
            self.assertIsInstance(json.loads(raw), dict, r)
        self.assertEqual(len(ports), 1)
        trit = json.loads(results["/api/trit/status"][1])
        self.assertEqual(trit["bind"], "127.0.0.1")
        self.assertEqual(trit["route"], "/api/trit/status")

    def test_trit_route_rejects_post_and_foreign_host(self):
        with _Server() as s:
            self.assertNotEqual(s.req("POST", "/api/trit/status", body={})[0], 200)
            self.assertEqual(s.req("GET", "/api/trit/status", headers={"Host": "evil.example:1"})[0], 403)


class RegistryRuntimeTests(unittest.TestCase):
    def setUp(self):
        self._saved = desktop_server.TRIT_REGISTRY_PATH
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        desktop_server.TRIT_REGISTRY_PATH = self._saved
        self.tmp.cleanup()

    def _write(self, text: str) -> Path:
        p = self.dir / "pin_registry.toml"
        p.write_text(text, encoding="utf-8")
        desktop_server.TRIT_REGISTRY_PATH = p
        return p

    def test_runtimes_match_live_registry(self):
        names, counts = _expected_from_toml(REGISTRY)
        p = desktop_server.build_trit_status()
        self.assertEqual(p["runtimes"], names)
        self.assertEqual(p["runtimes"], SIX)
        self.assertEqual({d["runtime"]: d["module_count"] for d in p["runtime_details"]}, counts)
        self.assertEqual(sum(counts.values()), 25)
        self.assertEqual(p["runtimes_source"], "config/pin_registry.toml")
        self.assertIs(p["sea_slot_present"], False)
        self.assertIs(p["ecosystem"]["sea"]["registry_slot"], False)

    def test_omitting_a_runtime_changes_payload(self):
        text = REGISTRY.read_text(encoding="utf-8")
        blocks = re.split(r"(?m)^(?=\[\[modules\]\])", text)
        kept = [b for b in blocks if not re.search(r'(?m)^runtime = "stock"$', b)]
        self.assertLess(len(kept), len(blocks))
        self._write("".join(kept))
        with _Server() as s:
            code, raw = s.req("GET", "/api/trit/status")
        p = json.loads(raw)
        self.assertEqual(code, 200)
        self.assertNotIn("stock", p["runtimes"])
        self.assertEqual(p["runtimes"], ["vault", "media", "notes", "cad", "os"])
        self.assertNotIn("stock", [d["runtime"] for d in p["runtime_details"]])

    def test_renaming_a_runtime_changes_payload(self):
        text = REGISTRY.read_text(encoding="utf-8").replace('runtime = "media"', 'runtime = "media_lab"')
        self._write(text)
        p = desktop_server.build_trit_status()
        self.assertNotIn("media", p["runtimes"])
        self.assertIn("media_lab", p["runtimes"])
        self.assertEqual(p["runtimes"][-1], "media_lab")

    def test_added_sea_slot_is_flagged(self):
        text = REGISTRY.read_text(encoding="utf-8") + (
            '\n[[modules]]\nslot = 26\nslug = "JuniorSea"\nruntime = "sea"\n'
        )
        self._write(text)
        p = desktop_server.build_trit_status()
        self.assertIs(p["sea_slot_present"], True)
        self.assertFalse(p["ok"])
        self.assertIs(p["pin_registry"]["sea_slot_present"], True)
        mcp = mcp_os_mce_rail.call_mcp_tool("trinity_trit_score")
        self.assertIs(mcp["sea_slot_present"], True)
        self.assertFalse(mcp["ok"])

    def test_real_registry_untouched(self):
        data = tomllib.loads(REGISTRY.read_text(encoding="utf-8"))
        self.assertEqual(len(data["modules"]), 25)
        self.assertNotIn("JuniorSea", [m.get("slug") for m in data["modules"]])


class McpTritScoreTests(unittest.TestCase):
    def test_standalone_fallback_when_payload_module_fails(self):
        with _ForceFallback():
            p = desktop_server.build_trit_status()
            m = mcp_os_mce_rail.call_mcp_tool("trinity_trit_score")
        self.assertEqual(p["source"], "kernel/bench/trit_score_filter.py (fallback)")
        self.assertEqual(m, p)
        self.assertTrue(p["ok"])
        self.assertEqual(p["runtimes"], SIX)
        self.assertIs(p["sea_slot_present"], False)

    def test_main_modules_present_and_used(self):
        for rel in MAIN_MODULES:
            self.assertTrue((REPO_ROOT / rel).is_file(), rel)
        p = desktop_server.build_trit_status()
        self.assertEqual(p["source"], "kernel/bench/trit_desktop_payload.py")

    def test_alias_route_matches_trit_status(self):
        with _Server() as s:
            a = s.req("GET", "/api/trit/status")
            b = s.req("GET", "/api/trit-score/status")
        self.assertEqual(a[0], 200)
        self.assertEqual(b[0], 200)
        pa, pb = json.loads(a[1]), json.loads(b[1])
        self.assertEqual(pa, pb)
        self.assertEqual(pa["trit_score"]["land"]["kept"], 33)
        self.assertEqual(pa["trit_score"]["land"]["total"], 40)
        self.assertEqual(pa["trit_score"]["land"]["close"], "8328162180324b3d")
        self.assertEqual(pa["trit_score"]["sea"]["close"], "a310437101d52562")

    def test_tool_registered_read_only(self):
        tools = {t["name"]: t for t in mcp_os_mce_rail.as_mcp_tools()}
        self.assertIn("trinity_trit_score", tools)
        self.assertTrue(tools["trinity_trit_score"].get("annotations", {}).get("readOnlyHint"))

    def test_mcp_payload_identical_to_http_route(self):
        with _Server() as s:
            code, raw = s.req("GET", "/api/trit/status")
            lst = s.req("POST", "/api/mcp", body={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            call = s.req("POST", "/api/mcp", body={"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                                   "params": {"name": "trinity_trit_score", "arguments": {}}})
        self.assertEqual(code, 200)
        http_payload = json.loads(raw)
        direct = mcp_os_mce_rail.call_mcp_tool("trinity_trit_score")
        self.assertEqual(direct, http_payload)
        self.assertEqual(direct, desktop_server.build_trit_status())
        self.assertEqual(lst[0], 200)
        self.assertIn("trinity_trit_score", [t["name"] for t in json.loads(lst[1])["result"]["tools"]])
        self.assertEqual(call[0], 200)
        res = json.loads(call[1])["result"]
        self.assertFalse(res["isError"])
        via_rpc = json.loads(res["content"][0]["text"])
        self.assertEqual(via_rpc, http_payload)
        self.assertIs(via_rpc["read_only"], True)
        self.assertIs(via_rpc["hid_on_equity"], False)
        self.assertIn(via_rpc["source"], ("kernel/bench/trit_score_filter.py (fallback)",
                                         "kernel/bench/trit_desktop_payload.py"))


class DesktopRuntimeRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = DESKTOP.read_text(encoding="utf-8")

    def test_root_tokens_preserved(self):
        m = re.search(r":root\s*\{(.*?)\}", self.html, re.S)
        root = {k: v.lower() for k, v in re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{3,8})\s*;", m.group(1))}
        for k, v in {"--bg": "#0c0f14", "--text": "#dce3ec", "--cyan": "#58c4dd", "--maroon": "#8b2346",
                     "--gold": "#d4af37", "--sea-purple": "#7c4dff", "--sea-violet": "#b78cff",
                     "--sea-cyan": "#4fe3d0"}.items():
            self.assertEqual(root.get(k), v, k)
        self.assertNotIn("#22d3ee", self.html)
        self.assertIsNone(re.search(r"<(?:script|link)[^>]+https?://", self.html, re.I))

    def test_card_renders_registry_details_and_keeps_offline_fallback(self):
        self.assertIn("d.runtime_details", self.html)
        self.assertIn("data-runtimes-source", self.html)
        self.assertIn('location.protocol === "file:"', self.html)
        self.assertIn("OFFLINE_TRIT", self.html)
        self.assertIn('fetch("/api/trit/status"', self.html)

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
