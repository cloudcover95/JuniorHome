#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Tests for Part 2 end-user desktop cards, dynamic tritpack envelope, GET /api/llm/status, and trinity_protocol_status MCP tool."""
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

from kernel.bench import trit_score_filter
from kernel.ui import desktop_server
from ports import mcp_os_mce_rail

REPO_ROOT = Path(__file__).resolve().parents[2]
DESKTOP = REPO_ROOT / "ui" / "desktop.html"

REQUIRED_TOKENS = {
    "--bg": "#0c0f14",
    "--text": "#dce3ec",
    "--cyan": "#58c4dd",
    "--maroon": "#8b2346",
    "--gold": "#d4af37",
    "--sea-purple": "#7c4dff",
    "--sea-violet": "#b78cff",
    "--sea-cyan": "#4fe3d0",
}


class _LoopbackServer:
    def __enter__(self) -> "_LoopbackServer":
        port_box = {"port": 0}
        handler = desktop_server.make_handler(port_box)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        port_box["port"] = self.port
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, method: str, path: str, body: bytes = b"") -> tuple[int, str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if body:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        conn.close()
        return resp.status, raw


class EndUserLlmTrainingSurfaceTests(unittest.TestCase):
    def test_tritpack_status_uses_dynamic_envelope_import(self) -> None:
        st = desktop_server.build_tritpack_status()
        self.assertTrue(st["ok"])
        env = st["envelope_placement"]
        self.assertIs(env["dynamic_import"], True)
        self.assertIs(env["milestone_envelope_present"], True)
        self.assertEqual(env["envelope_close"], "4d3f31d7f80c700e")
        self.assertEqual(env["c_kernel_owner"], "goldend")
        self.assertIs(env["sea_registry_slot"], False)
        self.assertEqual(env["land"]["required"], "L0")
        self.assertEqual(env["sea"]["required"], "L0")
        self.assertIs(env["sea"]["registry_slot"], False)
        self.assertIn("L3", env["trit_inference"]["optional"])
        self.assertEqual(env["trit_inference"]["owner"], "goldend")
        self.assertIs(env["no_svd"], True)
        self.assertIs(env["flags_all_false"], True)
        self.assertIn("L0", env)
        self.assertIn("L1", env)
        self.assertIn("L3", env)

    def test_llm_status_loopback_get_and_post_rejected(self) -> None:
        with _LoopbackServer() as srv:
            code, body = srv.request("GET", "/api/llm/status")
            self.assertEqual(code, 200)
            data = json.loads(body)
            post_code, _ = srv.request("POST", "/api/llm/status", b"{}")
            self.assertEqual(post_code, 404)

        self.assertTrue(data["ok"])
        self.assertEqual(data["route"], "/api/llm/status")
        self.assertEqual(data["protocol"], "goldend-osai-omega/1")
        self.assertEqual(data["rate"], 0.05)
        self.assertEqual(data["bind"], "127.0.0.1")
        self.assertIs(data["read_only"], True)
        self.assertIs(data["model_pull"], False)
        self.assertIs(data["daemon_started"], False)
        self.assertIs(data["watts_measured"], False)
        self.assertIs(data["m4_claimed"], False)
        self.assertIs(data["home_is_linux_kernel_tree"], False)
        self.assertEqual(data["c_kernel_owner"], "goldend")
        self.assertIs(data["sea_registry_slot"], False)
        self.assertIs(data["hid_on_equity"], False)
        self.assertIs(data["no_svd"], True)

        jllm = data["junior_llm"]
        self.assertIs(jllm["cloned"], False)
        self.assertIs(jllm["clone_attempted"], False)
        self.assertIs(jllm["in_25_public_registry"], False)
        self.assertEqual(jllm["memory_backend"]["path"], "src/juniorllm/memory/memory_backend.py")
        self.assertEqual(jllm["memory_backend"]["status"], "stub_unconnected")

        td = data["local_training_data"]
        self.assertEqual(td["phase_allowed"], ["phase-0", "small-phase-1"])
        self.assertIs(td["large_external_datasets_blocked"], True)
        self.assertIs(td["weight_downloads"], False)
        self.assertEqual(td["sources"]["trit_score_filter"]["kept_rows"], 33)
        self.assertEqual(td["sources"]["trit_score_filter"]["fixture_rows"], 40)
        self.assertEqual(td["sources"]["i2s_protocol_opt"]["close"], "d67cfd6206ee7d67")
        self.assertEqual(len(data["close"]), 16)

        # Deterministic across calls
        self.assertEqual(data["close"], desktop_server.build_llm_status()["close"])

    def test_desktop_html_single_file_tokens_cards_and_node_check(self) -> None:
        html = DESKTOP.read_text(encoding="utf-8")
        self.assertNotRegex(html, r"<script[^>]+src=")
        self.assertNotRegex(html, r"<link[^>]+href=['\"]https?://")
        for tok, val in REQUIRED_TOKENS.items():
            self.assertIn(f"{tok}: {val}", html)

        for route in (
            "/api/drive/status",
            "/api/protocol/status",
            "/api/memsys/status",
            "/api/adjacency/status",
            "/api/llm/status",
        ):
            self.assertIn(route, html)
        self.assertIn("Offline static snapshot (not live)", html)
        self.assertIn("id=\"protocol-surfaces-panel\"", html)

        blocks = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
        self.assertEqual(len(blocks), 2)
        node = shutil.which("node")
        if node:
            for i, blk in enumerate(blocks):
                proc = subprocess.run(
                    [node, "--check", "-"],
                    input=blk,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"script {i} failed node --check: {proc.stderr}")

    def test_mcp_trinity_protocol_status_matches_builder(self) -> None:
        tools = mcp_os_mce_rail.as_mcp_tools()
        names = [t["name"] for t in tools]
        self.assertIn("trinity_protocol_status", names)
        res = mcp_os_mce_rail.call_mcp_tool("trinity_protocol_status")
        expected = desktop_server.build_protocol_status()
        self.assertTrue(res["ok"])
        self.assertEqual(res["close"], expected["close"])
        self.assertIs(res["envelope_source"]["dynamic_import"], True)
        self.assertIs(res["identity_drift"]["flagged"], False)

    def test_trit_score_filter_closes_unchanged(self) -> None:
        land = trit_score_filter.execute("land")
        sea = trit_score_filter.execute("sea")
        self.assertEqual(land["kept"], 33)
        self.assertEqual(land["total"], 40)
        self.assertEqual(land["close"], "8328162180324b3d")
        self.assertEqual(sea["close"], "a310437101d52562")


if __name__ == "__main__":
    unittest.main()
