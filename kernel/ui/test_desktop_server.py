#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Comprehensive loopback unittest suite for JuniorHome Desktop Server & UI alignment."""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

from kernel.engines import ENGINE_RAILS
from kernel.ui import desktop_server

REPO_ROOT = Path(__file__).resolve().parents[2]


class DesktopServerAlignmentTests(unittest.TestCase):
    server: ThreadingHTTPServer
    thread: threading.Thread
    port: int

    @classmethod
    def setUpClass(cls) -> None:
        bound_port_box = {"port": 0}
        handler_cls = desktop_server.make_handler(bound_port_box)
        cls.server = ThreadingHTTPServer((desktop_server.HOST, 0), handler_cls)
        cls.port = int(cls.server.server_address[1])
        bound_port_box["port"] = cls.port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3.0)

    def _req(
        self,
        method: str,
        path: str,
        body: Dict[str, Any] | None = None,
        headers: Dict[str, str] | None = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        conn = http.client.HTTPConnection(desktop_server.HOST, self.port, timeout=20)
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, resp_hdrs, data

    def _get_json(self, path: str) -> Dict[str, Any]:
        code, _, raw = self._req("GET", path)
        self.assertEqual(code, 200, f"GET {path} returned {code}")
        return json.loads(raw.decode("utf-8"))

    def _post_json(self, path: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
        code, _, raw = self._req("POST", path, body=payload if payload is not None else {})
        self.assertEqual(code, 200, f"POST {path} returned {code}: {raw[:200]!r}")
        return json.loads(raw.decode("utf-8"))

    def test_01_loopback_and_security_guards(self) -> None:
        self.assertEqual(desktop_server.HOST, "127.0.0.1")
        code, hdrs, raw = self._req("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("connect-src 'self'", hdrs.get("content-security-policy", ""))
        self.assertIn(b"JuniorHome OS // Audit API", raw)

        # DNS rebinding Host veto
        code_rebind, _, _ = self._req("GET", "/api/audit/status", headers={"Host": f"evil.example:{self.port}"})
        self.assertEqual(code_rebind, 403)

        # Cross-origin MCP veto
        code_mcp, _, _ = self._req(
            "POST",
            "/api/mcp",
            body={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(code_mcp, 403)

    def test_02_engines_14_rails_status_and_run(self) -> None:
        st = self._get_json("/api/engines/status")
        self.assertEqual(st["protocol"], "goldend-osai-omega/1")
        self.assertEqual(st["rate"], 0.05)
        self.assertEqual(st["bind"], "127.0.0.1")
        self.assertTrue(st["userspace_only"])
        self.assertEqual(st["engine_count"], 14)
        self.assertEqual(set(st["engine_rails"].keys()), set(ENGINE_RAILS.keys()))

        # Single rail run
        one = self._post_json("/api/engines/run", {"rail": "federation_touring_sea_rail"})
        self.assertTrue(one["ok"])
        self.assertEqual(one["selftest"], "PASS")
        self.assertTrue(one["userspace_only"])

        # Unknown rail -> 400
        code_bad, _, _ = self._req("POST", "/api/engines/run", body={"rail": "nonexistent_rail"})
        self.assertEqual(code_bad, 400)

        # All 14 rails run
        all_res = self._post_json("/api/engines/run", {"rail": "all"})
        self.assertTrue(all_res["ok"])
        self.assertTrue(all_res["all_pass"])
        self.assertEqual(all_res["engine_count"], 14)

    def test_03_landsea_status_and_run(self) -> None:
        st = self._get_json("/api/landsea/status")
        self.assertEqual(st["protocol"], "goldend-osai-omega/1")
        self.assertEqual(st["rate"], 0.05)
        self.assertEqual(st["bind"], "127.0.0.1")
        self.assertTrue(st["userspace_only"])
        self.assertTrue(st["paper_only"])
        self.assertTrue(st["ok"])
        handoff = st["shoreline_handoff"]
        ch = handoff["coord_handoff"]
        self.assertEqual(ch["winner"], "Touring")
        self.assertTrue(ch["key_a_left_ok"])
        self.assertTrue(ch["lidar_ttc_brake_ok"])
        self.assertEqual(ch["touring_capture_tick"], 484)
        self.assertEqual(ch["seacraft_capture_tick"], 561)
        self.assertAlmostEqual(ch["terminal_speed_ms"], 7.8802, places=3)

        run_res = self._post_json("/api/landsea/run", {"mode": "all", "prefer_federated": True})
        self.assertTrue(run_res["ok"])
        self.assertTrue(run_res["federation_check"]["ok"])
        self.assertTrue(run_res["span"]["ok"])
        self.assertIn(run_res["mode"], ("standalone", "federated", "federated+standalone"))

        # Existing federation endpoint remains compatible
        fed = self._get_json("/api/federation/touring-sea")
        self.assertEqual(fed["protocol"], "goldend-osai-omega/1")

    def test_04_telemetry_status_and_guided_recovery(self) -> None:
        st = self._get_json("/api/telemetry/status")
        self.assertEqual(st["protocol"], "goldend-osai-omega/1")
        self.assertEqual(st["bind"], "127.0.0.1")
        self.assertTrue(st["userspace_only"])
        self.assertTrue(st["ledger"]["chain_valid"])
        planes = st["snapshot"]["planes"]
        self.assertEqual(set(planes.keys()), {"mcp", "image_kernel", "goldend_mce", "agi"})
        self.assertFalse(st["quant"]["risk_gate"]["allow_live_execution"])

        rec = self._post_json("/api/telemetry/recover", {})
        self.assertEqual(rec["protocol"], "goldend-osai-omega/1")
        self.assertTrue(rec["userspace_only"])
        self.assertFalse(rec["quant"]["risk_gate"]["allow_live_execution"])
        self.assertIn("after_overall", rec)

    def test_05_brain_budget_ecosystem_tripack_and_calendar(self) -> None:
        budget = self._get_json("/api/brain/budget")
        self.assertEqual(budget["protocol"], "goldend-osai-omega/1")
        self.assertFalse(budget["model_pull"])
        self.assertTrue(budget["userspace_only"])
        self.assertAlmostEqual(budget["budgets"]["junior_bitnet_4b"]["est_residency_32k_gb"], 3.657, places=3)

        eco = self._get_json("/api/ecosystem/status")
        self.assertEqual(eco["engines"]["count"], 14)
        self.assertEqual(eco["seals"]["count"], 1342)
        self.assertTrue(eco["userspace_only"])
        self.assertTrue(eco["paper_only"])
        self.assertFalse(eco["model_pull"])
        self.assertFalse(eco["telemetry"]["quant"]["risk_gate"]["allow_live_execution"])

        tri = self._post_json("/api/workflows/tripack", {"mode": "tripack"})
        self.assertTrue(tri["ok"])
        self.assertFalse(tri["model_pull"])
        self.assertTrue(tri["userspace_only"])

        cal_st = self._get_json("/api/calendar/status")
        self.assertEqual(cal_st["protocol"], "goldend-osai-omega/1")
        cal_run = self._post_json("/api/calendar/run", {"slot": "Audit"})
        self.assertEqual(cal_run["protocol"], "goldend-osai-omega/1")

    def test_06_ui_html_and_manifest_integrity_and_hygiene(self) -> None:
        # Serve static /ui/deck.html and /ui/DECK_MANIFEST.json
        code_dk, _, raw_dk = self._req("GET", "/ui/deck.html")
        self.assertEqual(code_dk, 200)
        code_mf, _, raw_mf = self._req("GET", "/ui/DECK_MANIFEST.json")
        self.assertEqual(code_mf, 200)

        desktop_html = (REPO_ROOT / "ui" / "desktop.html").read_text(encoding="utf-8")
        deck_html = raw_dk.decode("utf-8")
        manifest = json.loads(raw_mf.decode("utf-8"))

        # Original core desktop.html IDs preserved + new LandvsSea/ecosystem IDs added
        for req_id in (
            'id="svd-canvas"',
            'id="eff-canvas"',
            'id="pwr-canvas"',
            'id="calendar-table"',
            'id="sandbox-form"',
            'id="hw-list"',
            'id="telem-log"',
            'id="landsea-card"',
            'id="engine-rails-grid"',
            'id="telemetry-planes-grid"',
            'id="seal-count-badge"',
        ):
            self.assertIn(req_id, desktop_html, f"missing {req_id} in ui/desktop.html")

        # Original core deck.html IDs preserved + new LandvsSea/ecosystem controls added
        for req_id in (
            'id="deck"',
            'id="tPack"',
            'id="gThr"',
            'id="cal"',
            'id="btnRefresh"',
            'id="panel-landsea"',
            'id="btnRunLandSea"',
            'id="btnRunEngines"',
            'id="btnRunRecover"',
            'id="btnRunTriPack"',
        ):
            self.assertIn(req_id, deck_html, f"missing {req_id} in ui/deck.html")

        # Zero CDN external links/scripts
        for name, txt in (("ui/desktop.html", desktop_html), ("ui/deck.html", deck_html)):
            self.assertIsNone(
                re.search(r'<(?:script|link)[^>]+https?://', txt, re.IGNORECASE),
                f"external CDN reference found in {name}",
            )

        # Trademark hygiene (zero legacy vehicle trademark hits) & zero private paths
        for rel in (
            "kernel/ui/desktop_server.py",
            "kernel/ui/test_desktop_server.py",
            "ui/desktop.html",
            "ui/deck.html",
            "ui/DECK_MANIFEST.json",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            banned_re = re.compile("land" + "rover|" + "land_" + "rover", re.IGNORECASE)
            self.assertEqual(len(banned_re.findall(txt)), 0, f"trademark hit in {rel}")
            self.assertNotIn("/Users/" + "nico", txt, f"private path in {rel}")
            self.assertNotIn("/home/" + "hatch", txt, f"private path in {rel}")

        # DECK_MANIFEST.json matches ui/deck.html bytes & sha256
        deck_bytes = (REPO_ROOT / "ui" / "deck.html").read_bytes()
        deck_sha = hashlib.sha256(deck_bytes).hexdigest()
        deck_entry = next(f for f in manifest["files"] if f["path"] == "ui/deck.html")
        self.assertEqual(deck_entry["bytes"], len(deck_bytes))
        self.assertEqual(deck_entry["sha256"], deck_sha)
        self.assertEqual(manifest["total_bytes"], sum(f["bytes"] for f in manifest["files"]))
        self.assertTrue(manifest["userspace_only"])


    def test_compute_and_mcp_os_mce_endpoints(self) -> None:
        comp = self._get_json("/api/compute/status")
        self.assertTrue(comp["ok"])
        self.assertEqual(comp["protocol"], "goldend-osai-omega/1")
        self.assertTrue(comp["userspace_only"])
        self.assertFalse(comp["bios_kernel_boot"])
        self.assertEqual(len(comp["all_profiles"]), 5)

        parity = self._post_json("/api/compute/parity", {})
        self.assertTrue(parity["ok"])
        self.assertTrue(parity["ternary_i2s"]["ok"])
        self.assertTrue(parity["landsea_kernel"]["ok"])

        trinity = self._get_json("/api/mcp-os-mce/status")
        self.assertTrue(trinity["ok"])
        self.assertTrue(trinity["junior_mcp"]["ok"])
        self.assertTrue(trinity["junior_os"]["ok"])
        self.assertTrue(trinity["junior_mce"]["ok"])
        self.assertFalse(trinity["bios_kernel_boot"])

        cyc = self._post_json("/api/mcp-os-mce/run", {"prefer_federated": True})
        self.assertTrue(cyc["ok"])
        self.assertTrue(cyc["parity"]["ok"])
        self.assertEqual(cyc["landsea"]["winner"], "Touring")

        # Verify trinity_* tools are listed and callable via /api/mcp
        listed = self._post_json("/api/mcp", {"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}})
        tool_names = [t["name"] for t in listed["result"]["tools"]]
        self.assertIn("trinity_compute_probe", tool_names)
        self.assertIn("trinity_junioros_gate", tool_names)
        self.assertIn("trinity_juniormce_cycle", tool_names)

        called = self._post_json(
            "/api/mcp",
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "trinity_compute_probe", "arguments": {}}},
        )
        self.assertFalse(called["result"]["isError"])
        body = json.loads(called["result"]["content"][0]["text"])
        self.assertTrue(body["ok"])
        self.assertFalse(body["bios_kernel_boot"])


    def test_08_goldend_agi_endpoints_and_mcp_tool(self) -> None:
        st = self._get_json("/api/agi/status")
        self.assertTrue(st["ok"])
        self.assertEqual(st["protocol"], "goldend-osai-omega/1")
        self.assertEqual(st["rate"], 0.05)
        self.assertEqual(st["bind"], "127.0.0.1")
        self.assertTrue(st["userspace_only"])
        self.assertFalse(st["bios_kernel_boot"])
        self.assertFalse(st["model_pull"])
        self.assertTrue(st["external_compute_required_for_4b"])
        self.assertTrue(st["inference_math_parity"]["ok"])
        self.assertTrue(st["ledger"]["verified"])

        run_res = self._post_json("/api/agi/run", {"workflow": "goldend_agi_quick", "prefer_federated": True})
        self.assertTrue(run_res["ok"])
        self.assertEqual(run_res["executed_nodes"], 5)
        self.assertTrue(run_res["ledger"]["verified"])

        eco = self._get_json("/api/ecosystem/status")
        self.assertIn("goldend_agi", eco)
        self.assertTrue(eco["goldend_agi"]["ok"])
        self.assertTrue(eco["goldend_agi"]["inference_math_parity_ok"])
        self.assertTrue(eco["goldend_agi"]["ledger_verified"])

        mcp_res = self._post_json(
            "/api/mcp",
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "trinity_goldend_agi_run", "arguments": {"workflow": "goldend_math_parity"}},
            },
        )
        self.assertFalse(mcp_res["result"]["isError"])
        payload = json.loads(mcp_res["result"]["content"][0]["text"])
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["ledger"]["verified"])


if __name__ == "__main__":
    unittest.main()
