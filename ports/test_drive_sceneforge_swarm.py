#!/usr/bin/env python3
"""Tests for the JuniorDrive x SceneForge generative swarm and loopback surface."""
from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "ports")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ports import drive_sceneforge_swarm as swarm  # noqa: E402
from kernel.bench import horizon_trit_math as htm  # noqa: E402
from kernel.ui import desktop_server  # noqa: E402
from kernel.ui import sceneforge_prompt_api as api  # noqa: E402


def _snapshot(path: Path):
    out = []
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames.sort()
        for name in sorted(filenames):
            fp = Path(dirpath) / name
            out.append((str(fp.relative_to(path)), fp.stat().st_size, fp.stat().st_mtime_ns))
    return out


class PathHygieneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.mkdtemp(prefix="sceneforge_swarm_")
        self.root = os.path.join(self.td, "stage")
        os.makedirs(self.root)
        os.makedirs(os.path.join(self.td, "01_Legal"))
        os.symlink(os.path.join(self.td, "01_Legal"), os.path.join(self.root, "link_legal"))
        os.symlink("/tmp", os.path.join(self.root, "escape"))

    def _reject(self, export_dir: str) -> None:
        r = swarm.run_swarm(export_dir=export_dir, staging_root=self.root)
        self.assertFalse(r["ok"], export_dir)
        self.assertFalse(r["path_hygiene"]["ok"], export_dir)
        self.assertFalse(r["flagstaff"]["votes"]["path_hygiene"])
        self.assertLess(r["flagstaff"]["votes_passed"], 6)
        self.assertFalse(r["flagstaff"]["passed"])

    def test_rejects_forbidden_and_remote(self) -> None:
        for p in (
            "01_Legal/out",
            "02_Assets/mesh",
            "JuniorSolana/export",
            "http://example.invalid/out",
            "https://example.invalid/out",
            "hf.co/models/x",
            "ftp://example.invalid/x",
            "s3://bucket/x",
            "link_legal",
            "escape",
            "../outside",
        ):
            self._reject(p)

    def test_accepts_local_stage_dir(self) -> None:
        r = swarm.run_swarm(export_dir="ok_dir", staging_root=self.root)
        self.assertTrue(r["ok"])
        self.assertTrue(r["path_hygiene"]["ok"])


class ThermalTests(unittest.TestCase):
    def test_nominal(self) -> None:
        r = swarm.run_swarm(temp_c=40.0, soc_pct=80.0)
        self.assertEqual(r["thermal_guard"], "NOMINAL")
        self.assertEqual(r["track"], "Track A")
        self.assertEqual(r["render_engine"], "SCENEFORGE_LOCAL_T0")

    def test_shed_at_76c(self) -> None:
        r = swarm.run_swarm(temp_c=76.0)
        self.assertEqual(r["thermal_guard"], "THERMAL_GUARD_SHED_CAD")
        self.assertEqual(r["render_engine"], "SHED_TO_MANIFEST_ONLY")
        self.assertEqual(r["track"], "Track B")
        self.assertIn("THERMAL_GUARD_SHED_CAD", r["thermal_events"])

    def test_track_c_at_84c_and_low_soc(self) -> None:
        hot = swarm.run_swarm(temp_c=84.0)
        self.assertEqual(hot["track"], "Track C")
        self.assertEqual(hot["render_engine"], "SHED_TO_MANIFEST_ONLY")
        self.assertIn("THERMAL_GUARD_SHED_CAD", hot["thermal_events"])
        self.assertIn("TRACK_C_SHED", hot["thermal_events"])
        low = swarm.run_swarm(temp_c=30.0, soc_pct=19.0)
        self.assertEqual(low["track"], "Track C")
        self.assertEqual(low["render_engine"], "SHED_TO_MANIFEST_ONLY")
        self.assertIn("TRACK_C_SHED", low["thermal_events"])


class SwarmContractTests(unittest.TestCase):
    def test_flagstaff_six_of_six_and_failing_vote(self) -> None:
        ok = swarm.run_swarm()
        self.assertEqual(ok["flagstaff"]["votes_passed"], 6)
        self.assertEqual(ok["flagstaff"]["votes_total"], 6)
        self.assertIs(ok["flagstaff"]["passed"], True)
        self.assertEqual(len(ok["flagstaff"]["votes"]), 6)
        bad = swarm.run_swarm(export_dir="https://example.invalid/x")
        self.assertLess(bad["flagstaff"]["votes_passed"], 6)
        self.assertIs(bad["flagstaff"]["passed"], False)

    def test_rounds_clamped_to_three(self) -> None:
        r = swarm.run_swarm(max_rounds=99)
        self.assertLessEqual(r["sceneforge_dag"]["rounds_executed"], 3)
        self.assertEqual(r["sceneforge_dag"]["engine"], "SceneForge")
        self.assertIs(r["sceneforge_dag"]["arena_frameforge_core_modified"], False)
        one = swarm.run_swarm(max_rounds=0)
        self.assertEqual(one["sceneforge_dag"]["rounds_executed"], 1)

    def test_gltf_extras_agent_namespace(self) -> None:
        r = swarm.run_swarm()
        extras = r["gltf_extras"]
        self.assertTrue(extras)
        for key in extras:
            self.assertTrue(key.startswith("agent_"), key)

    def test_close_256_and_alias(self) -> None:
        r = swarm.run_swarm()
        self.assertEqual(len(r["close_256"]), 64)
        self.assertEqual(r["close"], r["close_256"][:16])
        self.assertIs(r["close_16_is_auth_primitive"], False)
        int(r["close_256"], 16)

    def test_filter_pruned_zero_false_negatives(self) -> None:
        r = swarm.run_swarm()
        self.assertEqual(r["filter_backend"], "kernel.bench.horizon_trit_math")
        self.assertGreater(r["filter_stats"]["pruned"], 0)
        self.assertEqual(r["asset_lookup"]["false_negatives"], 0)
        self.assertTrue(r["asset_lookup"]["exact_vs_brute_force"])
        self.assertEqual(r["asset_lookup"]["selected_key"], r["asset_lookup"]["brute_force_best_key"])
        self.assertIn(r["sceneforge_dag"]["selected_asset"], r["asset_lookup"]["brute_force_winners"])
        # Direct reuse of the existing bound helper.
        self.assertTrue(callable(htm.key_upper_bound))
        self.assertTrue(callable(htm.filter_route_indexed))

    def test_apply_false_writes_nothing_and_no_network(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="swarm_nowrite_"))
        before = _snapshot(td)
        cwd = os.getcwd()
        os.chdir(td)
        try:
            with mock.patch("socket.socket", side_effect=AssertionError("network")), mock.patch(
                "socket.create_connection", side_effect=AssertionError("network")
            ):
                r = swarm.run_swarm(export_dir="out", staging_root=str(td), apply=False)
        finally:
            os.chdir(cwd)
        self.assertIs(r["dry_run"], True)
        self.assertEqual(r["writes_performed"], 0)
        self.assertEqual(r["network_calls"], 0)
        self.assertEqual(_snapshot(td), before)

    def test_standing_invariants(self) -> None:
        r = swarm.run_swarm(profile_key="unknown_board")
        self.assertIs(r["ternary_as_key"], False)
        self.assertIs(r["parity_on_secret"], False)
        self.assertEqual(r["cross_boundary_auth"], "not_implemented_here")
        self.assertEqual(r["cross_boundary_auth_placement"], "off_path")
        self.assertEqual(r["BLENDER_MCP_LIVE_SESSION"], 0)
        self.assertEqual(r["JUNIOR_SVD"], 0)
        self.assertIs(r["watts_measured"], False)
        self.assertIs(r["m4_claimed"], False)
        self.assertEqual(r["protocol"], "goldend-osai-omega/1")
        self.assertEqual(r["rate"], 0.05)
        self.assertEqual(r["bind"], "127.0.0.1")
        self.assertIs(r["registry_slot_claimed"], False)
        flags = r["safety_flags"]
        self.assertEqual(len(flags), 6)
        for k, v in flags.items():
            self.assertIs(v, False, k)
        self.assertTrue(r["profile"]["profile_fallback"])
        self.assertEqual(r["profile_key"], "generic_local_t0")
        for key in ("apple_m4_16g", "rpi5_16g", "jetson_orin_nano_8g"):
            p = swarm.run_swarm(profile_key=key)
            self.assertEqual(p["profile_key"], key)
            self.assertIs(p["m4_claimed"], False)


class PanelTests(unittest.TestCase):
    def test_zero_cdn_panel(self) -> None:
        html = api.render_sceneforge_panel_html()
        low = html.lower()
        self.assertNotIn("https://", low)
        self.assertNotIn("http://", low)
        self.assertNotIn("<script src=", low)
        self.assertIn("--sea-cyan: #4fe3d0", html)


class LoopbackHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.port_box = {"port": 0}
        handler = desktop_server.make_handler(cls.port_box)
        cls.server = desktop_server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = int(cls.server.server_address[1])
        cls.port_box["port"] = cls.port
        cls.host = cls.server.server_address[0]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def _req(self, method: str, path: str, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif method in ("POST", "PUT", "DELETE"):
            payload = b"{}"
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        ctype = resp.getheader("Content-Type") or ""
        conn.close()
        return resp.status, ctype, raw

    def test_bind_loopback(self) -> None:
        self.assertEqual(self.host, "127.0.0.1")
        self.assertEqual(desktop_server.HOST, "127.0.0.1")

    def test_status_and_panel(self) -> None:
        code, ctype, raw = self._req("GET", "/api/sceneforge/status")
        self.assertEqual(code, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["bind"], "127.0.0.1")
        self.assertIs(data["read_only"], True)
        self.assertEqual(data["BLENDER_MCP_LIVE_SESSION"], 0)
        code, ctype, raw = self._req("GET", "/api/sceneforge/panel")
        self.assertEqual(code, 200)
        self.assertIn("text/html", ctype)
        html = raw.decode("utf-8")
        self.assertNotIn("https://", html.lower())
        self.assertIn("--sea-cyan: #4fe3d0", html)

    def test_compile_post(self) -> None:
        code, _, raw = self._req(
            "POST",
            "/api/sceneforge/compile",
            {"prompt": "JuniorDrive shoreline route to SceneForge coast overlook", "apply": True, "temp_c": 76},
        )
        self.assertEqual(code, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertIs(data["apply"], False)
        self.assertEqual(data["sceneforge_dag"]["engine"], "SceneForge")
        self.assertTrue(all(k.startswith("agent_") for k in data["gltf_extras"]))
        self.assertEqual(data["flagstaff"]["votes_passed"], 6)
        self.assertGreater(data["filter_stats"]["pruned"], 0)
        self.assertEqual(data["thermal_guard"], "THERMAL_GUARD_SHED_CAD")
        self.assertEqual(data["writes_performed"], 0)

    def test_compile_rejects_bad_path(self) -> None:
        code, _, raw = self._req("POST", "/api/sceneforge/compile", {"export_dir": "01_Legal/out"})
        self.assertEqual(code, 400)
        data = json.loads(raw.decode("utf-8"))
        self.assertFalse(data["ok"])

    def test_mutating_methods_on_read_only(self) -> None:
        for method in ("POST", "PUT", "DELETE"):
            code, _, _ = self._req(method, "/api/sceneforge/status")
            self.assertEqual(code, 405, method)
        for method in ("PUT", "DELETE"):
            code, _, _ = self._req(method, "/api/sceneforge/compile")
            self.assertEqual(code, 405, method)
            code, _, _ = self._req(method, "/api/protocol/status")
            self.assertEqual(code, 405, method)
        # Existing desktop tests lock POST on /api/protocol/status to 404.
        code, _, _ = self._req("POST", "/api/protocol/status")
        self.assertIn(code, (404, 405))
        self.assertNotEqual(code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
