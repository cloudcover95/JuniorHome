#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Unit tests for pin_state, Rail #15 pin_registry_rail, rail_dispatcher,
iterative_package_pipeline, and GET /api/registry/pin-state."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kernel.engines import pin_registry_rail as rail15
from kernel.harness import rail_dispatcher
from kernel.registry import pin_state
from scripts import iterative_package_pipeline as iter_pkg


class TestPinStateAndRails(unittest.TestCase):
    def test_pin_state_25_modules_and_invariants(self) -> None:
        st = pin_state.build_pin_state()
        self.assertTrue(st["ok"])
        inv = st["invariants"]
        self.assertEqual(inv["module_count"], 28)
        self.assertEqual(inv["slot5_slug"], "JuniorMemSys")
        self.assertTrue(inv["sea_slot_present"])
        self.assertTrue(inv["slot26"])
        self.assertEqual(inv["bind_host"], "127.0.0.1")
        self.assertTrue(inv["userspace_only"])
        self.assertFalse(inv["bios_kernel_boot"])
        self.assertFalse(inv["bios_kernel_v00_ready"])
        self.assertFalse(inv["watts_measured"])
        self.assertFalse(inv["model_pull"])
        self.assertFalse(inv["ml_kem"])
        self.assertTrue(inv["svd_removed"])
        self.assertEqual(sum(st["runtime_counts"].values()), 28)
        slot25 = [m for m in st["modules"] if m["slot"] == 25][0]
        self.assertEqual(slot25["slug"], "JuniorSolana")
        self.assertEqual(slot25["state"], "ARCHIVED_BLOCKED")
        self.assertFalse(slot25["build_allowed"])
        fed_slugs = {p["slug"] for p in st["federation_peers"]}
        self.assertTrue({"goldend", "JuniorLand", "JuniorSea", "JuniorDeck"}.issubset(fed_slugs))
        for peer in st["federation_peers"]:
            if peer["slug"] in ("JuniorLand", "JuniorSea", "goldend"):
                self.assertIn(peer["slot"], (26, 27, 28))
                self.assertTrue(peer["registry_slot"])
            else:
                self.assertIsNone(peer["slot"])
                self.assertFalse(peer["registry_slot"])
        self.assertEqual(st["pack87_manifest_ref"]["close"], "56a47c33ff43e6de")
        self.assertEqual(st["pack87_manifest_ref"]["files"], 353)

    def test_zero_trust_blocks(self) -> None:
        self.assertTrue(pin_state.is_zero_trust_blocked("01_Legal/doc.md"))
        self.assertTrue(pin_state.is_zero_trust_blocked("02_Assets/img.png"))
        self.assertTrue(pin_state.is_zero_trust_blocked("JuniorSolana/legacy.py"))
        self.assertFalse(pin_state.is_zero_trust_blocked("kernel/registry/pin_state.py"))

    def test_rail15_dual_i2s_golden_and_negative_checks(self) -> None:
        self.assertEqual(rail15.pack_i2s([0, 1, -1, 0], "gaia_i2s"), "24")
        self.assertEqual(rail15.pack_i2s([0, 1, -1, 0], "ms_i2s"), "49")
        self.assertEqual(rail15.translate_i2s("24", "gaia_i2s", "ms_i2s", 4), "49")
        self.assertEqual(rail15.translate_i2s("49", "ms_i2s", "gaia_i2s", 4), "24")
        with self.assertRaises(ValueError):
            rail15.unpack_i2s("ff", "gaia_i2s")
        with self.assertRaises(ValueError):
            rail15.unpack_i2s("ff", "ms_i2s")
        with self.assertRaises(ValueError):
            rail15.junior_absmean_quantize([0.1, float("nan"), 0.2, -0.3])
        with self.assertRaises(ValueError):
            rail15.junior_absmean_quantize([0.1, float("inf"), 0.2, -0.3])
        res = rail15.run_pin_registry_rail()
        self.assertTrue(res["ok"])
        self.assertEqual(res["dual_i2s_parity"]["dual_encoding_max_diff"], 0.0)
        self.assertEqual(res["refined_filter_policy"]["dim32"]["transform"], "stell-02-great-icosa")
        self.assertEqual(res["refined_filter_policy"]["dim64"]["transform"], "identity")
        self.assertFalse(res["refined_filter_policy"]["dim64"]["dim64_stellation_routing"])

    def test_rail_dispatcher_nominal_thermal_and_runtime_filter(self) -> None:
        nom = rail_dispatcher.dispatch_rails(thermal_c=55.0)
        self.assertTrue(nom["ok"])
        self.assertFalse(nom["thermal_shedding_active"])
        self.assertEqual(nom["admitted_count"], len(rail_dispatcher.DEFAULT_RAILS))
        self.assertEqual(nom["shed_count"], 0)

        hot = rail_dispatcher.dispatch_rails(thermal_c=92.0)
        self.assertTrue(hot["ok"])
        self.assertTrue(hot["thermal_shedding_active"])
        self.assertGreater(hot["shed_count"], 0)
        admitted_ids = {r["rail_id"] for r in hot["admitted_rails"]}
        self.assertIn("rail_15_pin_registry_i2s", admitted_ids)
        self.assertIn("rail_01_sovereign_bus", admitted_ids)

        cad = rail_dispatcher.dispatch_rails(runtime_filter="cad", thermal_c=55.0)
        self.assertTrue(all(r["runtime"] == "cad" for r in cad["admitted_rails"]))
        with self.assertRaises(ValueError):
            rail_dispatcher.dispatch_rails(runtime_filter="nonexistent")

    def test_iterative_package_reproducibility_hygiene_and_ast_closure(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        paths = [
            "kernel/registry/pin_state.py",
            "kernel/engines/pin_registry_rail.py",
            "kernel/harness/rail_dispatcher.py",
            "01_Legal/secret.md",
            "02_Assets/big.bin",
            "JuniorSolana/old.py",
            "model.gguf",
            ".env",
        ]
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.tar.gz"
            b = Path(td) / "b.tar.gz"
            ra = iter_pkg.build_iterative_delta_pack(repo_root, paths, a, base_commit="test")
            rb = iter_pkg.build_iterative_delta_pack(repo_root, paths, b, base_commit="test")
            self.assertTrue(ra["ok"])
            self.assertEqual(ra["archive_sha256"], rb["archive_sha256"])
            self.assertEqual(ra["file_count"], 3)
            self.assertEqual(len(ra["rejected"]), 5)
            self.assertTrue(ra["ast_import_closure"]["ok"])
            ver = iter_pkg.verify_delta_pack(a)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["verified_entries"], 3)

    def test_desktop_server_has_read_only_pin_state_route(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src = (repo_root / "kernel" / "ui" / "desktop_server.py").read_text(encoding="utf-8")
        self.assertIn('"/api/registry/pin-state"', src)
        payload = pin_state.build_pin_state()
        raw = json.dumps(payload)
        self.assertIn("JuniorMemSys", raw)


class TestBase243AndControlSurfaces(unittest.TestCase):
    def test_base243_lossless_roundtrip_and_range_rejection(self) -> None:
        golden = [0, 1, -1, 0, 1]
        packed = rail15.pack_base243(golden)
        self.assertEqual(len(packed), 1)
        self.assertLessEqual(packed[0], 242)
        self.assertEqual(rail15.unpack_base243(packed, n_trits=5), golden)
        for n in (0, 1, 4, 6, 9, 17, 353):
            vec = [((i * 5 + n) % 3) - 1 for i in range(n)]
            self.assertEqual(rail15.unpack_base243(rail15.pack_base243(vec), n_trits=n), vec)
            self.assertEqual(rail15.unpack_base243_frame(rail15.pack_base243_frame(vec)), vec)
        for bad in range(243, 256):
            with self.assertRaises(ValueError):
                rail15.unpack_base243(bytes([bad]), n_trits=5)
            with self.assertRaises(ValueError):
                rail15.unpack_base243(bytes([0, bad]).hex(), n_trits=10)
        with self.assertRaises(ValueError):
            rail15.pack_base243([0, 1, 2])
        chk = rail15.base243_roundtrip_check()
        self.assertTrue(chk["roundtrip_exact"])
        self.assertTrue(chk["exhaustive_243_bytes_roundtrip_exact"])
        self.assertTrue(chk["noncanonical_243_255_all_rejected"])
        self.assertEqual(chk["theoretical_bpw"], 1.6)

    def test_pack87_manifest_pin_check(self) -> None:
        chk = rail15.check_pack87_manifest()
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["pinned_close"], "56a47c33ff43e6de")
        self.assertEqual(chk["pinned_files"], 353)
        self.assertEqual(chk["trit_layout_format"], "base243")
        self.assertTrue(chk["manifest_matches_pin"])
        self.assertEqual(chk["manifest_actual_bpw"], 1.6002)
        drifted = dict(pin_state.PACK87_MANIFEST_REF)
        drifted["close"] = "0000000000000000"
        bad = rail15.check_pack87_manifest(drifted)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["mismatched_fields"], ["close"])

    def test_control_status_aggregates_pin_rail_pack87_and_harness(self) -> None:
        st = rail15.build_pin_registry_control_status()
        self.assertTrue(st["ok"])
        self.assertTrue(st["read_only"])
        ps = st["pin_state"]
        self.assertEqual(ps["module_count"], 28)
        self.assertEqual(ps["slot5_slug"], "JuniorMemSys")
        self.assertEqual(ps["slot17_slug"], "JuniorDrive")
        self.assertEqual(ps["slot25_slug"], "JuniorSolana")
        self.assertEqual(ps["slot25_state"], "ARCHIVED_BLOCKED")
        self.assertTrue(ps["sea_slot_present"])
        self.assertTrue(ps["slot26"])
        self.assertEqual(st["engine_rail_15"]["dual_i2s_parity"]["gaia_i2s_hex"], "24")
        self.assertEqual(st["engine_rail_15"]["dual_i2s_parity"]["ms_i2s_hex"], "49")
        self.assertEqual(st["pack87"]["pinned_close"], "56a47c33ff43e6de")
        h = st["rail_harness"]
        self.assertEqual(h["runtimes"], ["vault", "media", "notes", "stock", "cad", "os"])
        self.assertFalse(h["nominal"]["thermal_shedding_active"])
        self.assertFalse(h["below_threshold_84_9c"]["thermal_shedding_active"])
        self.assertTrue(h["at_threshold_85_0c"]["thermal_shedding_active"])
        self.assertEqual(
            h["at_threshold_85_0c"]["essential_os_governance_admitted"],
            ["rail_01_sovereign_bus", "rail_15_pin_registry_i2s"],
        )
        inv = st["invariants"]
        self.assertEqual(st["bind"], "127.0.0.1")
        self.assertTrue(inv["userspace_only"])
        self.assertFalse(inv["bios_kernel_boot"])
        self.assertFalse(inv["bios_kernel_v00_ready"])
        self.assertFalse(inv["watts_measured"])
        self.assertFalse(inv["model_pull"])
        self.assertTrue(inv["svd_removed"])
        self.assertEqual(len(st["close"]), 16)
        self.assertEqual(st["close"], rail15.build_pin_registry_control_status()["close"])

    def test_mcp_trinity_pin_registry_status_tool(self) -> None:
        from ports import mcp_os_mce_rail

        tools = {t["name"]: t for t in mcp_os_mce_rail.as_mcp_tools()}
        self.assertIn("trinity_pin_registry_status", tools)
        self.assertTrue(tools["trinity_pin_registry_status"]["annotations"]["readOnlyHint"])
        for existing in (
            "trinity_compute_probe",
            "trinity_compute_parity",
            "trinity_junioros_gate",
            "trinity_juniormce_cycle",
            "trinity_status",
            "trinity_goldend_agi_run",
            "trinity_trit_score",
            "trinity_tritpack_status",
            "trinity_protocol_status",
            "trinity_horizon_pack80_status",
            "trinity_pack84_status",
            "trinity_hardware_layer_status",
        ):
            self.assertIn(existing, tools)
        res = mcp_os_mce_rail.call_mcp_tool("trinity_pin_registry_status")
        self.assertTrue(res["ok"])
        self.assertEqual(res["protocol"], "goldend-osai-omega/1")
        self.assertEqual(res["pin_state"]["module_count"], 28)
        self.assertEqual(res["pack87"]["pinned_close"], "56a47c33ff43e6de")
        self.assertTrue(res["pack87"]["base243_roundtrip"]["roundtrip_exact"])

    def test_telemetry_and_compute_env_pin_registry_rail_cli(self) -> None:
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parents[2]
        tel = subprocess.run(
            [sys.executable, "ports/telemetry_rail.py", "--pin-registry-rail"],
            cwd=repo_root, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(tel.returncode, 0, tel.stderr)
        tj = json.loads(tel.stdout)
        self.assertTrue(tj["ok"])
        self.assertEqual(tj["kind"], "read_only_pin_registry_rail_receipt")
        self.assertEqual(tj["mcp_tool"], "trinity_pin_registry_status")
        self.assertEqual(tj["pack87_close"], "56a47c33ff43e6de")
        self.assertEqual(tj["pack93_close"], "a2a223587713b9f4")
        self.assertTrue(tj["base243_roundtrip_exact"])
        self.assertFalse(tj["watts_measured"])

        ce = subprocess.run(
            [sys.executable, "ports/compute_env.py", "--dispatch", "--task", "pin_registry_rail"],
            cwd=repo_root, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(ce.returncode, 0, ce.stderr)
        cj = json.loads(ce.stdout)
        self.assertTrue(cj["ok"])
        self.assertEqual(cj["task"], "pin_registry_rail")
        self.assertEqual(cj["result"]["pack87_close"], "56a47c33ff43e6de")
        self.assertEqual(cj["result"]["pack93_close"], "a2a223587713b9f4")
        self.assertTrue(cj["result"]["base243_roundtrip_exact"])
        self.assertTrue(cj["result"]["base243_noncanonical_rejected"])
        self.assertIn("rail_15_pin_registry_i2s", cj["result"]["hot_essential_os_governance_admitted"])
        # Existing task choices still dispatch.
        old = subprocess.run(
            [sys.executable, "ports/compute_env.py", "--dispatch", "--task", "tritpack_hardware_layer"],
            cwd=repo_root, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(old.returncode, 0, old.stderr)

    def test_desktop_get_harness_rails_live(self) -> None:
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer

        from kernel.ui import desktop_server

        port_box = {"port": 0}
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), desktop_server.make_handler(port_box))
        port_box["port"] = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            with urllib.request.urlopen(base + "/api/harness/rails", timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
            with urllib.request.urlopen(base + "/api/registry/pin-state", timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                pin = json.loads(resp.read().decode("utf-8"))
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)
        self.assertTrue(body["ok"])
        self.assertEqual(body["route"], "/api/harness/rails")
        self.assertTrue(body["read_only"])
        h = body["rail_harness"]
        self.assertEqual(len(h["runtimes"]), 6)
        self.assertFalse(h["nominal"]["thermal_shedding_active"])
        self.assertTrue(h["at_threshold_85_0c"]["thermal_shedding_active"])
        self.assertIn("rail_01_sovereign_bus", h["at_threshold_85_0c"]["essential_os_governance_admitted"])
        self.assertEqual(body["pack87_close"], "56a47c33ff43e6de")
        self.assertEqual(body["pack93_close"], "a2a223587713b9f4")
        self.assertEqual(pin["invariants"]["module_count"], 28)
        self.assertEqual(pin["pack93_manifest_ref"]["close"], "a2a223587713b9f4")
    def test_pack93_manifest_hysteresis_and_routing(self) -> None:
        st = pin_state.build_pin_state()
        p93_ref = st["pack93_manifest_ref"]
        self.assertEqual(p93_ref["close"], "a2a223587713b9f4")
        self.assertEqual(p93_ref["prev_close"], "7aeb874d5a43a758")
        self.assertEqual(p93_ref["files"], 384)
        self.assertEqual(p93_ref["files_delta_vs_pack87"], 31)
        self.assertEqual(p93_ref["repos_count"], 26)
        self.assertTrue(p93_ref["registry_28_adopted"])

        p93 = rail15.check_pack93_manifest()
        self.assertTrue(p93["ok"])
        self.assertEqual(p93["pinned_close"], "a2a223587713b9f4")
        self.assertEqual(p93["files_delta_vs_pack87"], 31)
        self.assertTrue(p93["byte_budget"]["exact_match"])
        self.assertEqual(p93["byte_budget"]["n_trits"], 24576)
        self.assertEqual(p93["byte_budget"]["packed_bytes"], 4916)
        self.assertEqual(p93["byte_budget"]["saved_vs_i2s"], 1228)
        self.assertEqual(p93["byte_budget"]["computed_actual_bpw"], 1.6003)
        self.assertEqual(p93["domain_routing"]["trit_route_mask"], "111111")
        self.assertTrue(p93["domain_routing"]["all_triggered"])
        self.assertEqual(p93["hysteresis_layout"]["selected_format"], "base243")
        self.assertFalse(p93["hysteresis_layout"]["in_hysteresis_band"])

        # Mismatch fails closed
        bad_ref = dict(p93_ref)
        bad_ref["close"] = "0000000000000000"
        bad = rail15.check_pack93_manifest(bad_ref)
        self.assertFalse(bad["ok"])
        self.assertIn("close", bad["mismatched_fields"])

        # Hysteresis band [0.375, 0.4] holds prev_format; below -> base243; >= 0.4 -> sparse_zero_run
        below = rail15.select_trit_layout_hysteresis(0.3352, prev_format="sparse_zero_run")
        self.assertEqual(below["selected_format"], "base243")
        self.assertFalse(below["in_hysteresis_band"])

        hold_dense = rail15.select_trit_layout_hysteresis(0.385, prev_format="base243")
        self.assertEqual(hold_dense["selected_format"], "base243")
        self.assertTrue(hold_dense["in_hysteresis_band"])

        hold_sparse = rail15.select_trit_layout_hysteresis(0.385, prev_format="sparse_zero_run")
        self.assertEqual(hold_sparse["selected_format"], "sparse_zero_run")
        self.assertTrue(hold_sparse["in_hysteresis_band"])

        above = rail15.select_trit_layout_hysteresis(0.4, prev_format="base243")
        self.assertEqual(above["selected_format"], "sparse_zero_run")
        self.assertFalse(above["in_hysteresis_band"])

        with self.assertRaises(ValueError):
            rail15.select_trit_layout_hysteresis(float("nan"))
        with self.assertRaises(ValueError):
            rail15.select_trit_layout_hysteresis(-0.01)
        with self.assertRaises(ValueError):
            rail15.select_trit_layout_hysteresis(1.01)

        # Partial gate routing derives exact bitmask
        partial = rail15.evaluate_domain_route_mask(
            p93_ref["domain_keys"],
            gate_key=-150,
            ordered_domains=p93_ref["triggered_gates"],
        )
        self.assertEqual(partial["trit_route_mask"], "001110")
        self.assertFalse(partial["all_triggered"])
        self.assertEqual(partial["triggered_gates"], ["kernel_engines", "landsea_sim", "ports_workflows"])

        # Control status & MCP tool surface both pack87 and pack93 closes
        ctrl = rail15.build_pin_registry_control_status()
        self.assertTrue(ctrl["ok"])
        self.assertEqual(ctrl["pack87"]["pinned_close"], "56a47c33ff43e6de")
        self.assertEqual(ctrl["pack93"]["pinned_close"], "a2a223587713b9f4")

        from ports import mcp_os_mce_rail

        res = mcp_os_mce_rail.call_mcp_tool("trinity_pin_registry_status")
        self.assertEqual(res["pack93"]["pinned_close"], "a2a223587713b9f4")



if __name__ == "__main__":
    unittest.main()
