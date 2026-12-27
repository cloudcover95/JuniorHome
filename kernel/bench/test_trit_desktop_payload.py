#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Unit tests for kernel/bench/trit_desktop_payload.py (trit score phase 1)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BENCH = Path(__file__).resolve().parent
HOME = BENCH.parents[1]
MOD_PATH = BENCH / "trit_desktop_payload.py"
REGISTRY = HOME / "config" / "pin_registry.toml"

_spec = importlib.util.spec_from_file_location("trit_desktop_payload", MOD_PATH)
tdp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tdp)

SEA_SLOT = '\n[[modules]]\nslot = 26\nslug = "JuniorSea"\nruntime = "os"\n'


def _registry_with(extra: str) -> Path:
    d = Path(tempfile.mkdtemp(prefix="trit-phase1-reg-"))
    p = d / "pin_registry.toml"
    p.write_text(REGISTRY.read_text(encoding="utf-8") + extra, encoding="utf-8")
    return p


class PayloadSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.p = tdp.build_payload()

    def test_schema_and_invariants(self) -> None:
        self.assertEqual(self.p["schema"], "trit_desktop_payload/1")
        self.assertEqual(self.p["phase"], 1)
        self.assertTrue(self.p["ok"])
        for k, v in tdp.INVARIANTS.items():
            self.assertEqual(self.p[k], v, k)
        self.assertEqual(self.p["protocol"], "goldend-osai-omega/1")
        self.assertEqual(self.p["rate"], 0.05)
        self.assertEqual(self.p["bind"], "127.0.0.1")
        self.assertIs(self.p["model_pull"], False)
        self.assertIs(self.p["read_only"], True)
        self.assertIs(self.p["html_rewritten"], False)

    def test_deterministic(self) -> None:
        q = tdp.build_payload()
        self.assertEqual(self.p["digest"], q["digest"])
        self.assertEqual(json.dumps(self.p, sort_keys=True), json.dumps(q, sort_keys=True))
        self.assertNotIn("ms", self.p["trit_score"]["land"])

    def test_desktop_tokens(self) -> None:
        tok = self.p["tokens"]
        self.assertTrue(tok["ok"], tok["mismatches"])
        self.assertEqual(tok["land"], {"maroon": "#8b2346", "gold": "#d4af37"})
        self.assertEqual(tok["sea"], {"purple": "#7c4dff", "violet": "#b78cff", "cyan": "#4fe3d0"})
        land = self.p["trit_score"]["land"]["desktop"]
        sea = self.p["trit_score"]["sea"]["desktop"]
        self.assertEqual((land["fill"], land["accent"]), ("#8b2346", "#d4af37"))
        self.assertEqual((sea["fill"], sea["accent"]), ("#7c4dff", "#b78cff"))

    def test_token_gate_detects_drift(self) -> None:
        d = Path(tempfile.mkdtemp(prefix="trit-phase1-html-"))
        html = d / "desktop.html"
        html.write_text((HOME / "ui" / "desktop.html").read_text(encoding="utf-8")
                        .replace("--gold: #d4af37;", "--gold: #000000;"), encoding="utf-8")
        gate = tdp.token_gate(html)
        self.assertFalse(gate["ok"])
        self.assertIn("gold", gate["mismatches"])

    def test_trit_score_filter_integration(self) -> None:
        self.assertEqual(self.p["trit_score"]["module"], "kernel/bench/trit_score_filter.py")
        for domain in ("land", "sea"):
            row = self.p["trit_score"][domain]
            ref = tdp.tsf.execute(domain)
            self.assertEqual(row["close"], ref["close"])
            self.assertEqual(row["desktop"], ref["desktop"])
            self.assertEqual(row["kept"], ref["kept"])
            self.assertIs(row["c_kernel"], False)
            self.assertIn(row["layer_used"], ("L0", "L1"))
        forced = tdp.build_payload(force_l0=True)
        self.assertEqual(forced["trit_score"]["land"]["layer_used"], "L0")
        self.assertEqual(forced["trit_score"]["sea"]["layer_used"], "L0")

    def test_ecosystem_summary(self) -> None:
        eco = self.p["ecosystem"]
        self.assertEqual([r["repo"] for r in eco["land_pins"]],
                         ["JuniorOmega", "JuniorEngrTools", "JuniorClimbs", "JuniorDrive"])
        for r in eco["land_pins"]:
            self.assertEqual(r["domain"], "land")
            self.assertEqual(r["default_layer"], "L0")
            self.assertEqual(r["optional_layers"], ["L1"])
            self.assertIs(r["c_kernel"], False)
            self.assertTrue(r["in_pin_registry"])
        self.assertEqual(eco["sea"]["domain"], "sea")
        self.assertIs(eco["sea"]["registry_slot"], False)
        self.assertIs(eco["sea"]["c_kernel"], False)
        self.assertEqual(eco["sea"]["home_wiring_present"], (BENCH / "sea_domain_envelope.py").is_file())
        tri = eco["goldend_trit_infer"]
        self.assertEqual(tri["c_kernel_owner"], "goldend")
        self.assertEqual(tri["default_layer"], "L0")
        self.assertEqual(tri["optional_layers"], ["L3"])
        self.assertTrue(tri["matches_goldend"])

    def test_telemetry_lines(self) -> None:
        lines = self.p["telemetry_lines"]
        self.assertEqual(len(lines), 2)
        self.assertIn("#d4af37", lines[0])
        self.assertIn("#b78cff", lines[1])


class RegistryTests(unittest.TestCase):
    def test_no_sea_slot_and_no_new_pin(self) -> None:
        reg = tdp.check_registry()
        self.assertTrue(reg["ok"])
        self.assertIs(reg["sea_slot_present"], False)
        self.assertTrue(reg["no_new_pin"])
        self.assertEqual(reg["module_count"], 25)
        self.assertEqual(len(reg["land_pins_found"]), 4)

    def test_negative_sea_slot(self) -> None:
        p = _registry_with(SEA_SLOT)
        reg = tdp.check_registry(p)
        self.assertFalse(reg["ok"])
        self.assertIs(reg["sea_slot_present"], True)
        payload = tdp.build_payload(registry=str(p))
        self.assertFalse(payload["ok"])
        self.assertFalse(tdp.selftest(registry=str(p))["ok"])

    def test_negative_new_pin(self) -> None:
        p = _registry_with('\n[[modules]]\nslot = 26\nslug = "JuniorExtra"\n')
        reg = tdp.check_registry(p)
        self.assertFalse(reg["no_new_pin"])
        self.assertFalse(reg["ok"])

    def test_missing_registry(self) -> None:
        reg = tdp.check_registry("/nonexistent/pin_registry.toml")
        self.assertFalse(reg["ok"])

    def test_registry_file_untouched(self) -> None:
        before = REGISTRY.read_bytes()
        tdp.build_payload()
        self.assertEqual(before, REGISTRY.read_bytes())


class RoboticsProbeTests(unittest.TestCase):
    def test_absent(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MUJOCO_MENAGERIE", None)
            with mock.patch.object(tdp, "_spec_present", return_value=False):
                r = tdp.probe_optional_robotics()
        for k in ("mujoco", "mujoco_playground", "warp"):
            self.assertIs(r[k]["present"], False, k)
        self.assertIs(r["mujoco_menagerie"]["present"], False)
        self.assertEqual(r["hard_dependencies"], [])
        self.assertIs(r["pip_install"], False)
        self.assertIs(r["downloads"], False)

    def test_present_via_find_spec_only(self) -> None:
        before = set(sys.modules)
        with mock.patch.object(tdp.importlib.util, "find_spec", return_value=object()):
            r = tdp.probe_optional_robotics()
        self.assertTrue(r["mujoco"]["present"])
        self.assertTrue(r["mujoco_playground"]["present"])
        self.assertFalse({"mujoco", "mujoco_playground", "warp"} & (set(sys.modules) - before))

    def test_mock_menagerie_on_disk(self) -> None:
        d = Path(tempfile.mkdtemp(prefix="trit-phase1-menagerie-"))
        (d / "unitree_go2").mkdir()
        r = tdp.probe_optional_robotics(menagerie=str(d))
        self.assertTrue(r["mujoco_menagerie"]["present"])
        self.assertEqual(r["mujoco_menagerie"]["source"], "explicit")
        with mock.patch.dict(os.environ, {"MUJOCO_MENAGERIE": str(d)}):
            r2 = tdp.probe_optional_robotics()
        self.assertTrue(r2["mujoco_menagerie"]["present"])
        self.assertEqual(r2["mujoco_menagerie"]["source"], "MUJOCO_MENAGERIE")
        r3 = tdp.probe_optional_robotics(menagerie=str(d / "missing"))
        self.assertFalse(r3["mujoco_menagerie"]["present"])

    def test_open_x_and_gemini_guardrails(self) -> None:
        r = tdp.probe_optional_robotics()
        self.assertEqual(r["open_x_embodiment"],
                         {"phase": 4, "requires_operator_approval": True, "probed": False})
        g = r["gemini_robotics_2_5_vla"]
        self.assertIs(g["allowed"], False)
        self.assertIs(g["model_pull"], False)
        self.assertIs(g["api_used"], False)


class CliTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, str(MOD_PATH), *args], capture_output=True,
                              text=True, env=env, cwd=str(HOME), timeout=120)

    def test_cli_selftest_json(self) -> None:
        cp = self._run("--selftest", "--json")
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertEqual(json.loads(cp.stdout)["selftest"], "PASS")

    def test_cli_payload(self) -> None:
        cp = self._run("--payload")
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertEqual(json.loads(cp.stdout)["schema"], "trit_desktop_payload/1")

    def test_cli_negative_registry_exit_1(self) -> None:
        cp = self._run("--selftest", "--pin-registry", str(_registry_with(SEA_SLOT)))
        self.assertEqual(cp.returncode, 1)


if __name__ == "__main__":
    unittest.main()
