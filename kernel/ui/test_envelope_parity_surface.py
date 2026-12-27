#!/usr/bin/env python3
"""Tests for the read-only cross-repo envelope parity note (envelope_parity on GET /api/protocol/status).

JuniorHome bench/landsea/envelope.py is compared with an already-present goldend
src/goldend/compute_envelope.py. goldend is never cloned, synced, executed, or copied;
drift is reported per field and never repaired.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.ui import desktop_server, envelope_parity

HOME_ENVELOPE = REPO_ROOT / "bench" / "landsea" / "envelope.py"
PIN_REGISTRY = REPO_ROOT / "config" / "pin_registry.toml"
DESKTOP = REPO_ROOT / "ui" / "desktop.html"
TRIT_SCORE_FILTER = REPO_ROOT / "kernel" / "bench" / "trit_score_filter.py"
IDENTITY_BINDING = REPO_ROOT / "kernel" / "ui" / "identity_binding.py"

MATCHING_GOLDEND = '''
PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
C_KERNEL_OWNER = "goldend"
FLAGS = {"watts_measured": False, "model_pull": False, "home_is_linux_kernel_tree": False, "m4_claimed": False}
LAYERS = {"L0": {}, "L1": {}, "L2": {}, "L3": {}}
PLACEMENT = {
    "land": {"default": "L0", "optional": ["L1"], "c_kernel": False},
    "sea": {"default": "L0", "optional": ["L1"], "c_kernel": False},
    "trit_infer": {"default": "L0", "optional": ["L3"], "c_kernel": True},
    "home": {"default": "L0", "optional": [], "c_kernel": False},
}
raise RuntimeError("must never be executed by the parity note")
'''

DRIFTING_GOLDEND = MATCHING_GOLDEND.replace("RATE = 0.05", "RATE = 0.10").replace(
    'PROTOCOL = "goldend-osai-omega/1"', 'PROTOCOL = "other"'
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fake_goldend(root: Path, body: str) -> Path:
    d = root / "goldend" / "src" / "goldend"
    d.mkdir(parents=True)
    f = d / "compute_envelope.py"
    f.write_text(textwrap.dedent(body), encoding="utf-8")
    return f


def _rules(tc: unittest.TestCase, rep: dict) -> None:
    tc.assertEqual(rep["protocol"], "goldend-osai-omega/1")
    tc.assertEqual(rep["rate"], 0.05)
    tc.assertEqual(rep["bind"], "127.0.0.1")
    tc.assertEqual(rep["c_kernel_owner"], "goldend")
    for k in ("model_pull", "watts_measured", "m4_claimed", "home_is_linux_kernel_tree",
              "sync_performed", "auto_repair", "repaired", "cloned", "goldend_code_copied",
              "goldend_executed"):
        tc.assertIs(rep[k], False, k)


class EnvelopeParityTests(unittest.TestCase):
    def test_host_default_reports_goldend_presence_honestly(self) -> None:
        before = _sha(HOME_ENVELOPE)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GOLDEND_REPO_PATH", None)
            rep = envelope_parity.envelope_parity_status()
        _rules(self, rep)
        self.assertTrue(rep["home_envelope"]["dynamic_import"])
        self.assertEqual(rep["home"]["source_path"], "bench/landsea/envelope.py")
        self.assertEqual(rep["home"]["selftest_close"], "4d3f31d7f80c700e")
        self.assertEqual(rep["home"]["c_kernel_owner"], "goldend")
        self.assertIs(rep["home"]["home_is_linux_kernel_tree"], False)
        self.assertIn("L3", rep["home"]["layers"])
        if rep["goldend_present"]:
            self.assertIn(rep["status"], ("parity_ok", "parity_drift"))
        else:
            self.assertEqual(rep["status"], "goldend_not_present")
            self.assertEqual(rep["diffs"], [])
        self.assertEqual(_sha(HOME_ENVELOPE), before)

    def test_explicit_missing_path_is_goldend_not_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep = envelope_parity.envelope_parity_status(str(Path(td) / "nope"))
        self.assertIs(rep["goldend_present"], False)
        self.assertEqual(rep["status"], "goldend_not_present")
        _rules(self, rep)

    def test_simulated_matching_goldend_parity_ok_and_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = _fake_goldend(Path(td), MATCHING_GOLDEND)
            g_before, h_before = _sha(g), _sha(HOME_ENVELOPE)
            rep = envelope_parity.envelope_parity_status(str(Path(td) / "goldend"))
            self.assertEqual(_sha(g), g_before)
            self.assertEqual(_sha(HOME_ENVELOPE), h_before)
        self.assertIs(rep["goldend_present"], True)
        self.assertEqual(rep["status"], "parity_ok")
        self.assertEqual(rep["diffs"], [])
        self.assertIs(rep["drift_detected"], False)
        for f in ("protocol", "rate", "bind", "c_kernel_owner", "watts_measured",
                  "placement.trit_inference.optional"):
            self.assertIn(f, rep["compared_fields"])
        self.assertIs(rep["goldend_source"]["unchanged_after_read"], True)
        _rules(self, rep)

    def test_simulated_drifting_goldend_reports_per_field_never_repairs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = _fake_goldend(Path(td), DRIFTING_GOLDEND)
            g_before, h_before = _sha(g), _sha(HOME_ENVELOPE)
            rep = envelope_parity.envelope_parity_status(g.parent.parent.parent.as_posix())
            rep2 = envelope_parity.envelope_parity_status(str(g))
            self.assertEqual(_sha(g), g_before)
            self.assertEqual(_sha(HOME_ENVELOPE), h_before)
            self.assertEqual(g.read_text(encoding="utf-8"), textwrap.dedent(DRIFTING_GOLDEND))
        self.assertIs(rep["goldend_present"], True)
        self.assertEqual(rep["status"], "parity_drift")
        self.assertEqual(rep2["status"], "parity_drift")
        self.assertEqual(
            sorted(rep["diffs"], key=lambda d: d["field"]),
            [
                {"field": "protocol", "home": "goldend-osai-omega/1", "goldend": "other"},
                {"field": "rate", "home": 0.05, "goldend": 0.10},
            ],
        )
        self.assertEqual(rep["diffs"], rep2["diffs"])
        self.assertIs(rep["drift_detected"], True)
        _rules(self, rep)

    def test_env_var_path_is_honoured(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _fake_goldend(Path(td), MATCHING_GOLDEND)
            with mock.patch.dict(os.environ, {"GOLDEND_REPO_PATH": str(Path(td) / "goldend")}):
                rep = envelope_parity.envelope_parity_status()
        self.assertEqual(rep["goldend_located_via"], "env:GOLDEND_REPO_PATH")
        self.assertEqual(rep["status"], "parity_ok")

    def test_untouched_rule_files(self) -> None:
        self.assertEqual(PIN_REGISTRY.read_text(encoding="utf-8").count("[[module]]")
                         + PIN_REGISTRY.read_text(encoding="utf-8").count("[[modules]]") >= 25, True)
        self.assertIn("--sea-cyan: #4fe3d0", DESKTOP.read_text(encoding="utf-8"))
        self.assertTrue(TRIT_SCORE_FILTER.is_file())
        self.assertTrue(IDENTITY_BINDING.is_file())


class EnvelopeParityHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        port_box = {"port": 0}
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), desktop_server.make_handler(port_box))
        port_box["port"] = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_protocol_status_carries_envelope_parity_and_identity_binding(self) -> None:
        self.assertEqual(self.httpd.server_address[0], "127.0.0.1")
        port = self.httpd.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/protocol/status", timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(data["route"], "/api/protocol/status")
        ep = data["envelope_parity"]
        self.assertEqual(ep["field"], "envelope_parity")
        self.assertIn(ep["status"], ("goldend_not_present", "parity_ok", "parity_drift"))
        self.assertIs(ep["sync_performed"], False)
        self.assertIs(ep["auto_repair"], False)
        self.assertEqual(data["identity_binding"]["status"], "no_drift")
        self.assertTrue(data["ok"])

    def test_both_pythonpath_orders(self) -> None:
        code = (
            "import json\n"
            "from kernel.ui import desktop_server\n"
            "d = desktop_server.build_protocol_status()\n"
            "print(json.dumps({'ok': d['ok'], 'ep': d['envelope_parity']['status'],"
            " 'gp': d['envelope_parity']['goldend_present'], 'ib': d['identity_binding']['status']}))\n"
        )
        for pp in ("ports:.", ".:ports"):
            env = dict(os.environ, PYTHONPATH=pp)
            env.pop("GOLDEND_REPO_PATH", None)
            proc = subprocess.run([sys.executable, "-P", "-c", code], cwd=REPO_ROOT, env=env,
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, f"{pp}: {proc.stderr[-1500:]}")
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertTrue(res["ok"], pp)
            self.assertEqual(res["ib"], "no_drift", pp)
            self.assertIn(res["ep"], ("goldend_not_present", "parity_ok", "parity_drift"), pp)


if __name__ == "__main__":
    unittest.main()
