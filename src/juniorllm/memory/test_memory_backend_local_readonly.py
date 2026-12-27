#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Tests for the thin read-only local path in src/juniorllm/memory/memory_backend.py.

The probe reads in-tree JuniorMemSys metadata (ports/brain/memsys_palace.py)
while the private JuniorLLM backend stays "stub_unconnected" when absent.
Read-only: no clone, no model pull, no writes, no daemon. Loopback only.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.juniorllm.memory import memory_backend as mb  # noqa: E402
from kernel.ui import desktop_server  # noqa: E402

WATCHED = [
    "src/juniorllm/memory/memory_backend.py",
    "ports/brain/memsys_palace.py",
    "kernel/ui/desktop_server.py",
    "config/pin_registry.toml",
    "ui/desktop.html",
]


def _hashes() -> dict:
    return {p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest() for p in WATCHED}


class MemoryBackendLocalReadonlyTests(unittest.TestCase):
    def test_normal_path_reads_local_palace_and_stays_stub(self) -> None:
        before = _hashes()
        rep = mb.local_readonly_status()
        self.assertEqual(rep["status"], "stub_unconnected")
        self.assertIs(rep["connected"], False)
        self.assertIs(rep["private_backend"]["present"], False)
        self.assertIs(rep["read_only"], True)
        self.assertIs(rep["cloned"], False)
        self.assertIs(rep["clone_attempted"], False)
        self.assertIs(rep["model_pull"], False)
        self.assertIs(rep["daemon_started"], False)
        self.assertEqual(rep["bind"], "127.0.0.1")
        self.assertIs(rep["watts_measured"], False)
        lr = rep["local_readonly"]
        self.assertEqual(lr["source"], "ports/brain/memsys_palace.py")
        self.assertIs(lr["present"], True)
        self.assertIs(lr["readable"], True)
        self.assertEqual(lr["protocol"], "goldend-osai-omega/1")
        self.assertEqual(lr["rate"], 0.05)
        from ports.brain import memsys_palace

        self.assertEqual(lr["close"], memsys_palace.gaia_receipt()["close"])
        self.assertEqual((lr["msis_q"], lr["msis_n"], lr["msis_m"]),
                         (memsys_palace.MSIS_Q, memsys_palace.MSIS_N, memsys_palace.MSIS_M))
        self.assertEqual(before, _hashes())

    def test_existing_backend_behavior_unchanged(self) -> None:
        b = mb.JuniorMemSysBackend()
        self.assertFalse(b.is_connected())
        b.store_awakening({"k": 1})
        self.assertEqual(b.get_history(), [{"k": 1}])
        self.assertIsInstance(mb.InMemoryBackend(), mb.MemoryBackend)

    def test_palace_missing_reports_absent_and_stays_stub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mb, "_repo_root", return_value=Path(td)):
                rep = mb.local_readonly_status()
        self.assertEqual(rep["status"], "stub_unconnected")
        self.assertIs(rep["local_readonly"]["present"], False)
        self.assertIs(rep["local_readonly"]["readable"], False)
        self.assertNotIn("close", rep["local_readonly"])

    def test_palace_import_error_is_reported_not_repaired(self) -> None:
        real_import = __import__

        def boom(name, *a, **k):
            if name == "ports.brain" or name.startswith("ports.brain."):
                raise ImportError("simulated")
            return real_import(name, *a, **k)

        saved = {k: v for k, v in sys.modules.items() if k == "ports.brain" or k.startswith("ports.brain.")}
        for k in saved:
            del sys.modules[k]
        try:
            with mock.patch("builtins.__import__", side_effect=boom):
                rep = mb.local_readonly_status()
        finally:
            sys.modules.update(saved)
        self.assertEqual(rep["status"], "stub_unconnected")
        self.assertIs(rep["local_readonly"]["present"], True)
        self.assertIs(rep["local_readonly"]["readable"], False)
        self.assertEqual(rep["local_readonly"]["error"], "ImportError")
        self.assertTrue((REPO_ROOT / "ports/brain/memsys_palace.py").is_file())

    def test_private_backend_present_is_detected_but_never_connected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "JuniorLLM"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("raise RuntimeError('must not execute')\n")
            code = (
                "import json, sys; sys.path.insert(0, sys.argv[1]);"
                "from src.juniorllm.memory import memory_backend as mb;"
                "print('R' + json.dumps(mb.local_readonly_status()));"
                "print('LOADED' + str('JuniorLLM' in sys.modules))"
            )
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            proc = subprocess.run([sys.executable, "-c", code, td], cwd=str(REPO_ROOT), env=env,
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            line = [l for l in proc.stdout.splitlines() if l.startswith("R")][0]
            rep = json.loads(line[1:])
            self.assertIs(rep["private_backend"]["present"], True)
            self.assertEqual(rep["status"], "stub_unconnected")
            self.assertIs(rep["connected"], False)
            self.assertIs(rep["cloned"], False)
            self.assertIn("LOADEDFalse", proc.stdout)

    def test_ports_first_sys_path_still_reads_local_palace(self) -> None:
        code = ("import json; from src.juniorllm.memory import memory_backend as mb;"
                "print('R' + json.dumps(mb.local_readonly_status()))")
        for pp in ("ports:.", ".:ports"):
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=pp)
            proc = subprocess.run([sys.executable, "-P", "-c", code], cwd=str(REPO_ROOT), env=env,
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rep = json.loads([l for l in proc.stdout.splitlines() if l.startswith("R")][0][1:])
            self.assertIs(rep["local_readonly"]["readable"], True, pp)
            self.assertEqual(rep["status"], "stub_unconnected")


class MemoryBackendSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        port_box = {"port": 0}
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), desktop_server.make_handler(port_box))
        cls.port = cls.httpd.server_address[1]
        port_box["port"] = cls.port
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _get(self, path: str):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_llm_status_carries_local_readonly(self) -> None:
        code, data = self._get("/api/llm/status")
        self.assertEqual(code, 200)
        self.assertEqual(self.httpd.server_address[0], "127.0.0.1")
        m = data["junior_llm"]["memory_backend"]
        self.assertEqual(m["status"], "stub_unconnected")
        self.assertIs(m["connected"], False)
        self.assertIs(m["private_backend_present"], False)
        self.assertIs(m["local_readonly"]["readable"], True)
        self.assertEqual(m["local_readonly"]["close"], mb.local_readonly_status()["local_readonly"]["close"])
        self.assertIs(data["junior_llm"]["cloned"], False)
        self.assertIs(data["model_pull"], False)
        self.assertTrue(data["ok"])

    def test_memsys_status_carries_local_readonly(self) -> None:
        code, data = self._get("/api/memsys/status")
        self.assertEqual(code, 200)
        m = data["surfaces"]["juniorllm_memory_backend"]
        self.assertEqual(m["status"], "stub_unconnected")
        self.assertIs(m["local_readonly"]["readable"], True)
        self.assertEqual(data["registry_module"]["slug"], "JuniorMemSys")
        _, data2 = self._get("/api/memsys/status")
        self.assertEqual(data["close"], data2["close"])

    def test_surface_reports_probe_failure_without_changing_status(self) -> None:
        with mock.patch.object(mb, "local_readonly_status", side_effect=RuntimeError("x")):
            view = desktop_server._memory_backend_local_readonly()
        self.assertEqual(view["local_readonly"]["error"], "RuntimeError")
        self.assertIs(view["connected"], False)
        self.assertEqual(desktop_server.build_llm_status()["junior_llm"]["memory_backend"]["status"],
                         "stub_unconnected")


if __name__ == "__main__":
    unittest.main()
