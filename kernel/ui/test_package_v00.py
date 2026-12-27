"""Packaging readiness checks for JuniorHome v00.

Stdlib-only. Verifies root pyproject.toml metadata, the read-only
kernel.ui.package_status surface and CLI, imports under PYTHONPATH=. and
PYTHONPATH=ports:., the loopback GET /api/package/status route, and (when
setuptools is importable) isolated wheel metadata. Never calls the network
beyond 127.0.0.1 and never leaves build artifacts in the repo.
"""
from __future__ import annotations

import ast
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"

from kernel.ui import desktop_server  # noqa: E402
from kernel.ui import package_status  # noqa: E402

SAFETY_FLAGS = ("live_trades", "live_orders", "daemon_started", "model_pull", "hid_control", "auto_repair")


def _load() -> dict:
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh)


class PyprojectMetadataTests(unittest.TestCase):
    def test_build_system(self) -> None:
        bs = _load()["build-system"]
        self.assertEqual(bs["build-backend"], "setuptools.build_meta")
        self.assertTrue(any(r.startswith("setuptools") for r in bs["requires"]))

    def test_project_metadata(self) -> None:
        proj = _load()["project"]
        self.assertEqual(proj["name"], "juniorhome")
        parts = proj["version"].split(".")
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(p.isdigit() for p in parts), proj["version"])
        self.assertEqual(proj["version"], "0.90.0")
        self.assertEqual(proj["requires-python"], ">=3.11")
        self.assertEqual(proj["dependencies"], [])

    def test_packages_include(self) -> None:
        find = _load()["tool"]["setuptools"]["packages"]["find"]
        for pat in ("kernel*", "ports*", "brain*", "ui*"):
            self.assertIn(pat, find["include"])
        for pat in ("junioros*", "web3node*"):
            self.assertIn(pat, find["include"])
        self.assertEqual(_load()["tool"]["setuptools"]["package-data"]["ui"], ["desktop.html"])

    def test_status_entry_point(self) -> None:
        scripts = _load()["project"]["scripts"]
        self.assertEqual(scripts["juniorhome-status"], "kernel.ui.package_status:main")
        # Pre-existing entry points preserved.
        self.assertEqual(scripts["juniorhome-desktop"], "kernel.ui.desktop_server:main")
        self.assertIn("juniorllm-repo-cleanup", scripts)

    def test_tool_juniorhome_invariants(self) -> None:
        jh = _load()["tool"]["juniorhome"]
        self.assertEqual(jh["protocol"], "goldend-osai-omega/1")
        self.assertEqual(jh["rate"], 0.05)
        self.assertIs(jh["model_pull"], False)
        self.assertEqual(jh["bind"], "127.0.0.1")
        self.assertEqual(jh["junior_svd"], 0)
        self.assertIs(jh["watts_measured"], False)
        self.assertIs(jh["m4_claimed"], False)
        self.assertIs(jh["home_is_linux_kernel_tree"], False)
        self.assertEqual(jh["c_kernel_owner"], "goldend")
        self.assertIs(jh["land_is_c_kernel"], False)
        self.assertIs(jh["sea_is_c_kernel"], False)
        self.assertIs(jh["sea_pin_added"], False)
        self.assertIs(jh["registry_slot_claimed"], False)
        self.assertIs(jh["auto_repair"], False)
        flags = jh["safety_flags"]
        self.assertEqual(set(flags), set(SAFETY_FLAGS))
        for k in SAFETY_FLAGS:
            self.assertIs(flags[k], False, k)


class PackageStatusSurfaceTests(unittest.TestCase):
    def test_build_package_status(self) -> None:
        s = package_status.build_package_status()
        self.assertEqual(s["status"], "ready")
        self.assertEqual(s["name"], "juniorhome")
        self.assertEqual(s["version"], "0.90.0")
        self.assertEqual(s["dependencies"], [])
        self.assertIs(s["zero_base_deps"], True)
        self.assertIn("ui*", s["packages_included"])
        self.assertEqual(s["entry_points"]["juniorhome-status"], "kernel.ui.package_status:main")
        self.assertEqual(s["bind"], "127.0.0.1")
        self.assertIs(s["daemon_started"], False)
        self.assertEqual(s["network_calls"], 0)
        self.assertIs(s["read_only"], True)
        self.assertIs(s["invariants_ok"], True)

    def test_status_no_network_no_writes(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="pkgv00_nowrite_"))
        cwd = os.getcwd()
        before = sorted(p.name for p in REPO_ROOT.iterdir())
        os.chdir(td)
        try:
            with mock.patch("socket.socket", side_effect=AssertionError("network")), mock.patch(
                "socket.create_connection", side_effect=AssertionError("network")
            ):
                s = package_status.build_package_status()
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = package_status.main([])
        finally:
            os.chdir(cwd)
        self.assertEqual(rc, 0)
        self.assertEqual(s["network_calls"], 0)
        self.assertEqual(list(td.iterdir()), [])
        self.assertEqual(sorted(p.name for p in REPO_ROOT.iterdir()), before)
        shutil.rmtree(td, ignore_errors=True)

    def test_cli_canonical_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "kernel.ui.package_status"],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONPATH": "."},
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "ready")
        self.assertEqual(proc.stdout, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_no_network_or_server_imports(self) -> None:
        tree = ast.parse((REPO_ROOT / "kernel" / "ui" / "package_status.py").read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        for bad in ("socket", "http", "urllib", "requests", "subprocess", "ssl", "asyncio"):
            self.assertNotIn(bad, mods)


class ImportPathTests(unittest.TestCase):
    MODULES = (
        "kernel",
        "ports",
        "brain",
        "kernel.ui.package_status",
        "ports.drive_sceneforge_swarm",
        "brain.model_sideload_gate",
    )

    def test_imports_both_pythonpaths(self) -> None:
        code = "import importlib\n" + "\n".join(f"importlib.import_module({m!r})" for m in self.MODULES) + "\nprint('ok')"
        for pp in (".", "ports:."):
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(REPO_ROOT),
                env={**os.environ, "PYTHONPATH": pp},
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, f"PYTHONPATH={pp}: {proc.stderr}")
            self.assertIn("ok", proc.stdout)


class LoopbackPackageRouteTests(unittest.TestCase):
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

    def _req(self, method: str, path: str):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        payload = b"{}" if method in ("POST", "PUT", "DELETE") else None
        conn.request(method, path, body=payload, headers={"Content-Type": "application/json"} if payload else {})
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, raw

    def test_bind_loopback(self) -> None:
        self.assertEqual(self.host, "127.0.0.1")

    def test_get_package_status(self) -> None:
        code, raw = self._req("GET", "/api/package/status")
        self.assertEqual(code, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["version"], "0.90.0")
        self.assertEqual(data["dependencies"], [])
        self.assertEqual(data["bind"], "127.0.0.1")
        self.assertIs(data["daemon_started"], False)

    def test_mutating_methods_405(self) -> None:
        for method in ("POST", "PUT", "DELETE"):
            code, _ = self._req(method, "/api/package/status")
            self.assertEqual(code, 405, method)

    def test_existing_routes_unchanged(self) -> None:
        code, _ = self._req("GET", "/api/sceneforge/status")
        self.assertEqual(code, 200)
        code, _ = self._req("POST", "/api/sceneforge/status")
        self.assertEqual(code, 405)
        code, _ = self._req("POST", "/api/protocol/status")
        self.assertEqual(code, 404)
        code, _ = self._req("GET", "/api/package/nope")
        self.assertEqual(code, 404)


class BuildMetadataTests(unittest.TestCase):
    def test_setuptools_wheel_metadata_isolated(self) -> None:
        try:
            import setuptools.build_meta as bm  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("setuptools not installed")
        td = Path(tempfile.mkdtemp(prefix="pkgv00_build_"))
        src = td / "src"
        out = td / "wheels"
        out.mkdir()
        ignore = shutil.ignore_patterns(".git", "__pycache__", "*.egg-info", "build", "dist", "01_Legal", "02_Assets")
        shutil.copytree(REPO_ROOT, src, ignore=ignore, symlinks=True)
        code = (
            "import os, sys\n"
            "from setuptools.build_meta import build_wheel\n"
            "os.chdir(sys.argv[1])\n"
            "print(build_wheel(sys.argv[2]))\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code, str(src), str(out)],
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            wheels = list(out.glob("*.whl"))
            self.assertEqual(len(wheels), 1)
            self.assertIn("juniorhome-0.90.0", wheels[0].name)
            with zipfile.ZipFile(wheels[0]) as z:
                names = z.namelist()
                meta_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
                meta = z.read(meta_name).decode("utf-8")
                eps = z.read(next(n for n in names if n.endswith(".dist-info/entry_points.txt"))).decode("utf-8")
            self.assertIn("Name: juniorhome", meta)
            self.assertIn("Version: 0.90.0", meta)
            self.assertNotIn("Requires-Dist:", "\n".join(l for l in meta.splitlines() if "extra ==" not in l))
            self.assertIn("kernel/ui/package_status.py", names)
            self.assertIn("kernel/ui/desktop_server.py", names)
            self.assertIn("ui/desktop.html", names)
            self.assertIn("juniorhome-status = kernel.ui.package_status:main", eps)
        finally:
            shutil.rmtree(td, ignore_errors=True)
        for leftover in ("build", "dist", "juniorhome.egg-info"):
            self.assertFalse((REPO_ROOT / leftover).exists(), leftover)


if __name__ == "__main__":
    unittest.main(verbosity=2)
