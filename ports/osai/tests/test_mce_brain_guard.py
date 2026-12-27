"""Subprocess tests for the ports/osai/mce.py top-level `brain` sys.modules guard.

Protocol: goldend-osai-omega/1. Proves both import orders succeed cleanly:
PYTHONPATH=ports:. (ports/brain would otherwise shadow top-level brain) and
PYTHONPATH=.:ports. Uses `python -P` so the cwd is not prepended to sys.path.
Read-only: no network, no model pull.

Run from the JuniorHome checkout root:
    python3 -m unittest ports.osai.tests.test_mce_brain_guard
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

_PROBE = r'''
import importlib, json, sys
from pathlib import Path
ROOT = Path.cwd().resolve()
mce = importlib.import_module("ports.osai.mce")
ov = mce.overview()
pb = importlib.import_module("ports.brain")
print(json.dumps({
    "overview_keys": sorted(ov),
    "brain": str(Path(sys.modules["brain"].__file__).resolve().relative_to(ROOT)),
    "ports_brain": str(Path(pb.__file__).resolve().relative_to(ROOT)),
    "ports_brain_has_palace": hasattr(pb, "memsys_palace"),
    "evaluate_mce_type": type(mce.evaluate_mce()).__name__,
}))
'''


def _run(pythonpath: str) -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = pythonpath
    proc = subprocess.run(
        [sys.executable, "-P", "-c", _PROBE],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"probe failed (PYTHONPATH={pythonpath}):\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class MceBrainGuardTests(unittest.TestCase):
    def _check(self, pythonpath: str) -> None:
        out = _run(pythonpath)
        self.assertEqual(out["brain"], "brain/__init__.py")
        self.assertEqual(out["ports_brain"], "ports/brain/__init__.py")
        self.assertTrue(out["ports_brain_has_palace"])
        self.assertIn("mce", out["overview_keys"])
        self.assertIn("land_vs_sea", out["overview_keys"])
        self.assertEqual(out["evaluate_mce_type"], "dict")

    def test_pythonpath_ports_before_root(self) -> None:
        self._check("ports:.")

    def test_pythonpath_root_before_ports(self) -> None:
        self._check(".:ports")

    def test_guard_is_noop_when_top_level_brain_resolves(self) -> None:
        import importlib

        mce = importlib.import_module("ports.osai.mce")
        brain = importlib.import_module("brain")
        before = sys.modules["brain"]
        mce._ensure_top_level_brain()
        self.assertIs(sys.modules["brain"], before)
        self.assertEqual(Path(brain.__file__).resolve(), (ROOT / "brain" / "__init__.py").resolve())


if __name__ == "__main__":
    unittest.main()
