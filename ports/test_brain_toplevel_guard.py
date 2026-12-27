"""Subprocess tests: repo-root `brain/` resolves when `ports/` is first on sys.path.

Protocol: goldend-osai-omega/1. The package initializers kernel/, ports/,
scripts/, src/, web3node/ and junioros/ call the existing guard in
ports/osai/mce.py (_ensure_top_level_brain), so bare `import brain` no longer
lands on ports/brain. `ports.brain` stays importable under its own name.

Covers callers that failed to import under PYTHONPATH=ports:. and callers whose
lazy brain.gaia_bus receipt failed under that order. Uses `python -P` so the
cwd is not prepended to sys.path. Read-only: no network, no model pull.

Run from the JuniorHome checkout root:
    python3 -m unittest ports.test_brain_toplevel_guard
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Failed at import under PYTHONPATH=ports:. before the package-init guard.
IMPORT_FAILURES = [
    "kernel.ui.desktop_server",
    "kernel.ui.loopback_guard",
    "kernel.bench.i2s_protocol_opt",
    "kernel.engines.drive_adapter",
    "kernel.harness.local_infer",
    "kernel.runtimes.orchestrator",
    "ports.goldend_compute_bus",
    "ports.workflows.temporal_trit_durable",
    "junioros.thermal_power_governor",
    "scripts.juniorhome_doctor",
    "src.juniorhome.local_software_factory",
    "web3node.mce_node",
]

# Imported OK, but the lazy brain.gaia_bus receipt failed under ports:. before.
LAZY_RECEIPT_FAILURES = [
    "kernel.engines.fetch_adapter",
    "kernel.engines.coach_swarm_rail",
    "ports.agent.envelope",
    "ports.agent.observe_act",
]

# Already worked under ports:. before; must keep working.
ALREADY_OK = [
    "kernel.ui.identity_binding",
    "ports.brain.memsys_palace",
    "ports.mcp_os_mce_rail",
    "ports.osai.mce",
]

_PROBE = r'''
import importlib, json, sys
from pathlib import Path
ROOT = Path.cwd().resolve()
out = {"imports": {}, "receipts": {}}
for name in sys.argv[1].split(","):
    try:
        importlib.import_module(name)
        out["imports"][name] = "OK"
    except BaseException as e:
        out["imports"][name] = type(e).__name__ + ": " + str(e)[:160]
for name in sys.argv[2].split(","):
    if not name:
        continue
    try:
        mod = importlib.import_module(name)
        mod.gaia_receipt()
        out["receipts"][name] = "OK"
    except BaseException as e:
        out["receipts"][name] = type(e).__name__ + ": " + str(e)[:160]
try:
    pb = importlib.import_module("ports.brain")
    out["ports_brain"] = str(Path(pb.__file__).resolve().relative_to(ROOT))
    out["ports_brain_has_palace"] = hasattr(pb, "memsys_palace")
except BaseException as e:
    out["ports_brain"] = type(e).__name__ + ": " + str(e)[:160]
b = sys.modules.get("brain")
out["brain"] = None if b is None else str(Path(b.__file__).resolve().relative_to(ROOT))
try:
    ib = importlib.import_module("kernel.ui.identity_binding")
    rep = ib.build_identity_binding()
    out["identity"] = {k: rep.get(k) for k in ("status", "sha256_seal", "identity_seal_16", "auto_repair", "repaired", "drift_detected")}
except BaseException as e:
    out["identity"] = type(e).__name__ + ": " + str(e)[:160]
print("PROBEJSON" + json.dumps(out))
'''


def _run(pythonpath: str, names: list, receipts: list) -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = pythonpath
    proc = subprocess.run(
        [sys.executable, "-P", "-c", _PROBE, ",".join(names), ",".join(receipts)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("PROBEJSON")]
    if proc.returncode != 0 or not lines:
        raise AssertionError(f"probe failed (PYTHONPATH={pythonpath}):\n{proc.stderr[-2000:]}")
    return json.loads(lines[-1][len("PROBEJSON"):])


class BrainTopLevelGuardTests(unittest.TestCase):
    def _check(self, pythonpath: str) -> dict:
        names = IMPORT_FAILURES + LAZY_RECEIPT_FAILURES + ALREADY_OK
        out = _run(pythonpath, names, LAZY_RECEIPT_FAILURES)
        for name, res in out["imports"].items():
            self.assertEqual(res, "OK", f"{name} under PYTHONPATH={pythonpath}: {res}")
        for name, res in out["receipts"].items():
            self.assertEqual(res, "OK", f"{name}.gaia_receipt under PYTHONPATH={pythonpath}: {res}")
        self.assertEqual(out["brain"], "brain/__init__.py")
        self.assertEqual(out["ports_brain"], "ports/brain/__init__.py")
        self.assertTrue(out["ports_brain_has_palace"])
        return out

    def test_pythonpath_ports_before_root(self) -> None:
        self._check("ports:.")

    def test_pythonpath_root_before_ports(self) -> None:
        self._check(".:ports")

    def test_identity_binding_unchanged_across_path_orders(self) -> None:
        a = self._check("ports:.")["identity"]
        b = self._check(".:ports")["identity"]
        self.assertIsInstance(a, dict, a)
        self.assertEqual(a, b)
        self.assertEqual(a.get("status"), "no_drift")
        self.assertIs(a.get("auto_repair"), False)
        self.assertIs(a.get("repaired"), False)

    def test_guard_is_the_existing_mce_guard(self) -> None:
        import importlib

        mce = importlib.import_module("ports.osai.mce")
        for pkg in ("kernel", "ports", "scripts", "src", "web3node", "junioros"):
            mod = importlib.import_module(pkg)
            self.assertIs(mod._ensure_top_level_brain, mce._ensure_top_level_brain, pkg)


if __name__ == "__main__":
    unittest.main()
