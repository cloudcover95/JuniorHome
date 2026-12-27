"""Subprocess tests: direct `import brain` / `import brain.<mod>` under PYTHONPATH=ports:.

Protocol: goldend-osai-omega/1. The package-init guards (kernel/_brain_guard.py)
only run when a guarded package is imported first. A bare `import brain` with
ports/ ahead of the repo root used to load ports/brain/__init__.py and fail with
a circular ImportError. ports/brain now binds sys.modules["brain"] to repo-root
brain/ through the stdlib-only kernel/_brain_guard.py shim and skips the rest of
its own body, so repo-root brain/ is executed once and ports.osai.mce is not
loaded by the guard. `ports.brain` stays importable under its qualified name.
Read-only: no network, no model pull, no daemon.

Run from the JuniorHome checkout root:
    python3 -m unittest ports.test_direct_brain_shadow_guard
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DIRECT = [
    "brain",
    "brain.architecture_graph",
    "brain.compute_head_registry",
    "brain.gaia_bus",
    "brain.mce_contract",
    "brain.olympus_swarm_runner",
    "brain.replay_verifier",
    "brain.stellation_gravity",
    "brain.subagent_4b_swarm",
]

# brain.subagent_4b_swarm imports ports.brain.brain_4b itself (which pulls in
# ports.osai.vault), so mce can be loaded by that module's own imports under
# either path order. Every other direct import must leave mce unloaded.
MCE_BY_OWN_IMPORTS = {"brain.subagent_4b_swarm"}

_PROBE = r'''
import importlib, json, sys
from pathlib import Path
ROOT = Path.cwd().resolve()

def rel(mod):
    f = getattr(mod, "__file__", None)
    return None if not f else str(Path(f).resolve().relative_to(ROOT))

def drop_brain():
    for k in [k for k in sys.modules if k == "brain" or k.startswith("brain.") or k == "ports" or k.startswith("ports.") or k == "kernel" or k.startswith("kernel.")]:
        sys.modules.pop(k, None)

out = {"direct": {}}
for name in sys.argv[1].split(","):
    drop_brain()
    try:
        mod = importlib.import_module(name)
        top = sys.modules.get("brain")
        out["direct"][name] = {
            "returned": rel(mod) if name == "brain" else rel(top),
            "top": rel(top),
            "rate": getattr(top, "__rate__", None),
            "mce_loaded": "ports.osai.mce" in sys.modules,
            "palace_loaded": "ports.brain.memsys_palace" in sys.modules,
        }
    except BaseException as e:
        out["direct"][name] = {"error": type(e).__name__ + ": " + str(e)[:160]}
drop_brain()
try:
    importlib.import_module("brain")
    out["bare_brain_mce_loaded"] = "ports.osai.mce" in sys.modules
    out["bare_brain_palace_loaded"] = "ports.brain.memsys_palace" in sys.modules
    out["guard_loaded"] = "kernel._brain_guard" in sys.modules
except BaseException as e:
    out["bare_brain_mce_loaded"] = type(e).__name__ + ": " + str(e)[:160]
try:
    pb = importlib.import_module("ports.brain")
    out["ports_brain"] = rel(pb)
    out["ports_brain_all"] = list(getattr(pb, "__all__", []))
    out["ports_brain_has_palace"] = hasattr(pb, "memsys_palace")
    out["top_after_ports_brain"] = rel(sys.modules.get("brain"))
except BaseException as e:
    out["ports_brain"] = type(e).__name__ + ": " + str(e)[:160]
try:
    mp = importlib.import_module("ports.brain.memsys_palace")
    out["palace_module"] = rel(mp)
    out["palace_receipt_ok"] = isinstance(mp.gaia_receipt(), dict)
except BaseException as e:
    out["palace_module"] = type(e).__name__ + ": " + str(e)[:160]
try:
    ib = importlib.import_module("kernel.ui.identity_binding")
    rep = ib.build_identity_binding()
    out["identity"] = {k: rep.get(k) for k in ("status", "sha256_seal", "identity_seal_16", "auto_repair", "repaired", "drift_detected")}
except BaseException as e:
    out["identity"] = type(e).__name__ + ": " + str(e)[:160]
print("PROBEJSON" + json.dumps(out))
'''


def _run(pythonpath: str) -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = pythonpath
    proc = subprocess.run(
        [sys.executable, "-P", "-c", _PROBE, ",".join(DIRECT)],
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


class DirectBrainShadowGuardTests(unittest.TestCase):
    def _check(self, pythonpath: str) -> dict:
        out = _run(pythonpath)
        for name in DIRECT:
            res = out["direct"][name]
            self.assertNotIn("error", res, f"{name} under PYTHONPATH={pythonpath}: {res}")
            self.assertEqual(res["top"], "brain/__init__.py", f"{name}: {res}")
            self.assertEqual(res["returned"], "brain/__init__.py", f"{name}: {res}")
            self.assertEqual(res["rate"], 0.05, f"{name}: {res}")
            if name not in MCE_BY_OWN_IMPORTS:
                self.assertIs(res["mce_loaded"], False, f"{name} under PYTHONPATH={pythonpath}: {res}")
            if pythonpath == "ports:.":
                # The bare-name path must not initialize the ports/brain palace body.
                self.assertIs(res["palace_loaded"], name in MCE_BY_OWN_IMPORTS, f"{name}: {res}")
        self.assertIs(out["bare_brain_mce_loaded"], False, out)
        self.assertIs(out["bare_brain_palace_loaded"], False, out)
        self.assertEqual(out["ports_brain"], "ports/brain/__init__.py")
        self.assertEqual(out["ports_brain_all"], ["__protocol__", "memsys_palace", "obsidian_ledger", "brain_4b"])
        self.assertTrue(out["ports_brain_has_palace"])
        self.assertEqual(out["top_after_ports_brain"], "brain/__init__.py")
        self.assertEqual(out["palace_module"], "ports/brain/memsys_palace.py")
        self.assertTrue(out["palace_receipt_ok"])
        return out

    def test_direct_brain_imports_with_ports_first(self) -> None:
        self._check("ports:.")

    def test_direct_brain_imports_with_root_first(self) -> None:
        self._check(".:ports")

    def test_mce_not_loaded_by_bare_import_under_both_orders(self) -> None:
        for pythonpath in ("ports:.", ".:ports"):
            out = _run(pythonpath)
            self.assertIs(out["bare_brain_mce_loaded"], False, f"PYTHONPATH={pythonpath}: {out}")
            self.assertIs(out["direct"]["brain"]["mce_loaded"], False, f"PYTHONPATH={pythonpath}")
            self.assertIs(out["direct"]["brain.gaia_bus"]["mce_loaded"], False, f"PYTHONPATH={pythonpath}")

    def test_identity_binding_unchanged_across_path_orders(self) -> None:
        a = self._check("ports:.")["identity"]
        b = self._check(".:ports")["identity"]
        self.assertIsInstance(a, dict, a)
        self.assertEqual(a, b)
        self.assertEqual(a.get("status"), "no_drift")
        self.assertEqual(a.get("sha256_seal"), "d8df6485f6644e345a68f1065a3360530733e6c283483d32cbd7740de5a69a0b")
        self.assertEqual(a.get("identity_seal_16"), "d8df6485f6644e34")
        self.assertIs(a.get("auto_repair"), False)
        self.assertIs(a.get("repaired"), False)

    def test_guard_is_stdlib_only_and_exports_both_names(self) -> None:
        src = (ROOT / "ports" / "brain" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("from kernel._brain_guard import _ensure_top_level_brain", src)
        self.assertIn('if __name__ == "brain":', src)
        self.assertNotIn("ports.osai.mce import", src)
        guard = (ROOT / "kernel" / "_brain_guard.py").read_text(encoding="utf-8")
        imports = [l.strip() for l in guard.splitlines() if l.startswith(("import ", "from "))]
        self.assertEqual(imports, ["from __future__ import annotations", "import importlib.util", "import sys", "from pathlib import Path"])
        self.assertNotIn("mce", " ".join(imports))
        sys.path.insert(0, str(ROOT))
        try:
            import importlib

            g = importlib.import_module("kernel._brain_guard")
            self.assertIs(g.ensure_top_level_brain, g._ensure_top_level_brain)
        finally:
            sys.path.remove(str(ROOT))

    def test_package_inits_use_lightweight_guard(self) -> None:
        for pkg in ("kernel", "ports", "scripts", "src", "web3node", "junioros"):
            src = (ROOT / pkg / "__init__.py").read_text(encoding="utf-8")
            self.assertIn("from kernel._brain_guard import _ensure_top_level_brain", src, pkg)
            self.assertNotIn("from ports.osai.mce import", src, pkg)


if __name__ == "__main__":
    unittest.main()
