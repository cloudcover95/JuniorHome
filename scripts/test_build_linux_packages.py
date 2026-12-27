"""Regression: full/suite bundles must ship slot-13 deck_port + gate deps.

catalog slot 13, config/pin_registry.toml and kernel/ui/desktop_server.py
bind web3node to web3node/deck_port.py, and scripts/osai_gate_prod.py
imports it, but the hand-picked web3node include list omitted it (and its
sibling imports deck_usb/trit_wave), so the extracted suite gate died with
ModuleNotFoundError: deck_port.
"""
from __future__ import annotations

import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_linux_packages as builder  # noqa: E402


class DeckPortBundleTests(unittest.TestCase):
    def test_gate_files_in_full_and_suite_manifests(self) -> None:
        for prof in ("full", "suite"):
            paths = {
                f["path"]
                for f in builder.build_profile_manifest(prof, include_full_file_list=True)["files"]
            }
            for rel in builder.WEB3NODE_GATE_FILES:
                self.assertIn(rel, paths, f"{prof} omits {rel}")

    def test_deck_port_in_suite_tarball(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tar_path = Path(td) / "suite.tar.gz"
            builder.build_deterministic_suite_tarball(tar_path, profile="suite")
            with tarfile.open(tar_path, "r:gz") as tf:
                names = set(tf.getnames())
        self.assertIn("juniorhome-suite-complete/web3node/deck_port.py", names)



import hashlib
import json
import os
import subprocess


class JuniorGOOSDeploymentTests(unittest.TestCase):
    """JuniorGOOS / goldend-osai-omega-software deployment package coverage."""

    def test_identity_on_every_profile(self) -> None:
        for prof in ("lean", "full", "suite", "juniorgoos", "goldend-osai-omega-software"):
            man = builder.build_profile_manifest(prof)
            self.assertTrue(builder._identity_ok(man), prof)
            self.assertTrue(builder.verify_manifest_seal(man), prof)
            ident = man["deployment_identity"]
            self.assertEqual(ident["os_target"], "JuniorGOOS")
            self.assertEqual(ident["software_suite"], "goldend-osai-omega-software")
            self.assertEqual(ident["package_family"], "goldend-osai-omega-software")
            self.assertEqual(ident["protocol"], "goldend-osai-omega/1")
            self.assertEqual(ident["rate"], 0.05)
            self.assertEqual(ident["bind"], "127.0.0.1")
            self.assertIs(ident["userspace_only"], True)
            self.assertIs(ident["bios_kernel_boot"], False)
            self.assertIs(ident["paper_only"], True)
            self.assertIs(ident["model_pull"], False)

    def test_legacy_profile_ids_preserved(self) -> None:
        self.assertEqual(builder.build_profile_manifest("suite")["profile_id"], "juniorhome-suite-complete")
        self.assertEqual(builder.build_profile_manifest("lean")["profile_id"], "junioros-6.18-lean")
        self.assertEqual(builder.build_profile_manifest("full")["profile_id"], "junioros-6.18-full")
        self.assertEqual(builder.build_profile_manifest("goos")["profile_id"], "goldend-osai-omega-software")

    def test_canonical_bundle_contains_modern_stack(self) -> None:
        paths = {
            f["path"]
            for f in builder.build_profile_manifest("juniorgoos", include_full_file_list=True)["files"]
        }
        for rel in builder.CORE_STACK_PATHS:
            self.assertIn(rel, paths, rel)
        for rel in builder.BUNDLED_LEGACY_PROFILES:
            self.assertIn(rel, paths, rel)
        engines = [p for p in paths if p.startswith("kernel/engines/") and p.endswith(".py")]
        self.assertGreaterEqual(len(engines) - 1, builder.ENGINE_RAIL_COUNT)
        for rel in paths:
            self.assertNotIn("__pycache__", rel)
            self.assertFalse(rel.endswith((".pyc", ".so", ".pem", ".key")), rel)
            self.assertFalse(rel.startswith("dist/"), rel)

    def test_build_verify_and_tmp_isolated_selftests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(builder.__file__).resolve()),
                    "--profile", "juniorgoos",
                    "--bundle-tar", str(out / builder.CANONICAL_ARTIFACT),
                    "--legacy-alias",
                ],
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            canonical = out / builder.CANONICAL_ARTIFACT
            alias = out / builder.CANONICAL_ALIAS_ARTIFACT
            legacy = out / builder.LEGACY_SUITE_ARTIFACT
            for art in (canonical, alias, legacy):
                self.assertTrue(art.is_file(), art.name)
                side = art.with_name(art.name + ".sha256")
                self.assertTrue(side.is_file(), side.name)
                self.assertEqual(
                    side.read_text(encoding="utf-8").split()[0],
                    hashlib.sha256(art.read_bytes()).hexdigest(),
                )
            self.assertEqual(canonical.read_bytes(), alias.read_bytes())
            with tarfile.open(legacy, "r:gz") as tf:
                self.assertIn("juniorhome-suite-complete/SUITE_MANIFEST.json", tf.getnames())
            with tarfile.open(canonical, "r:gz") as tf:
                names = set(tf.getnames())
                man = json.load(tf.extractfile("goldend-osai-omega-software/SUITE_MANIFEST.json"))
                dep = json.load(tf.extractfile("goldend-osai-omega-software/DEPLOYMENT.json"))
            self.assertIn("goldend-osai-omega-software/SHA256SUMS", names)
            self.assertIn("goldend-osai-omega-software/bench/landsea/sim.py", names)
            self.assertEqual(man["profile_id"], "goldend-osai-omega-software")
            self.assertEqual(dep["os_target"], "JuniorGOOS")
            self.assertIs(dep["bios_kernel_boot"], False)

            rep = builder.verify_archive(canonical, run_selftests=True)
            self.assertTrue(rep["ok"], json.dumps(rep, indent=1))
            self.assertTrue(rep["extract_dir_isolated_tmp"])
            for label in (
                "compute_env", "mcp_os_mce_rail", "goldend_agi_workflow",
                "landsea_federation", "desktop_server", "orchestrator", "juniorhome_doctor",
            ):
                self.assertTrue(rep["extracted_selftests"][label]["ok"], label)

            legacy_rep = builder.verify_archive(legacy)
            self.assertTrue(legacy_rep["ok"], json.dumps(legacy_rep, indent=1))

    def test_legacy_suite_bundle_ships_lean_full_profiles(self) -> None:
        paths = {
            f["path"]
            for f in builder.build_profile_manifest("suite", include_full_file_list=True)["files"]
        }
        self.assertIn("config/image_profiles/junioros_618_lean.json", paths)
        self.assertIn("config/image_profiles/junioros_618_full.json", paths)
        self.assertNotIn("config/image_profiles/juniorhome_suite_complete.json", paths)
        self.assertIn("bench/landsea/sim.py", paths)

    def test_verify_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / builder.CANONICAL_ARTIFACT
            builder.build_deterministic_suite_tarball(src, profile="juniorgoos")
            extracted = Path(td) / "x"
            with tarfile.open(src, "r:gz") as tf:
                tf.extractall(extracted, filter="data") if sys.version_info >= (3, 12) else tf.extractall(extracted)
            victim = extracted / "goldend-osai-omega-software" / "ports" / "compute_env.py"
            victim.write_bytes(victim.read_bytes() + b"\n# tampered\n")
            bad = Path(td) / "bad.tar.gz"
            with tarfile.open(bad, "w:gz") as tf:
                tf.add(extracted / "goldend-osai-omega-software", arcname="goldend-osai-omega-software")
            rep = builder.verify_archive(bad)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["sha256sums_match"])

    def test_committed_profiles_verify(self) -> None:
        rep = builder.verify_committed_profiles()
        self.assertTrue(rep["ok"], json.dumps(rep, indent=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
