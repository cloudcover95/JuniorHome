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


if __name__ == "__main__":
    unittest.main(verbosity=2)
