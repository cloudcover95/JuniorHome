#!/usr/bin/env python3
"""Tests for ports.seal_registry and scripts.prune_consolidated_seals."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ports import seal_registry
from scripts import prune_consolidated_seals


class SealRegistryTests(unittest.TestCase):
    def test_identity_invariants(self) -> None:
        inv = seal_registry.identity_invariants()
        self.assertEqual(inv["protocol"], "goldend-osai-omega/1")
        self.assertEqual(inv["rate"], 0.05)
        self.assertEqual(inv["bind"], "127.0.0.1")
        self.assertTrue(inv["paper"])
        self.assertTrue(inv["userspace_only"])
        for flag in ("mint", "socket", "docker_sock", "model_pull", "ue5_launch", "rate_poll"):
            self.assertFalse(inv[flag], f"{flag} must be False")

    def test_self_check_passes(self) -> None:
        res = seal_registry.self_check()
        self.assertTrue(res["ok"], res.get("errors"))
        self.assertGreaterEqual(res["count"], 1300)
        self.assertEqual(len(str(res["close"])), 16)

    def test_lookup_exact_and_substring(self) -> None:
        rows = seal_registry.load_registry()
        sample = rows[0]
        by_pin = seal_registry.lookup(str(sample["pin"]), rows)
        self.assertEqual(len(by_pin), 1)
        self.assertEqual(by_pin[0]["path"], sample["path"])

        by_sha = seal_registry.lookup(str(sample["sha256"]), rows)
        self.assertEqual(len(by_sha), 1)

        by_name = seal_registry.lookup(str(sample["name"]), rows)
        self.assertGreaterEqual(len(by_name), 1)

        by_domain = seal_registry.lookup("asahi", rows, limit=5)
        self.assertEqual(len(by_domain), 5)

    def test_stats_savings(self) -> None:
        st = seal_registry.stats()
        self.assertGreaterEqual(st["count"], 1300)
        self.assertGreater(st["original_bytes"], 4_000_000)
        self.assertGreater(st["net_bytes_saved"], 4_000_000)
        self.assertIn("ports", st["by_dir"])

    def test_tampered_manifest_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.tsv"
            with bad.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t", lineterminator="\n")
                w.writerow(["path", "bytes", "sha256", "pin", "date", "domain", "item"])
                w.writerow(["ports/fake.py", "100", "a" * 64, "0" * 16, "20261227", "ports", "fake"])
            res = seal_registry.self_check(bad)
            self.assertFalse(res["ok"])
            self.assertTrue(any("bad_pin" in e for e in res["errors"]))

    def test_cli_selftest_and_stats(self) -> None:
        script = Path(seal_registry.__file__).resolve()
        proc = subprocess.run(
            [sys.executable, str(script), "--selftest"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])

        proc2 = subprocess.run(
            [sys.executable, str(script), "--stats"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        st = json.loads(proc2.stdout)
        self.assertEqual(st["count"], data["count"])

    def test_prune_dry_run_apply_and_mismatch_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ports").mkdir()
            (root / "scripts").mkdir()

            f1 = root / "ports" / "sample_seal_20261227.py"
            f2 = root / "scripts" / "advance_sample_20261227.py"
            f3 = root / "ports" / "modified_seal_20261227.py"
            f1.write_bytes(b"print('ok1')\n")
            f2.write_bytes(b"print('ok2')\n")
            f3.write_bytes(b"print('original')\n")

            manifest = root / "ports" / "seal_manifest.tsv"
            with manifest.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t", lineterminator="\n")
                w.writerow(["path", "bytes", "sha256", "pin", "date", "domain", "item"])
                for p in (f1, f2, f3):
                    rel = p.relative_to(root).as_posix()
                    raw = p.read_bytes()
                    sha = hashlib.sha256(raw).hexdigest()
                    pin = seal_registry.compute_pin(rel, sha)
                    w.writerow([rel, len(raw), sha, pin, "20261227", "test", "sample"])

            f3.write_bytes(b"print('modified')\n")

            dry = prune_consolidated_seals.prune_consolidated(root, manifest, apply=False, ports_only=True)
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["verified_matches"], 1)
            self.assertEqual(dry["removed"], 0)
            self.assertEqual(dry["sha_mismatch"], ["ports/modified_seal_20261227.py"])
            self.assertTrue(f1.exists())

            applied = prune_consolidated_seals.prune_consolidated(root, manifest, apply=True, ports_only=True)
            self.assertFalse(applied["dry_run"])
            self.assertEqual(applied["removed"], 1)
            self.assertFalse(f1.exists())
            self.assertTrue(f2.exists())
            self.assertTrue(f3.exists())


if __name__ == "__main__":
    unittest.main()
