#!/usr/bin/env python3
"""Pack 92 identity-binding hardening tests (read-only; drift reported, never repaired).

Covers:
  * compare_kernel reports bool/int mismatches (False vs 0, True vs 1) as drift,
  * concurrent kernel_handshake() / build_identity_binding() calls are serialized
    by _KERNEL_HANDSHAKE_LOCK and leave sys.dont_write_bytecode / sys.path intact,
  * a "slot26 PRESENT" label inside <script>...</script> is not a desktop mirror,
    while the same label in non-script markup is still reported as drift.

Protocol: goldend-osai-omega/1, 127.0.0.1 only, no model pull.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.ui import identity_binding  # noqa: E402

DESKTOP = REPO_ROOT / "ui" / "desktop.html"
EXPECTED_SEAL = "d8df6485f6644e345a68f1065a3360530733e6c283483d32cbd7740de5a69a0b"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BoolIntCompareTests(unittest.TestCase):
    def test_bool_int_mismatch_is_drift(self) -> None:
        for canon_v, obs_v in ((False, 0), (True, 1), (0, False), (1, True)):
            with self.subTest(canonical=canon_v, observed=obs_v):
                _, drift = identity_binding.compare_kernel({"registry_slot": canon_v}, {"registry_slot": obs_v})
                self.assertEqual(len(drift), 1, drift)
                self.assertEqual(drift[0]["field"], "registry_slot")
                self.assertEqual(drift[0]["surface"], "kernel")
                self.assertIs(drift[0]["canonical"], canon_v)
                self.assertEqual(drift[0]["observed"], obs_v)
                self.assertIs(type(drift[0]["observed"]), type(obs_v))

    def test_same_type_values_still_match(self) -> None:
        for canon_v, obs_v in ((False, False), (True, True), (1, 1), (1, 1.0), ("no-slot", "no-slot")):
            with self.subTest(canonical=canon_v, observed=obs_v):
                _, drift = identity_binding.compare_kernel({"registry_slot": canon_v}, {"registry_slot": obs_v})
                self.assertEqual(drift, [])

    def test_real_binding_still_no_drift_and_seal_unchanged(self) -> None:
        b = identity_binding.build_identity_binding()
        self.assertEqual(b["status"], "no_drift")
        self.assertEqual(b["sha256_seal"], EXPECTED_SEAL)
        self.assertIs(b["auto_repair"], False)
        self.assertIs(b["repaired"], False)


class HandshakeLockTests(unittest.TestCase):
    def test_lock_exists(self) -> None:
        self.assertIsInstance(identity_binding._KERNEL_HANDSHAKE_LOCK, type(threading.Lock()))

    def test_concurrent_handshakes_do_not_race(self) -> None:
        dwb_before = sys.dont_write_bytecode
        path_before = list(sys.path)
        so = identity_binding.KERNEL_SO_PATH
        so_before = so.exists()
        desktop_before = _sha(DESKTOP)

        def one(i: int):
            if i % 2:
                return identity_binding.kernel_handshake()
            return identity_binding.build_identity_binding()

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(one, range(32)))
        self.assertEqual(len(results), 32)
        for i, r in enumerate(results):
            self.assertIsInstance(r, dict)
            if i % 2:
                self.assertIn("kernel_identity", r)
            else:
                self.assertEqual(r["status"], "no_drift", r.get("drift_fields"))
                self.assertEqual(r["sha256_seal"], EXPECTED_SEAL)
                self.assertIs(r["auto_repair"], False)
        self.assertEqual(sys.dont_write_bytecode, dwb_before)
        self.assertEqual(list(sys.path), path_before)
        self.assertEqual(so.exists(), so_before)
        self.assertEqual(_sha(DESKTOP), desktop_before)

    def test_lock_serializes_handshake_body(self) -> None:
        active = {"now": 0, "max": 0}
        guard = threading.Lock()
        real = identity_binding._kernel_handshake_unlocked

        def slow():
            with guard:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
            try:
                return real()
            finally:
                with guard:
                    active["now"] -= 1

        from unittest import mock

        with mock.patch.object(identity_binding, "_kernel_handshake_unlocked", side_effect=slow):
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda _: identity_binding.kernel_handshake(), range(16)))
        self.assertEqual(active["max"], 1)


class Slot26ScriptRegexTests(unittest.TestCase):
    def _copy(self, td: str, extra: str) -> Path:
        copy = Path(td) / "desktop.html"
        shutil.copyfile(DESKTOP, copy)
        copy.write_text(copy.read_text(encoding="utf-8") + extra, encoding="utf-8")
        return copy

    def test_slot26_present_inside_script_is_not_a_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            copy = self._copy(td, "\n<script>\n  // slot26 PRESENT\n  var label = \"slot26 PRESENT\";\n</script>\n")
            sha = _sha(copy)
            b = identity_binding.build_identity_binding(desktop_html_path=copy)
            self.assertEqual(_sha(copy), sha)
        self.assertEqual(b["desktop"]["drift"], [], b["desktop"])
        self.assertEqual(b["status"], "no_drift")
        self.assertEqual(b["desktop"]["observed"].get("slot"), "no-slot")
        self.assertEqual(b["sha256_seal"], EXPECTED_SEAL)
        self.assertIs(b["repaired"], False)

    def test_slot26_present_outside_script_still_drifts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            copy = self._copy(td, '\n<div class="slot-note">slot26 PRESENT</div>\n<script>var x = 1;</script>\n')
            sha = _sha(copy)
            b = identity_binding.build_identity_binding(desktop_html_path=copy)
            self.assertEqual(_sha(copy), sha)
        fields = {d["field"]: d for d in b["desktop"]["drift"]}
        self.assertIn("slot", fields, b["desktop"])
        self.assertEqual(fields["slot"]["canonical"], "no-slot")
        self.assertEqual(fields["slot"]["observed"], 26)
        self.assertEqual(b["status"], "drift_detected")
        self.assertIs(b["auto_repair"], False)
        self.assertIs(b["repaired"], False)
        self.assertEqual(b["sha256_seal"], EXPECTED_SEAL)

    def test_live_desktop_unchanged(self) -> None:
        b = identity_binding.build_identity_binding()
        self.assertEqual(b["status"], "no_drift")
        self.assertEqual(DESKTOP.read_text(encoding="utf-8").count("--sea-cyan: #4fe3d0"), 1)


if __name__ == "__main__":
    unittest.main()
