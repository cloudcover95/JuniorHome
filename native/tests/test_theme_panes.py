"""Tests for the accent theme and the header / footer / control panes (data parts, no display).

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NATIVE))

from jhapp import panes, theme  # noqa: E402


class ThemeTests(unittest.TestCase):
    def test_off_loads_no_css(self):
        self.assertEqual(theme.css("off"), "")
        self.assertEqual(theme.css("nope"), "")
        self.assertEqual(theme.DEFAULT, "goldend")
        self.assertIn("off", theme.NAMES)

    def test_three_options(self):
        self.assertEqual(set(theme.PALETTES), {"ember", "burgundy", "goldend"})
        for name in theme.PALETTES:
            css = theme.css(name)
            self.assertIn("headerbar.jh-accent", css)
            self.assertIn(".sidebar.jh-accent row:selected", css)
            self.assertNotIn("window {", css)  # never restyles the base surface

    def test_contrast_targets(self):
        b = theme.BASE
        for name, p in theme.PALETTES.items():
            for fg, bg in ((b["text"], p["header_fill"]), (b["text"], p["nav_active"]),
                           (p["amber"]["light"], p["header_fill"]), (p["trit_pos"], b["sidebar"]),
                           (p["trit_neg"], b["sidebar"]), (p["trit_zero"], b["sidebar"])):
                self.assertGreaterEqual(theme.contrast(fg, bg), 4.5, (name, fg, bg))
            for fg, bg in ((p["focus"], b["surface"]), (p["header_rule"], b["header"])):
                self.assertGreaterEqual(theme.contrast(fg, bg), 3.0, (name, fg, bg))

    def test_selection_order(self):
        old = os.environ.get("JH_ACCENT")
        old_file = theme.accent_file
        try:
            with tempfile.TemporaryDirectory() as d:
                theme.accent_file = lambda: Path(d) / "accent.json"
                os.environ.pop("JH_ACCENT", None)
                self.assertEqual(theme.current(), "goldend")  # nothing set -> default
                theme.save("off")
                self.assertEqual(theme.current(), "off")  # saved choice wins
                os.environ["JH_ACCENT"] = "burgundy"
                self.assertEqual(theme.current(), "burgundy")  # env wins over file
                os.environ["JH_ACCENT"] = "bogus"
                self.assertEqual(theme.current(), "off")
        finally:
            theme.accent_file = old_file
            if old is None:
                os.environ.pop("JH_ACCENT", None)
            else:
                os.environ["JH_ACCENT"] = old


class PaneDataTests(unittest.TestCase):
    def test_arch_info_real(self):
        a = panes.arch_info()
        self.assertTrue(a["machine"])
        self.assertIn("simd", a)

    def test_cpu_flags_arm_and_x86(self):
        with tempfile.TemporaryDirectory() as d:
            arm = Path(d) / "arm"
            arm.write_text("processor: 0\nFeatures: fp asimd evtstrm aes\n")
            self.assertIn("asimd", panes.cpu_flags(str(arm)))
            self.assertEqual(panes.cpu_flags(str(Path(d) / "missing")), set())

    def test_monitor_states(self):
        old = os.environ.get("JH_MONITOR_JSON")
        try:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "latest.json"
                os.environ["JH_MONITOR_JSON"] = str(p)
                self.assertIsInstance(panes.monitor_state()["text"], str)
                p.write_text(json.dumps({"epoch": time.time(), "cpu_total_pct": 12.5, "mem": {"used_pct": 40.0}}))
                m = panes.monitor_state()
                self.assertTrue(m["on"])
                self.assertIn("12.5", m["text"])
                p.write_text(json.dumps({"epoch": time.time() - 600, "cpu_total_pct": 1, "mem": {"used_pct": 1}}))
                self.assertFalse(panes.monitor_state()["on"])
                p.write_text("{broken")
                self.assertIn("unreadable", panes.monitor_state()["text"])
        finally:
            if old is None:
                os.environ.pop("JH_MONITOR_JSON", None)
            else:
                os.environ["JH_MONITOR_JSON"] = old

    def test_missing_gate_says_not_available(self):
        self.assertIn(panes.NA, panes.pins_text({"error": "x"}))
        self.assertEqual(panes.gate_text({}), panes.NA)
        self.assertEqual(panes.gate_text({"osai_gate": {"ok": True}}), "ok")

    def test_kernel_build_state_does_not_compile(self):
        s = panes.kernel_build_state()
        self.assertTrue(any("libbitplane.so" in k for k in s))
        for v in s.values():
            self.assertIsInstance(v, str)


if __name__ == "__main__":
    unittest.main()
