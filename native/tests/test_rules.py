"""Architecture rules for the native app and the scene ports module.

Protocol: goldend-osai-omega/1
Run from the JuniorHome root:  python3 -m unittest discover -s native/tests -t .
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1]
ROOT = NATIVE.parent
WEB_SUFFIXES = {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html", ".htm"}
BROWSER_IMPORT = re.compile(r"^\s*(?:import|from)\s+(PySide6|PyQt5|PyQt6|webview|selenium|playwright)\b|QtWebEngine|WebKit",
                            re.M)


def own_files():
    for base in (NATIVE / "jhapp", NATIVE / "jhcore", NATIVE / "packaging", ROOT / "ports" / "scene"):
        for p in base.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and "deb" not in p.parts:
                yield p


class Rules(unittest.TestCase):
    def test_no_web_files(self):
        bad = [str(p.relative_to(ROOT)) for p in own_files() if p.suffix.lower() in WEB_SUFFIXES]
        self.assertEqual(bad, [])

    def test_no_browser_or_qt_imports(self):
        bad = [str(p.relative_to(ROOT)) for p in own_files()
               if p.suffix == ".py" and BROWSER_IMPORT.search(p.read_text(errors="replace"))]
        self.assertEqual(bad, [])

    def test_protocol_string_present(self):
        for rel in ("ports/scene/__init__.py", "ports/scene/data.py", "native/jhcore/gate.py",
                    "native/jhcore/inference.py", "native/jhapp/main.py"):
            self.assertIn("goldend-osai-omega/1", (ROOT / rel).read_text(), rel)

    def test_loopback_only(self):
        from jhcore import supervisor
        self.assertEqual(supervisor.HOST, "127.0.0.1")
        bad = []
        for p in own_files():
            if p.suffix == ".py" and p.name != "test_rules.py":
                text = p.read_text(errors="replace")
                if re.search(r"[\"']0\.0\.0\.0[\"']", text):
                    bad.append(str(p.relative_to(ROOT)))
        self.assertEqual(bad, [])

    def test_no_machine_paths_in_source(self):
        bad = [str(p.relative_to(ROOT)) for p in own_files()
               if p.suffix in (".py", ".sh", ".md") and "/workspace" in p.read_text(errors="replace")]
        self.assertEqual(bad, [])

    def test_inference_never_downloads(self):
        text = (NATIVE / "jhcore" / "inference.py").read_text()
        for word in ("ollama pull", "urlretrieve", "huggingface"):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    unittest.main()
