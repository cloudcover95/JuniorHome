#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Unit tests for the JuniorLLM repo-cleanup & JuniorAssets archive-roadmap workflow."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from kernel.ui import desktop_server
from ports import mcp_os_mce_rail
from src.juniorllm.workflows import repo_cleanup_archive as rca

REPO_ROOT = Path(__file__).resolve().parents[3]


def _flags_ok(tc: unittest.TestCase, obj: dict) -> None:
    for key, val in rca.SAFETY_FLAGS.items():
        tc.assertEqual(obj.get(key), val, key)


class RepoCleanupArchiveTests(unittest.TestCase):
    def test_local_scan_categories_zero_deletes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir()
            rca._make_synthetic_repo(root)
            before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
            rm = rca.build_roadmap("SyntheticRepo", rca.scan_local_root(root), rca.load_juniorassets_index(None))
            after = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
            cats = {c["rel_path"]: c["category"] for c in rm["candidates"]}
            self.assertEqual(before, after)
            self.assertIs(rm["delete_executed"], False)
            _flags_ok(self, rm)
            found = set(cats.values())
            for cat in rca.CATEGORIES:
                self.assertIn(cat, found)
            self.assertEqual(cats["02_Assets/logo.png"], "asset")
            self.assertEqual(cats["01_Legal/contract.txt"], "private_data")
            self.assertEqual(cats["kernel/libfoo.so"], "binary_or_artifact")
            self.assertEqual(cats[".DS_Store"], "non_functional_clutter")
            self.assertNotIn("cad/fixtures/bracket.stl", cats)
            self.assertNotIn("README.md", cats)
            self.assertEqual(rm["pin_registry"]["module_count"], 28)
            self.assertEqual(rm["pin_registry"]["slot5"]["slug"], "JuniorMemSys")
            self.assertEqual(rm["pin_registry"]["slot25"]["state"], "ARCHIVED_BLOCKED")
            self.assertEqual(rm["pin_registry"]["slot28"]["slug"], "goldend")
            for c in rm["candidates"]:
                self.assertEqual(c["archive_target"], f"JuniorAssets/SyntheticRepo/{c['rel_path']}")
                self.assertEqual(c["archive_status"], "queued_for_archive")

    def test_tree_json_and_juniorassets_crosscheck(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td) / "tree.json"
            tree.write_text(json.dumps({"sha": "x", "tree": [
                {"path": "02_Assets", "type": "tree"},
                {"path": "02_Assets/hero.glb", "type": "blob", "size": 99, "sha": "abc"},
                {"path": ".env", "type": "blob", "size": 12},
                {"path": "build/out.iso", "type": "blob", "size": 50},
                {"path": "notes.log", "type": "blob", "size": 5},
                {"path": "docs/leak.md", "type": "blob", "host_path_marker": True},
            ]}), encoding="utf-8")
            ja = Path(td) / "juniorassets.json"
            ja.write_text(json.dumps({"tree": [
                {"path": "JuniorAssets/TreeRepo/02_Assets/hero.glb", "type": "blob"},
                {"path": "TreeRepo/notes.log", "type": "blob"},
            ]}), encoding="utf-8")
            rm = rca.build_roadmap("TreeRepo", rca.load_tree_json(tree), rca.load_juniorassets_index(ja))
            by = {c["rel_path"]: c for c in rm["candidates"]}
            self.assertNotIn("02_Assets", by)
            self.assertEqual(by["02_Assets/hero.glb"]["archive_status"], "archived_in_juniorassets")
            self.assertTrue(by["02_Assets/hero.glb"]["needs_owner_approval_to_delete"])
            self.assertEqual(by["notes.log"]["archive_status"], "archived_in_juniorassets")
            self.assertEqual(by[".env"]["archive_status"], "queued_for_archive")
            self.assertFalse(by[".env"]["needs_owner_approval_to_delete"])
            self.assertEqual(by["build/out.iso"]["category"], "binary_or_artifact")
            self.assertEqual(by["docs/leak.md"]["category"], "private_data")
            self.assertEqual(rm["counts"]["by_archive_status"], {"queued_for_archive": 3, "archived_in_juniorassets": 2})
            self.assertEqual(rm["target_archive_repo"], "cloudcover95/JuniorAssets")
            _flags_ok(self, rm)

    def test_carrier_memory_recall_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir()
            rca._make_synthetic_repo(root)
            rm = rca.build_roadmap("SyntheticRepo", rca.scan_local_root(root), rca.load_juniorassets_index(None))
            prev = None
            for c in rm["candidates"]:
                self.assertTrue(c["carrier_roundtrip_exact"])
                self.assertEqual(c["carrier_frame"]["codec"], "gaia_i2s")
                self.assertEqual(len(c["obsidian_ledger_receipt"]), 16)
                self.assertEqual(c["signature"], f"SyntheticRepo|{c['category']}|{c['rel_path']}")
                if prev is not None:
                    self.assertEqual(c["carrier_frame"]["prev_close"], prev)
                prev = c["obsidian_ledger_receipt"]
            self.assertEqual(rm["obsidian_ledger_tip"], prev)

            recs = rca.memory_records_from_candidates(rm["candidates"])
            q = rca.query_cleanup_memory(recs, "asset", k=5, meta=rca.record_meta(rm["candidates"]))
            self.assertTrue(q["hits"])
            self.assertEqual(q["hits"][0]["category"], "asset")
            self.assertIn(q["carrier_tier"], ("l0_stdlib", "l1_c11_cached"))
            self.assertEqual(len(q["carrier_receipt"]), 16)
            _flags_ok(self, q)

            out_json = Path(td) / "roadmap.json"
            out_md = Path(td) / "roadmap.md"
            out_mem = Path(td) / "mem.jsonl"
            cp = subprocess.run(
                [sys.executable, "-m", "src.juniorllm.workflows.repo_cleanup_archive",
                 "--scan-root", str(root), "--repo", "SyntheticRepo",
                 "--roadmap-out", str(out_json), "--markdown-out", str(out_md),
                 "--memory-jsonl", str(out_mem), "--query", "SyntheticRepo"],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(cp.returncode, 0, cp.stderr)
            self.assertTrue(out_json.is_file() and out_md.is_file() and out_mem.is_file())
            self.assertEqual(json.loads(out_json.read_text())["counts"]["total"], len(rm["candidates"]))
            self.assertIn("JuniorAssets/SyntheticRepo/", out_md.read_text())
            cp2 = subprocess.run(
                [sys.executable, str(REPO_ROOT / "src/juniorllm/workflows/repo_cleanup_archive.py"),
                 "--memory-jsonl", str(out_mem), "--query", "binary_or_artifact"],
                cwd=td, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(cp2.returncode, 0, cp2.stderr)
            res = json.loads(cp2.stdout)
            self.assertEqual(res["hits"][0]["category"], "binary_or_artifact")
            with self.assertRaises(ValueError):
                rca.write_memory_jsonl(Path(td) / "01_Legal" / "m.jsonl", rm["candidates"])
            with self.assertRaises(ValueError):
                rca.write_memory_jsonl(Path(td) / "m.parquet", rm["candidates"])

    def test_mcp_desktop_and_selftest_cli(self) -> None:
        tools = {t["name"]: t for t in mcp_os_mce_rail.as_mcp_tools()}
        self.assertEqual(len(tools), 15)
        self.assertIn("trinity_juniorassets_cleanup_status", tools)
        self.assertTrue(tools["trinity_juniorassets_cleanup_status"]["annotations"]["readOnlyHint"])
        mcp_res = mcp_os_mce_rail.call_mcp_tool("trinity_juniorassets_cleanup_status")
        self.assertTrue(mcp_res["ok"])
        self.assertEqual(mcp_res["target_archive_repo"], "cloudcover95/JuniorAssets")
        self.assertEqual(mcp_res["pin_registry"]["module_count"], 28)
        self.assertIn("present", mcp_res["roadmap_file"])
        _flags_ok(self, mcp_res)
        missing = rca.build_cleanup_workflow_status(Path("/nonexistent/gb48/roadmap.json"))
        self.assertIs(missing["roadmap_file"]["present"], False)

        port_box = {"port": 0}
        srv = ThreadingHTTPServer(("127.0.0.1", 0), desktop_server.make_handler(port_box))
        port = srv.server_address[1]
        port_box["port"] = port
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/workflows/repo-cleanup", timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(body["route"], "/api/workflows/repo-cleanup")
        self.assertEqual(body["pin_registry"]["module_count"], 28)
        _flags_ok(self, body)

        cp = subprocess.run(
            [sys.executable, "-m", "src.juniorllm.workflows.repo_cleanup_archive", "--selftest"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertEqual(json.loads(cp.stdout)["selftest"], "PASS")


if __name__ == "__main__":
    unittest.main()
