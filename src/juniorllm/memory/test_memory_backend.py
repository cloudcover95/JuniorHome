# src/juniorllm/memory/test_memory_backend.py
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.juniorllm.memory.memory_backend import (
    InMemoryBackend,
    JuniorLLMMemoryBackend,
    JuniorMemSysBackend,
    MemoryRecord,
    _py_i2s_hamming,
)


class JuniorLLMMemoryBackendTests(unittest.TestCase):
    def test_default_stub_unconnected_no_network(self):
        mb = JuniorLLMMemoryBackend()
        st = mb.status()
        self.assertEqual(st["status"], "stub_unconnected")
        self.assertFalse(st["connected"])
        self.assertTrue(st["read_only"])
        self.assertFalse(st["model_pull"])
        self.assertFalse(st["parquet"])
        self.assertFalse(st["network"])
        res = mb.query_topk("2424", k=3)
        self.assertEqual(res["hits"], [])
        self.assertTrue(res["abstain"])

    def test_injected_local_read_only_and_map_isolation(self):
        recs = [
            MemoryRecord("r0", "land", "2424", "gaia_i2s", "exact"),
            MemoryRecord("r1", "sea", "0000", "gaia_i2s", "far"),
            MemoryRecord("r2", "land", "2424", "gaia_i2s", "tie-second"),
            MemoryRecord("r3", "ms_export", "4949", "ms_i2s", "isolated"),
        ]
        mb = JuniorLLMMemoryBackend(records=recs)
        self.assertEqual(mb.status()["status"], "local_read_only")
        res = mb.query_topk("2424", k=2, i2s_map="gaia_i2s")
        self.assertEqual([h["record_id"] for h in res["hits"]], ["r0", "r2"])
        self.assertTrue(all(h["i2s_map"] == "gaia_i2s" for h in res["hits"]))
        ms = mb.query_topk("4949", k=5, i2s_map="ms_i2s")
        self.assertEqual([h["record_id"] for h in ms["hits"]], ["r3"])

    def test_jsonl_load_and_forbidden_paths(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mem.jsonl"
            p.write_text(json.dumps({"id": "a", "domain": "os", "i2s_hex": "24"}) + "\n", encoding="utf-8")
            mb = JuniorLLMMemoryBackend(local_jsonl_path=p)
            self.assertEqual(mb.status()["status"], "local_read_only")
            self.assertEqual(mb.status()["record_count"], 1)
            missing = JuniorLLMMemoryBackend(local_jsonl_path=Path(td) / "absent.jsonl")
            self.assertEqual(missing.status()["status"], "stub_unconnected")

        with self.assertRaises(ValueError):
            JuniorLLMMemoryBackend(local_jsonl_path=Path("/tmp/01_Legal/secret.jsonl"))
        with self.assertRaises(ValueError):
            JuniorLLMMemoryBackend(local_jsonl_path=Path("/tmp/02_Assets/dump.jsonl"))
        with self.assertRaises(ValueError):
            JuniorLLMMemoryBackend(local_jsonl_path=Path("/tmp/dump.parquet"))
        with self.assertRaises(ValueError):
            JuniorLLMMemoryBackend(records=[], is_curated_subset=True)

    def test_python_fallback_matches_optimized_hamming(self):
        from kernel.bench.i2s_protocol_opt import i2s_hamming_batch

        pairs = [("2424", "2424"), ("2424", "0000"), ("24", "242400"), ("", "24")]
        for a, b in pairs:
            self.assertEqual(_py_i2s_hamming(a, b), i2s_hamming_batch(a, [b])[0], (a, b))

    def test_existing_sheep_backends_preserved(self):
        mem = InMemoryBackend()
        mem.store_awakening({"id": 1})
        self.assertEqual(mem.get_history(), [{"id": 1}])
        stub = JuniorMemSysBackend()
        self.assertFalse(stub.is_connected())


if __name__ == "__main__":
    unittest.main()
