#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Tests for markets_status: parser, ledger tiles, no-network status."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kernel.ui import markets_status as ms  # noqa: E402

CSV = ("Symbol,Date,Time,Open,High,Low,Close,Volume\n"
       "AAPL.US,2026-12-31,22:00:19,270.0,272.3,266.72,270.23,61436228\n"
       "XXXX.US,N/D,N/D,N/D,N/D,N/D,N/D,N/D\n")


class TestMarketsStatus(unittest.TestCase):
    def test_parse_and_nd(self):
        tiles = ms.parse_stooq_csv(CSV)
        self.assertEqual(len(tiles), 2)
        self.assertEqual(tiles[0]["symbol"], "AAPL")
        self.assertEqual(tiles[0]["price"], 270.23)
        self.assertTrue(tiles[0]["delayed"])
        self.assertIsNone(tiles[1]["price"])
        self.assertEqual(tiles[1]["label"], "no_data")

    def test_status_empty_no_sim_no_network(self):
        with tempfile.TemporaryDirectory() as td:
            st = ms.status(mesh=Path(td), vault=Path(td))
            self.assertEqual(st["tiles"], [])
            self.assertIn("none yet", st["tiles_source"])
            self.assertFalse(st["flags"]["fetch"])

    def test_refresh_ledgers_and_status_reads_back(self):
        with tempfile.TemporaryDirectory() as td:
            mesh = Path(td)
            out = ms.refresh_quotes(mesh=mesh, opener=lambda url: CSV)
            self.assertTrue(out["ok"] and out["ledgered"])
            self.assertTrue(out["operator_initiated"])
            st = ms.status(mesh=mesh, vault=mesh)
            self.assertEqual(st["tiles"][0]["price"], 270.23)
            self.assertEqual(st["ledgers"]["markets_fetch"]["count"], 1)

    def test_refresh_failure_honest(self):
        def boom(url):
            raise OSError("down")
        with tempfile.TemporaryDirectory() as td:
            out = ms.refresh_quotes(mesh=Path(td), opener=boom)
            self.assertFalse(out["ok"])
            self.assertEqual(out["tiles"], [])
            self.assertFalse((Path(td) / ms.FETCH_LEDGER).exists())


if __name__ == "__main__":
    unittest.main()
