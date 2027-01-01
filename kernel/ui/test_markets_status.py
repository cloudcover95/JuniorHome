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

    def test_sovereign_fields_deterministic(self):
        closes = [100.0 * (1.01 ** i) for i in range(30)]
        f = ms.sovereign_fields(closes)
        self.assertAlmostEqual(f["velocity_pct_day"], 0.9950, places=3)
        self.assertAlmostEqual(f["acceleration_pct_day"], 0.0, places=3)
        self.assertGreater(f["zscore"], 0)
        self.assertIn(f["phase"], ms.PHASES)
        self.assertEqual(f["history_sessions"], 30)
        down = ms.sovereign_fields([100.0 * (0.99 ** i)
                                    for i in range(30)])
        self.assertLess(down["velocity_pct_day"], 0)
        short = ms.sovereign_fields([1.0, 2.0])
        self.assertIsNone(short["velocity_pct_day"])
        self.assertEqual(short["phase"], "insufficient history")

    def test_refresh_attaches_fields_and_labels_history_failure(self):
        hist = "Date,Open,High,Low,Close,Volume\n" + "".join(
            "2026-12-%02d,1,1,1,%.4f,1\n" % (d, 100 * 1.01 ** d)
            for d in range(1, 29))
        def opener(url):
            return hist if "/q/d/l/" in url else CSV
        with tempfile.TemporaryDirectory() as td:
            out = ms.refresh_quotes(mesh=Path(td), opener=opener)
            self.assertIn(out["tiles"][0]["phase"], ms.PHASES)
            self.assertIsNone(out["tiles"][1]["price"])
        def opener2(url):
            if "/q/d/l/" in url:
                raise OSError("hist down")
            return CSV
        with tempfile.TemporaryDirectory() as td:
            out = ms.refresh_quotes(mesh=Path(td), opener=opener2)
            self.assertEqual(out["tiles"][0]["phase"],
                             "history fetch failed")
            self.assertEqual(out["tiles"][0]["price"], 270.23)

    def test_refresh_failure_honest(self):
        def boom(url):
            raise OSError("down")
        with tempfile.TemporaryDirectory() as td:
            out = ms.refresh_quotes(mesh=Path(td), opener=boom)
            self.assertFalse(out["ok"])
            self.assertEqual(out["tiles"], [])
            self.assertFalse((Path(td) / ms.FETCH_LEDGER).exists())


    def test_trit_polyp_graph(self):
        tiles = []
        for sym, rate in (("AAPL", 1.01), ("MSFT", 1.01),
                          ("XOM", 0.99)):
            t = {"symbol": sym}
            t.update(ms.sovereign_fields(
                [100.0 * rate ** i for i in range(40)]))
            tiles.append(t)
        self.assertEqual(tiles[0]["polyp"], "extended")
        self.assertEqual(tiles[2]["polyp"], "retracted")
        g = ms.graph_readout(tiles)
        self.assertEqual(g["stellation"]["pairs"], 3)
        self.assertEqual(len(g["coral"]["bleaching"]), 4)
        self.assertEqual(g, ms.graph_readout(tiles))


if __name__ == "__main__":
    unittest.main()
