#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data_pop import (  # noqa: E402
    PopulationViolation, advisor_input, closes_from_stooq_csv,
    closes_from_yahoo_chart, from_coingecko_markets,
    from_finance_lake, from_polygon_snapshot, populate_watchlist)

CG = [{"id": "bitcoin", "symbol": "btc", "current_price": 100.0,
       "market_cap": 1e12, "total_volume": 5e10,
       "price_change_percentage_24h": 2.5,
       "last_updated": "2026-12-31T00:00:00Z"},
      {"id": "tether", "symbol": "usdt", "current_price": 1.0}]
POLY = {"tickers": [
    {"ticker": "X:ETHUSD", "lastTrade": {"p": 50.0},
     "day": {"v": 10, "vw": 49.0}, "todaysChangePerc": -1.0},
    {"ticker": "X:BTCUSD", "lastTrade": {"p": 100.0},
     "day": {"v": 99, "vw": 98.0}, "todaysChangePerc": 2.0}]}


class TestPopulation(unittest.TestCase):
    def test_operator_gate(self):
        with self.assertRaises(PopulationViolation):
            from_coingecko_markets(CG, "t")

    def test_coingecko_blacklist(self):
        rows = from_coingecko_markets(CG, "t", operator_initiated=True)
        self.assertEqual([r["symbol"] for r in rows], ["BTC"])
        self.assertEqual(rows[0]["yf_symbol"], "BTC-USD")

    def test_polygon_volume_sort(self):
        rows = from_polygon_snapshot(POLY, "t", operator_initiated=True)
        self.assertEqual([r["symbol"] for r in rows], ["BTC", "ETH"])
        self.assertEqual(rows[0]["vwap_24h"], 98.0)

    def test_yahoo_closes_usable(self):
        payload = {"chart": {"result": [{
            "meta": {"symbol": "spy"},
            "indicators": {"quote": [{
                "close": [float(i) for i in range(30)],
                "volume": [1] * 30}]}}]}}
        out = closes_from_yahoo_chart(payload)
        self.assertTrue(out["usable"])
        self.assertEqual(out["symbol"], "SPY")

    def test_stooq_sunset_and_short(self):
        out = closes_from_stooq_csv(
            "Date,Open,High,Low,Close,Volume\n2026-01-01,1,1,1,2,10\n")
        self.assertFalse(out["usable"])
        self.assertIn("2027", out["sunset"])

    def test_lake_fixture_only(self):
        rows = from_finance_lake([{"ticker": "SPY", "spot": 1.0,
                                   "z_score": 0.5, "q_mark": 0.2,
                                   "timestamp": "2026-04"}])
        self.assertTrue(rows[0]["fixture_only"])
        self.assertFalse(rows[0]["live"])

    def test_populate_dedupe_close(self):
        a = from_coingecko_markets(CG, "t", operator_initiated=True)
        b = from_polygon_snapshot(POLY, "t", operator_initiated=True)
        rec = populate_watchlist(a, b)
        self.assertEqual(rec["count"], 2)
        self.assertEqual(rec["rows"][0]["source"], "coingecko_markets")
        self.assertEqual(len(rec["close_256"]), 64)

    def test_advisor_abstain_short(self):
        self.assertTrue(advisor_input("SPY", [1.0] * 5, "yahoo", "t")
                        ["abstain"])
        self.assertTrue(advisor_input("SPY", [1.0] * 25, "yahoo", "t")
                        ["usable"])


if __name__ == "__main__":
    unittest.main()
