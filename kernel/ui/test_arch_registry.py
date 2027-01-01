#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import arch_registry as A  # noqa: E402


def series(n=30, step=1.01):
    out, v = [], 100.0
    for _ in range(n):
        out.append(v)
        v *= step
    return out


class ArchRegistry(unittest.TestCase):
    def test_registry32(self):
        self.assertEqual(len(A.REGISTRY), 32)
        snap = A.resolve_vars()
        self.assertEqual(snap["train"], False)
        self.assertEqual(snap["chronos_label"], "chronos")
        self.assertEqual(snap["guard_name"], "JuniorGuard")

    def test_sealed_and_unknown_raise(self):
        for bad in ({"train": True}, {"advice": True},
                    {"fetch": True}, {"chronos_label": "chronus"},
                    {"nope": 1}, {"velocity_window": 99}):
            with self.assertRaises(A.VariableViolation):
                A.resolve_vars(bad)

    def test_candidate_override_labelled(self):
        snap = A.resolve_vars({"velocity_window": 7})
        self.assertEqual(snap["velocity_window"], 7)
        self.assertEqual(A.resolve_vars()["velocity_window"], 5)

    def test_flagstaff_pore(self):
        full = {f"v{i}_": True for i in range(1, 7)}
        self.assertEqual(A.flagstaff_pore(full)["pore"], "ALLOW")
        full["v3_"] = False
        self.assertEqual(A.flagstaff_pore(full)["pore"], "DENY")
        self.assertEqual(A.flagstaff_pore({"v1_": True})["pore"],
                         "ABSTAIN")
        with self.assertRaises(A.VariableViolation):
            A.flagstaff_pore({"V1_": True})

    def test_chronos_rejects_chronus(self):
        self.assertEqual(A.chronos_stamp("2026-12-31")["clock"],
                         "chronos")
        with self.assertRaises(A.VariableViolation):
            A.chronos_stamp("chronus 2026")

    def test_i2s_roundtrip(self):
        trits = [0, 1, -1, 0, 1, 1, -1, -1]
        self.assertEqual(A.pack_i2s([0, 1, -1, 0]), "24")
        self.assertEqual(A.unpack_i2s(A.pack_i2s(trits), 8), trits)

    def test_mem_ledger_chain_deterministic(self):
        votes = {f"v{i}_": True for i in range(1, 7)}
        r1 = A.mem_ledger_record("aapl", series(), "stooq-delayed",
                                 "2026-12-31T21:00:00", votes=votes)
        r1b = A.mem_ledger_record("aapl", series(), "stooq-delayed",
                                  "2026-12-31T21:00:00", votes=votes)
        self.assertEqual(r1, r1b)
        self.assertEqual(r1["registry_size"], 32)
        self.assertEqual(r1["pore"]["pore"], "ALLOW")
        self.assertFalse(r1["advice"])
        r2 = A.mem_ledger_record("msft", series(step=0.99),
                                 "stooq-delayed", "2026-12-31T21:01:00",
                                 votes=votes, prev_close=r1["close_256"])
        self.assertTrue(A.verify_chain([r1, r2])["ok"])
        r2["direction_trit"] = 0
        self.assertFalse(A.verify_chain([r1, r2])["ok"])

    def test_insufficient_history_abstains(self):
        r = A.mem_ledger_record("spy", [1.0, 2.0], "stooq-delayed",
                                "2026-12-31")
        self.assertEqual(r["status"], "abstain")
        self.assertIsNone(r["trit_i2s"])
        self.assertEqual(r["pore"]["pore"], "ABSTAIN")


if __name__ == "__main__":
    unittest.main()
