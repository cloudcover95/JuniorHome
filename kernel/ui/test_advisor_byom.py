#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import advisor_byom as B  # noqa: E402

VOTES = {f"v{i}_": True for i in range(1, 7)}


def series(n=30, step=1.01):
    out, v = [], 100.0
    for _ in range(n):
        out.append(v)
        v *= step
    return out


def synthetic_operator(packet):
    # Test fixture only: the operator's own model, not shipped logic.
    return {"model_id": "synthetic-operator-fixture",
            "model_version": "test1", "direction_trit": 1,
            "confidence_milli": 600, "rationale_label": "fixture"}


class AdvisorByom(unittest.TestCase):
    def packet(self, votes=VOTES, closes=None):
        return B.descriptive_packet(
            "TEST", closes or series(), "synthetic-fixture",
            "2026-12-31T00:00:00", votes=votes)

    def test_registry32_shown(self):
        shown = B.registry32_shown()
        self.assertEqual(shown["registry_size"], 32)
        labels = {v["name"]: v["label"] for v in shown["variables"]}
        self.assertEqual(labels["advice"], "sealed")
        self.assertEqual(labels["train"], "sealed")
        self.assertTrue(shown["variables_close"])

    def test_no_model_abstains_no_shipped_call(self):
        rec = B.run_operator_model(self.packet())
        self.assertEqual(rec["status"], "abstain")
        self.assertIsNone(rec["operator_call"])
        self.assertFalse(rec["shipped_calls"])
        self.assertFalse(rec["advice"])
        self.assertFalse(rec["executed"])
        self.assertTrue(rec["operator_call_local_only"])

    def test_operator_model_local_record_and_scoring(self):
        rec = B.run_operator_model(self.packet(), synthetic_operator)
        self.assertEqual(rec["status"], "described")
        self.assertEqual(rec["direction_trit"], 1)
        self.assertTrue(rec["model_invoked"])
        abstain = B.run_operator_model(
            self.packet(), synthetic_operator,
            prev_close=rec["close_256"])
        # second record same packet described; score both + abstain
        no_model = B.run_operator_model(
            self.packet(), None, prev_close=abstain["close_256"])
        records = [rec, abstain, no_model]
        self.assertTrue(B.verify_chain(records)["ok"])
        ref = rec["reference_close"]
        score = B.score_operator_outcomes(records, {"TEST": ref * 1.05})
        self.assertEqual(score["total"], 3)
        self.assertEqual(score["scored"], 2)
        self.assertEqual(score["hits"], 2)
        self.assertEqual(score["abstained"], 1)
        self.assertAlmostEqual(score["coverage"], 2 / 3, places=4)

    def test_pore_deny_and_missing_do_not_invoke(self):
        def exploding(packet):
            raise AssertionError("model must not be invoked")
        deny = dict(VOTES, v3_=False)
        rec = B.run_operator_model(self.packet(votes=deny), exploding)
        self.assertEqual(rec["status"], "abstain")
        self.assertFalse(rec["model_invoked"])
        rec = B.run_operator_model(self.packet(votes={}), exploding)
        self.assertEqual(rec["status"], "abstain")
        self.assertFalse(rec["model_invoked"])

    def test_invalid_operator_output_and_sealed_raise(self):
        def bad(packet):
            return {"model_id": "x", "model_version": "1",
                    "direction_trit": 2, "confidence_milli": 1,
                    "rationale_label": "bad"}
        with self.assertRaises(B.OperatorModelViolation):
            B.run_operator_model(self.packet(), bad)
        with self.assertRaises(B.VariableViolation):
            B.descriptive_packet("TEST", series(), "s",
                                 "2026-12-31", overrides={"advice": True})

    def test_insufficient_history_abstains(self):
        rec = B.run_operator_model(
            self.packet(closes=series(5)), synthetic_operator)
        self.assertEqual(rec["status"], "abstain")
        self.assertFalse(rec["model_invoked"])

    def test_paper_caps(self):
        paper = B.PaperLedger()
        rec = B.run_operator_model(self.packet(), synthetic_operator,
                                   paper=paper, paper_notional=9999)
        self.assertFalse(rec["paper"]["accepted"])
        self.assertFalse(rec["executed"])

    def test_tamper_detected(self):
        rec = B.run_operator_model(self.packet(), synthetic_operator)
        rec2 = dict(rec, direction_trit=-1)
        self.assertFalse(B.verify_chain([rec2])["ok"])


if __name__ == "__main__":
    unittest.main()
