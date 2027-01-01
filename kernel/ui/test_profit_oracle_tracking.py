#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""Package-sync tests: synthetic labelled, descriptive only."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))

from profit_oracle_tracking import (  # noqa: E402
    PaperLedger, consensus_fields, inference_record, score_outcomes,
    verify_chain)

UP = [100.0 * math.exp(0.0004 * i * i) for i in range(30)]  # synthetic


class TestTracking(unittest.TestCase):
    def test_described_and_scored(self):
        self.assertEqual(consensus_fields(UP)["status"], "described")
        r = inference_record("AAPL", UP, "synthetic", "t")
        self.assertTrue(verify_chain([r])["ok"])
        self.assertEqual(score_outcomes([r], {"AAPL": UP[-1] + 1})["hits"], 1)

    def test_abstain_and_caps(self):
        self.assertEqual(consensus_fields([100.0] * 30)["reason"], "ghosting")
        self.assertFalse(PaperLedger().record("AAPL", 251.0)["accepted"])


if __name__ == "__main__":
    unittest.main()
