#!/usr/bin/env python3
"""Home-side stock path check. No network. No broker.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from kernel.stock.dialect import identity
from kernel.stock.privilege_split import DeterministicRiskGate, emit_intent


def main() -> int:
    gate = DeterministicRiskGate(paper_only=True, min_interval_s=0.0)
    ok = emit_intent("CHK", "BUY", 1.0, 10.0, "phase")
    decision = gate.evaluate(ok)
    assert decision["pass"] is True
    assert decision["paper"] is True
    assert decision["intent"]["side"] == "buy"

    bad = emit_intent("CHK", "hodl", 1.0, 10.0, "bad")
    rejected = gate.evaluate(bad)
    assert rejected["pass"] is False

    zero = emit_intent("CHK", "buy", 0.0, 10.0, "zero")
    assert gate.evaluate(zero)["pass"] is False

    ident = identity({"asset_id": "CHK", "action": "PROPOSE_BUY"})
    assert ident["dialect"] == "goldend"
    assert ident["op"] == "stock.research"
    assert len(ident["sig"]) == 16

    print("stock_phase_check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
