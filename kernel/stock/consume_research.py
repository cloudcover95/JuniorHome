#!/usr/bin/env python3
"""Consume a JuniorStock research payload.
Protocol: goldend-osai-omega/1

Paper gate + tritvec ingest. No broker. No HID.
"""
from __future__ import annotations

from typing import Any

from kernel.stock.ingest_trit import ingest
from kernel.train.paper_gate_runtime import run_paper


def consume(payload: dict[str, Any]) -> dict[str, Any]:
    action = payload.get("action", "HOLD")
    if action == "HOLD" or float(payload.get("qty", 0)) <= 0:
        return {"ok": True, "skipped": "hold", "protocol": "goldend-osai-omega/1"}

    paper = run_paper(
        ticker=str(payload.get("asset_id", "")),
        side=str(payload.get("side", "buy")),
        qty=float(payload.get("qty", 0)),
        limit_price=float((payload.get("telemetry") or [0])[0] or 0),
        rationale=str(payload.get("action", "")),
        source="swarm_research",
    )
    trit = ingest(payload)
    return {
        "ok": True,
        "paper": paper,
        "tritvec": trit,
        "hardware_allowed": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
