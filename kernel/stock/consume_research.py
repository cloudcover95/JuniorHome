#!/usr/bin/env python3
"""Consume a JuniorStock research payload.
Protocol: goldend-osai-omega/1

Paper gate + tritvec ingest + FieldCore tick + Gaia receipt + dialect identity.
No broker. No HID.
"""
from __future__ import annotations

from typing import Any

from kernel.stock.dialect import identity
from kernel.stock.fieldcore_hook import tick_signal
from kernel.stock.ingest_trit import ingest
from kernel.train.paper_gate_runtime import run_paper

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"


def consume(payload: dict[str, Any]) -> dict[str, Any]:
    ident = identity(payload)
    payload = dict(payload)
    payload["identity"] = ident
    action = payload.get("action", "HOLD")
    field = tick_signal(payload)

    if action == "HOLD" or float(payload.get("qty", 0)) <= 0:
        close = emit_receipt(f"stock_research hold asset={payload.get('asset_id')} sig={ident['sig']}")
        return {
            "ok": True,
            "skipped": "hold",
            "identity": ident,
            "fieldcore": field,
            "gaia_close": close,
            "protocol": "goldend-osai-omega/1",
            "model_pull": False,
        }

    paper = run_paper(
        ticker=str(payload.get("asset_id", "")),
        side=str(payload.get("side", "buy")),
        qty=float(payload.get("qty", 0)),
        limit_price=float((payload.get("telemetry") or [0])[0] or 0),
        rationale=str(payload.get("action", "")),
        source="swarm_research",
    )
    trit = ingest(payload)
    close = emit_receipt(
        f"stock_research asset={payload.get('asset_id')} action={action} sig={ident['sig']}"
    )
    return {
        "ok": True,
        "paper": paper,
        "tritvec": trit,
        "identity": ident,
        "fieldcore": field,
        "gaia_close": close,
        "hardware_allowed": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
