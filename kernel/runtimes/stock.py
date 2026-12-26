#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Stock runtime: Paper-only UniversalAssetNode (`ATML` + `TernaryLiquidityManifold` + `Koopman DMD`)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from kernel.engines.universal_asset_atml_rail import UniversalAssetNode


def status() -> Dict[str, Any]:
    return {
        "runtime": "stock",
        "consumer": "kernel/stock/consume_research.py",
        "engine": "kernel/engines/universal_asset_atml_rail.py",
        "paper": True,
        "broker": False,
        "mint": False,
        "pool": "held",
        "hid_on_equity": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


def execute(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    node = UniversalAssetNode()
    t0 = data.get("ticks_t0") or [100.0 + 0.3 * i for i in range(16)]
    t1 = data.get("ticks_t1") or [100.35 + 0.32 * i for i in range(16)]
    rep = node.evaluate_asset(str(data.get("asset_id", "JCHOME_PAPER")), t0, t1)
    return {
        "runtime": "stock",
        "ok": bool(rep["risk_decision"]["pass"]),
        "paper": True,
        "broker": False,
        "regime": rep["liquidity"]["regime"],
        "koopman_eigen": rep["koopman"]["leading_koopman_eigen"],
        "i2s_hex": rep["atml"]["i2s_hex"],
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
