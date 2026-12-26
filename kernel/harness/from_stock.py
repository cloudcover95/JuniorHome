#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Paper-Only Stock Research -> UniversalAssetNode ATML/Koopman & Local Inference Bridge."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.engines.universal_asset_atml_rail import UniversalAssetNode  # noqa: E402
from kernel.harness.local_infer import infer_local  # noqa: E402


def infer_from_stock(
    payload: Dict[str, Any],
    envelope_id: str = "",
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    asset_id = str(payload.get("asset_id") or "PAPER_IDX")
    action = str(payload.get("action") or "ANALYZE")
    pin = str((payload.get("identity") or {}).get("sig") or "")
    ticks_t0 = payload.get("ticks_t0") or [100.0 + 0.25 * i for i in range(16)]
    ticks_t1 = payload.get("ticks_t1") or [100.2 + 0.27 * i for i in range(16)]

    node = UniversalAssetNode()
    atml_eval = node.evaluate_asset(asset_id=asset_id, ticks_t0=ticks_t0, ticks_t1=ticks_t1)
    prompt = f"stock:{asset_id}:{action}:regime={atml_eval['liquidity']['regime']}"
    res = infer_local(prompt, envelope_id=envelope_id, pin=pin, runtime="stock", log_path=log_path)
    res["paper_only"] = True
    res["broker"] = False
    res["hid_on_equity"] = False
    res["universal_asset"] = {
        "regime": atml_eval["liquidity"]["regime"],
        "gamma_signal": atml_eval["atml"]["gamma_signal"],
        "koopman_eigen": atml_eval["koopman"]["leading_koopman_eigen"],
        "risk_pass": atml_eval["risk_decision"]["pass"],
        "i2s_hex": atml_eval["atml"]["i2s_hex"],
    }
    return res


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        out = infer_from_stock(
            {"asset_id": "CHK_PAPER", "action": "PROPOSE_BUY", "identity": {"sig": "a1b2c3d4e5f60718"}},
            envelope_id="stock_atml_env",
            log_path=Path(td) / "stock_infer.jsonl",
        )
        assert out["status"] == "routed_local" and out["paper_only"] is True and out["broker"] is False
        assert out["model_pull"] is False and out["universal_asset"]["risk_pass"] is True
    return {
        "protocol": "goldend-osai-omega/1",
        "selftest": "PASS",
        "status": out["status"],
        "universal_asset": out["universal_asset"],
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
