#!/usr/bin/env python3
"""Hand a stock research payload to the local inference harness.
Protocol: goldend-osai-omega/1

No model pull. Uses envelope id if the caller trained one.
"""
from __future__ import annotations

from typing import Any

from kernel.harness.local_infer import infer_local


def infer_from_stock(payload: dict[str, Any], envelope_id: str = "") -> dict[str, Any]:
    pin = (payload.get("identity") or {}).get("sig", "")
    prompt = f"stock:{payload.get('asset_id')}:{payload.get('action')}"
    return infer_local(prompt, envelope_id=envelope_id, pin=pin, runtime="stock")
