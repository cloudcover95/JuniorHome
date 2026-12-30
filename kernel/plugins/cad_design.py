# SPDX-License-Identifier: MIT
"""cad_design — CAD design plugin (JuniorEats-shaped).

Takes design options, validates them against the
declared spec, derives a deterministic design token
from the canonical option set, seals a receipt, and
pools the run into kernel.ledgers (module
cad.design). The token is the design's identity:
same options, same token, on any machine."""
from __future__ import annotations

import hashlib
import json

OPTIONS = {
    "units": ["mm", "inch"],
    "material": ["pla", "petg", "abs", "resin", "aluminum", "plywood"],
    "tolerance_mm": [0.1, 0.2, 0.3, 0.5],
    "finish": ["raw", "sanded", "primed", "anodized"],
    "process": ["fdm", "sla", "cnc", "laser"],
}
MODULE = "cad.design"


def _pool(record):
    try:
        from kernel.ledgers.ledger_pool import LedgerPool, default_root
        return LedgerPool(default_root()).ingest(record)
    except Exception as e:
        return {"pooled": False, "reason": str(e)}


def design(payload):
    opts = {}
    for key, allowed in OPTIONS.items():
        val = payload.get(key, allowed[0])
        if val not in allowed:
            return {"ok": False, "plugin": MODULE,
                    "error": f"option {key}={val!r} not in {allowed}"}
        opts[key] = val
    canon = json.dumps(opts, sort_keys=True)
    token = hashlib.sha256(canon.encode()).hexdigest()[:16]
    record = {"module": MODULE, "options": opts,
              "design_token": token, "paper_only": False}
    pooled = _pool({**record, "trit_pack_score": {
        "composite_score": None}})
    return {"ok": True, "plugin": MODULE, "options": opts,
            "design_token": token, "close": token,
            "pooled": pooled.get("pooled", True) if isinstance(pooled, dict) else True,
            "ledger_close": pooled.get("close") if isinstance(pooled, dict) else None}
