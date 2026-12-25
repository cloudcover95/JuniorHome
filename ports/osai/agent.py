# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""osai bridge for ports.agent (Calc fast-path, serial 45 W cursor fallback, agy_local SDK).

All returned structures are JSON-serializable dicts. Zero JavaScript, zero downloads.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from ports.agent import agy_local, calc, envelope, observe_act

PROTOCOL = "goldend-osai-omega/1"


def model_slots() -> Dict[str, Any]:
    """Return 16 GB M4 local model catalog and rejected tag guidance."""
    return {
        "protocol": PROTOCOL,
        "default_model": agy_local.DEFAULT_MODEL,
        "ollama_base_url": agy_local.DEFAULT_OLLAMA_BASE_URL,
        "llama_server_url": agy_local.DEFAULT_LLAMA_SERVER_URL,
        "disallowed": agy_local.DISALLOWED_MODEL_TAGS,
        "models": agy_local.MODEL_CATALOG,
        "model_pull": False,
    }


def agy_status() -> Dict[str, Any]:
    return agy_local.sdk_status()


def overview() -> Dict[str, Any]:
    gov = envelope.DutyCycleGovernor()
    return {
        "protocol": PROTOCOL,
        "envelope": gov.spec(),
        "calc_backends": calc.probe_backends(),
        "agy_local": agy_local.sdk_status(),
        "model_slots": model_slots(),
        "routing_rule": "Prefer Calc UNO/openpyxl/OOXML (<100 ms, 0 vision) over serial GUI fallback (0.3-1.0 Hz, 45 W cap).",
    }


def calc_selftest() -> Dict[str, Any]:
    return calc.selftest()


def calc_chore(path: str, edits: Dict[str, Any], export_csv: Optional[str] = None) -> Dict[str, Any]:
    return calc.execute_chore(path=path, edits=edits, export_csv=export_csv)


def observe_act_dryrun(goal: str, kind: str = "gui", cell_count: int = 1, has_api: bool = False) -> Dict[str, Any]:
    return observe_act.run_step(goal=goal, kind=kind, cell_count=cell_count, has_api=has_api, dry_run=True)
