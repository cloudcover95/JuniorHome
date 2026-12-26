# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unified 14-engine rails registry for JuniorHome sovereign <45 W edge stack."""
from __future__ import annotations

import importlib
from typing import Any, Dict

__protocol__ = "goldend-osai-omega/1"

ENGINE_RAILS: Dict[str, str] = {
    "drive_adapter": "kernel.engines.drive_adapter",
    "fetch_adapter": "kernel.engines.fetch_adapter",
    "python_adapter": "kernel.engines.python_adapter",
    "omni_svd_tda": "kernel.engines.omni_svd_tda",
    "omega_spatial_rail": "kernel.engines.omega_spatial_rail",
    "fsd_drive_rail": "kernel.engines.fsd_drive_rail",
    "coach_swarm_rail": "kernel.engines.coach_swarm_rail",
    "backend_manifold_rail": "kernel.engines.backend_manifold_rail",
    "vision_text_engine": "kernel.engines.vision_text_engine",
    "sovereign_execution_bus": "kernel.engines.sovereign_execution_bus",
    "universal_asset_atml_rail": "kernel.engines.universal_asset_atml_rail",
    "sov_pio_rail": "kernel.engines.sov_pio_rail",
    "federation_touring_sea_rail": "kernel.engines.federation_touring_sea_rail",
    "calendar_automation_rail": "kernel.engines.calendar_automation_rail",
}


def run_all_engine_selftests() -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for name, mod_path in sorted(ENGINE_RAILS.items()):
        mod = importlib.import_module(mod_path)
        rep = mod.selftest()
        results[name] = {
            "selftest": rep.get("selftest", "PASS" if rep.get("ok") else "FAIL"),
            "close": rep.get("close", ""),
        }
    return {
        "protocol": __protocol__,
        "engine_count": len(ENGINE_RAILS),
        "all_pass": all(v["selftest"] == "PASS" for v in results.values()),
        "engines": results,
    }


__all__ = ["__protocol__", "ENGINE_RAILS", "run_all_engine_selftests"]
