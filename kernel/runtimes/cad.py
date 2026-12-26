#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""CAD runtime: JuniorDrive kinematic TTC adapter + JuniorOmega dry-run spatial rail (`launch=False`)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from kernel.engines import drive_adapter, omega_spatial_rail


def status() -> Dict[str, Any]:
    return {
        "runtime": "cad",
        "consumer": "kernel/engines/drive_adapter.py",
        "engines": [
            "kernel/engines/drive_adapter.py",
            "kernel/engines/omega_spatial_rail.py",
            "cad/deck_dfm_gate.py",
        ],
        "launch": False,
        "ue5_launch": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


def execute(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    drv = drive_adapter.sim_note(
        str(data.get("name", "cad_rover_dryrun")),
        data.get("state") or {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.05, "speed_mps": 2.4, "steer_rad": 0.04, "lidar_min_m": 5.0},
    )
    om = omega_spatial_rail.selftest()
    return {
        "runtime": "cad",
        "ok": bool(om["ok"] and drv["launch"] is False),
        "launch": False,
        "drive_i2s_hex": drv["i2s_hex"],
        "omega_close": om["close"],
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
