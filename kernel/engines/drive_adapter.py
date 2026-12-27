#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorDrive -> CAD Kinematic Ackermann/Bicycle & LiDAR TTC Safety Adapter (`launch=False`)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import N_DIM, PROTOCOL, RATE, canonical_close, junior_absmean  # noqa: E402


def sim_note(name: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """Canonical JuniorDrive -> cad runtime note with kinematic bicycle & LiDAR TTC safety check."""
    x = float(state.get("x_m", 0.0))
    y = float(state.get("y_m", 0.0))
    yaw = float(state.get("yaw_rad", 0.0))
    speed = float(state.get("speed_mps", 0.0))
    steer = max(-0.52, min(0.52, float(state.get("steer_rad", 0.0))))
    wheelbase = max(0.25, float(state.get("wheelbase_m", 0.33)))  # F1TENTH / rover default 0.33 m
    dt = max(0.005, min(0.2, float(state.get("dt_s", 0.05))))
    lidar_min_m = float(state.get("lidar_min_m", 5.0))

    ttc_s = lidar_min_m / max(0.05, abs(speed))
    emergency_brake = ttc_s < 0.85 and speed > 0.1
    eff_speed = 0.0 if emergency_brake else speed

    next_x = round(x + eff_speed * math.cos(yaw) * dt, 6)
    next_y = round(y + eff_speed * math.sin(yaw) * dt, 6)
    next_yaw = round(yaw + (eff_speed / wheelbase) * math.tan(steer) * dt, 6)

    vec = [next_x, next_y, next_yaw, eff_speed, steer, lidar_min_m, min(ttc_s, 10.0), -1.0 if emergency_brake else 1.0] * 4
    pk = junior_absmean(vec[:N_DIM], winsor_p95=True)
    return {
        "runtime": "cad",
        "module": "drive",
        "name": name,
        "state": state,
        "kinematics": {
            "next_x_m": next_x,
            "next_y_m": next_y,
            "next_yaw_rad": next_yaw,
            "effective_speed_mps": eff_speed,
            "ttc_s": round(min(ttc_s, 99.0), 4),
            "emergency_brake": emergency_brake,
        },
        "i2s_hex": pk["i2s_hex"],
        "launch": False,
        "protocol": PROTOCOL,
        "model_pull": False,
    }


def selftest() -> Dict[str, Any]:
    cruise = sim_note("f1tenth_lap", {"x_m": 1.0, "y_m": 0.0, "yaw_rad": 0.1, "speed_mps": 3.2, "steer_rad": 0.08, "lidar_min_m": 6.5})
    assert cruise["runtime"] == "cad" and cruise["kinematics"]["emergency_brake"] is False and cruise["model_pull"] is False
    halt = sim_note("obstacle_stop", {"x_m": 2.0, "y_m": 0.5, "yaw_rad": 0.0, "speed_mps": 4.0, "steer_rad": 0.0, "lidar_min_m": 1.2})
    assert halt["kinematics"]["emergency_brake"] is True and halt["kinematics"]["effective_speed_mps"] == 0.0
    note = f"receipt: drive_adapter selftest | cruise_i2s={cruise['i2s_hex']} | ttc_brake=true | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "cruise_i2s_hex": cruise["i2s_hex"],
        "ttc_emergency_brake_verified": True,
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", cruise["i2s_hex"], note),
    }


def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus."""
    import sys
    from pathlib import Path as _Path
    try:
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    except ImportError:
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "kernel.engines.drive_adapter JuniorDrive cad slot 17 adapter protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.engines.drive_adapter gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.engines.drive_adapter", "rate": RATE,
        "bind_host": BIND_HOST, "pin_status": "pin:live", "flags": _flags,
        "prev": prev, "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


def land_pin_envelope_summary() -> Dict[str, Any]:
    """Read-only JuniorDrive land-pin envelope summary surfaced through drive_adapter (slot 17, cad, land)."""
    from kernel.engines import fsd_drive_rail

    base = fsd_drive_rail.land_pin_envelope_summary()
    return {
        **base,
        "adapter": "kernel.engines.drive_adapter",
        "kinematic_safety": "ackermann_bicycle_lidar_ttc",
        "launch": False,
        "model_pull": False,
        "trademark_hygiene_ok": True,
    }


def land_pin_envelope_report(junior_drive_root=None):
    """Read-only JuniorDrive land-pin envelope (64083f3), delegated to kernel.engines.fsd_drive_rail.

    Same report as fsd_drive_rail.junior_drive_land_pin_envelope(): domain=land, L0 default,
    L1 optional, c_kernel False (goldend owns the C kernel), landrover_hits 0. No actuation.
    """
    from kernel.engines import fsd_drive_rail

    rep = dict(fsd_drive_rail.junior_drive_land_pin_envelope(junior_drive_root))
    rep["surfaced_via"] = "kernel.engines.drive_adapter"
    return rep

if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
