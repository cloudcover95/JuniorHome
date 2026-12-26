#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Sov.PIO (Pneumatic-Inertial-Optical) Sensor Fusion & Deterministic Macro-Automata Rail.

Completes `crispy-mouse` / `Sov.PIO` inside JuniorHome per `sovJuniorHome_techreportupv00001.txt`
and `LLC_GUARDS.md`:
  - `DeterministicMacroAutomata`: Loopback/probe-safe packet ring (`probe_only=True`,
    `hid_on_equity=False`, zero unrequested `/dev/cu.*` serial opens).
  - `PneumaticInertialOpticalController`: Exponential kinematic dampening across 3-axis IMU,
    pneumatic sip/puff differential (kPa), and optical gaze vectors, with deterministic
    emergency halt (`0x00..00`) on rapid inertial jerk + top-edge gaze lock.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import N_DIM, PROTOCOL, RATE, canonical_close, junior_absmean, seal_hashlib  # noqa: E402

HALT_PACKET = "0x" + ("0" * 40)


class DeterministicMacroAutomata:
    """Probe-only deterministic macro packet queue (`hid_on_equity=False` hard-locked)."""

    def __init__(self, probe_only: bool = True) -> None:
        self.probe_only = bool(probe_only)
        self.hid_on_equity = False
        self.emitted_packets: List[str] = []

    def execute_firmware_trigger(self, hex_payload: str, target_domain: str = "hmi_assistive") -> Dict[str, Any]:
        if target_domain.lower() in ("equity", "stock", "broker", "trade"):
            return {
                "ok": False,
                "blocked": "hid_on_equity_forbidden",
                "hid_on_equity": False,
            }
        pkt = f"EXEC:{hex_payload}"
        self.emitted_packets.append(pkt)
        return {
            "ok": True,
            "packet": pkt,
            "probe_only": self.probe_only,
            "hid_on_equity": False,
        }


class PneumaticInertialOpticalController:
    """Sov.PIO multi-modal sensor fusion with kinematic EMA dampening & killswitch intercept."""

    def __init__(self, damping_alpha: float = 0.25) -> None:
        self.automata = DeterministicMacroAutomata(probe_only=True)
        self.alpha = max(0.05, min(1.0, float(damping_alpha)))
        self.override_engaged = False
        self.smoothed_xy: Tuple[float, float] = (0.0, 0.0)

    def fuse_step(
        self,
        gaze_xy: Tuple[float, float],
        imu_xyz: Tuple[float, float, float],
        pressure_kpa: float = 101.325,
    ) -> Dict[str, Any]:
        gx, gy = float(gaze_xy[0]), float(gaze_xy[1])
        ax, ay, az = float(imu_xyz[0]), float(imu_xyz[1]), float(imu_xyz[2])
        inertial_delta = math.sqrt(ax * ax + ay * ay + max(0.0, abs(az) - 1.0) ** 2)
        pneumatic_delta = float(pressure_kpa) - 101.325  # > +1.5 puff, < -1.5 sip

        if inertial_delta > 15.0 and gy < 100.0:
            self.engage_killswitch()
            action = "EMERGENCY_HALT"
        else:
            sx = self.alpha * gx + (1.0 - self.alpha) * self.smoothed_xy[0]
            sy = self.alpha * gy + (1.0 - self.alpha) * self.smoothed_xy[1]
            self.smoothed_xy = (round(sx, 4), round(sy, 4))
            if pneumatic_delta >= 1.5:
                action = "PUFF_CONFIRM"
            elif pneumatic_delta <= -1.5:
                action = "SIP_CANCEL"
            else:
                action = "TRACK_DAMPED"

        vec = [
            self.smoothed_xy[0] / 1000.0,
            self.smoothed_xy[1] / 1000.0,
            ax / 16.0,
            ay / 16.0,
            (az - 1.0) / 16.0,
            pneumatic_delta / 5.0,
            inertial_delta / 20.0,
            -1.0 if self.override_engaged else 1.0,
        ] * 4
        pk = junior_absmean(vec[:N_DIM], winsor_p95=True)
        out: Dict[str, Any] = {
            "protocol": PROTOCOL,
            "action": action,
            "override_engaged": self.override_engaged,
            "smoothed_xy": list(self.smoothed_xy),
            "inertial_delta": round(inertial_delta, 4),
            "pneumatic_delta_kpa": round(pneumatic_delta, 4),
            "i2s_hex": pk["i2s_hex"],
            "trits": pk["trits"],
            "probe_only": True,
            "hid_on_equity": False,
        }
        out["receipt"] = seal_hashlib(out)
        return out

    def engage_killswitch(self) -> Dict[str, Any]:
        self.override_engaged = True
        return self.automata.execute_firmware_trigger(HALT_PACKET, target_domain="hmi_assistive")


def selftest() -> Dict[str, Any]:
    ctrl = PneumaticInertialOpticalController(damping_alpha=0.30)
    s1 = ctrl.fuse_step(gaze_xy=(420.0, 360.0), imu_xyz=(0.2, -0.1, 1.02), pressure_kpa=103.2)
    assert s1["action"] == "PUFF_CONFIRM" and s1["override_engaged"] is False
    # Equity trigger must be blocked fail-closed
    eq_blk = ctrl.automata.execute_firmware_trigger("0x01", target_domain="equity")
    assert eq_blk["ok"] is False and eq_blk["hid_on_equity"] is False
    # Rapid inertial jerk + gaze < 100 engages killswitch
    s2 = ctrl.fuse_step(gaze_xy=(200.0, 40.0), imu_xyz=(12.0, 11.0, 4.0), pressure_kpa=101.325)
    assert s2["action"] == "EMERGENCY_HALT" and s2["override_engaged"] is True
    assert ctrl.automata.emitted_packets[-1] == f"EXEC:{HALT_PACKET}"

    note = f"receipt: sov_pio_rail selftest | killswitch=true | hid_on_equity=false | i2s={s1['i2s_hex']} | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "track_action": s1["action"],
        "halt_verified": s2["override_engaged"],
        "equity_hid_blocked": True,
        "i2s_hex": s1["i2s_hex"],
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", s1["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
