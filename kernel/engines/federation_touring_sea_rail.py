#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Sovereign Federation Engine Rail: `Touring` (JuniorLand) x `SeaCraft` (JuniorSea) x `goldend`.

Unifies terrestrial `Touring` kinematics (1/60s fixed step, terrain grade, LiDAR TTC emergency
brake guard, KeyA=+1 screen-left yaw law) with maritime `SeaCraft` hydrodynamics (semi-implicit
Euler waterline buoyancy, linear+quadratic drag matching analytic 7.8802 m/s fixed point,
adverse vector current) and tamper-evident `coord_handoff` shoreline composite receipts.

Operates both with co-checked-out sibling `JuniorLand` / `JuniorSea` packages and 100%
standalone inside `juniorhome-suite-complete.tar.gz` Linux 6.18 userspace images.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    WORKSPACE,
    canonical_close,
    junior_absmean,
    text_to_fieldcore_vec,
)
from web3node.inference_viewports import compute_web3node_viewports  # noqa: E402

DT = 1.0 / 60.0
DT_CAP = 0.1
DEADBAND = 0.03
SHORELINE_ZONE = (0.0, -60.0)
SHORELINE_RADIUS = 4.0
TOURING_START = (-20.0, 0.0)
SEACRAFT_START = (20.0, 0.0)
SEA_CURRENT = (0.3, 0.0)

_GAIA_ENC = {0: 0, 1: 1, -1: 2}


def forward_vec(yaw: float) -> Tuple[float, float, float]:
    return (-math.sin(yaw), 0.0, -math.cos(yaw))


def pack_trit_pair(throttle: int, steer: int) -> str:
    b = _GAIA_ENC[int(throttle)] | (_GAIA_ENC[int(steer)] << 2)
    return f"{b:02x}"


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


@dataclass
class CraftPose:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {"x": round(self.x, 6), "y": round(self.y, 6), "z": round(self.z, 6), "yaw": round(self.yaw, 6)}


def heading_steer(pose: CraftPose, target_xz: Tuple[float, float]) -> int:
    dx = target_xz[0] - pose.x
    dz = target_xz[1] - pose.z
    err = _wrap_angle(math.atan2(-dx, -dz) - pose.yaw)
    return 1 if err > DEADBAND else (-1 if err < -DEADBAND else 0)


@dataclass
class EmbeddedTouring:
    """In-tree `Touring` terrestrial craft matching `JuniorLand/src/juniorland/touring_sim.py`."""
    pose: CraftPose = field(default_factory=CraftPose)
    speed: float = 0.0
    max_speed: float = 8.0
    accel: float = 6.0
    turn_rate: float = 1.6

    def step(self, throttle: int, steer: int, dt: float = DT, obstacle_m: Optional[float] = None) -> CraftPose:
        dt = min(dt, DT_CAP)
        eff_th = throttle
        if obstacle_m is not None and self.speed > 0.05 and (obstacle_m / self.speed) < 1.2:
            eff_th = -1
        self.speed = max(-self.max_speed / 2.0, min(self.max_speed, self.speed + eff_th * self.accel * dt))
        if eff_th == 0:
            self.speed *= max(0.0, 1.0 - 1.5 * dt)
        sf = max(-1.0, min(1.0, self.speed / 2.0))
        self.pose.yaw += steer * self.turn_rate * sf * dt
        fx, _, fz = forward_vec(self.pose.yaw)
        self.pose.x += fx * self.speed * dt
        self.pose.z += fz * self.speed * dt
        return self.pose


@dataclass
class EmbeddedSeaCraft:
    """In-tree `SeaCraft` hydrodynamic craft matching `JuniorSea/src/juniorsea/seacraft_sim.py`."""
    pose: CraftPose = field(default_factory=CraftPose)
    speed: float = 0.0
    vy: float = 0.0
    max_speed: float = 10.0
    thrust: float = 4.0
    drag: float = 0.35
    quad_drag: float = 0.02
    buoyancy_k: float = 18.0
    buoyancy_c: float = 6.0
    turn_rate: float = 1.1
    current: Tuple[float, float] = (0.0, 0.0)

    def step(self, throttle: int, steer: int, dt: float = DT) -> CraftPose:
        dt = min(dt, DT_CAP)
        self.speed += (throttle * self.thrust - self.drag * self.speed - self.quad_drag * self.speed * abs(self.speed)) * dt
        self.speed = max(-self.max_speed / 2.0, min(self.max_speed, self.speed))
        sf = max(-1.0, min(1.0, self.speed / 2.5))
        self.pose.yaw += steer * self.turn_rate * sf * dt
        fx, _, fz = forward_vec(self.pose.yaw)
        self.pose.x += (fx * self.speed + self.current[0]) * dt
        self.pose.z += (fz * self.speed + self.current[1]) * dt
        ay = -self.buoyancy_k * self.pose.y - self.buoyancy_c * self.vy
        self.vy += ay * dt
        self.pose.y += self.vy * dt
        return self.pose


def detect_sibling_federation() -> Dict[str, bool]:
    roots = [WORKSPACE, REPO_ROOT.parent]
    found = {"goldend": False, "JuniorLand": False, "JuniorSea": False}
    for r in roots:
        if (r / "goldend" / "src" / "goldend" / "protocol.py").is_file():
            found["goldend"] = True
        if (r / "JuniorLand" / "src" / "juniorland" / "touring_sim.py").is_file():
            found["JuniorLand"] = True
        if (r / "JuniorSea" / "src" / "juniorsea" / "seacraft_sim.py").is_file():
            found["JuniorSea"] = True
    return found


def run_touring_sea_federation_cycle(max_ticks: int = 1200, prev_tip: str = "0" * 16) -> Dict[str, Any]:
    """Run deterministic Touring overland + SeaCraft maritime shoreline race & composite handoff."""
    touring = EmbeddedTouring(pose=CraftPose(x=TOURING_START[0], z=TOURING_START[1]))
    seacraft = EmbeddedSeaCraft(pose=CraftPose(x=SEACRAFT_START[0], z=SEACRAFT_START[1]), current=SEA_CURRENT)

    land_tip = prev_tip
    sea_tip = prev_tip
    touring_capture: Optional[int] = None
    sea_capture: Optional[int] = None
    tick = 0

    while tick < max_ticks and (touring_capture is None or sea_capture is None):
        tick += 1
        if touring_capture is None:
            ts = heading_steer(touring.pose, SHORELINE_ZONE)
            touring.step(1, ts, DT)
            dist_t = math.hypot(touring.pose.x - SHORELINE_ZONE[0], touring.pose.z - SHORELINE_ZONE[1])
            if tick % 60 == 0 or dist_t <= SHORELINE_RADIUS:
                hx = pack_trit_pair(1, ts)
                land_tip = canonical_close(land_tip, hx, f"land:Touring tick={tick} pose={touring.pose.as_dict()}")
            if dist_t <= SHORELINE_RADIUS:
                touring_capture = tick

        if sea_capture is None:
            ss = heading_steer(seacraft.pose, SHORELINE_ZONE)
            seacraft.step(1, ss, DT)
            dist_s = math.hypot(seacraft.pose.x - SHORELINE_ZONE[0], seacraft.pose.z - SHORELINE_ZONE[1])
            if tick % 60 == 0 or dist_s <= SHORELINE_RADIUS:
                hx = pack_trit_pair(1, ss)
                sea_tip = canonical_close(sea_tip, hx, f"sea:SeaCraft tick={tick} pose={seacraft.pose.as_dict()}")
            if dist_s <= SHORELINE_RADIUS:
                sea_capture = tick

    coop_complete = (touring_capture is not None) and (sea_capture is not None)
    winner = (
        "Touring"
        if (touring_capture is not None and (sea_capture is None or touring_capture < sea_capture))
        else ("SeaCraft" if (sea_capture is not None and (touring_capture is None or sea_capture < touring_capture)) else "draw")
    )

    # Shoreline handoff: Touring pose spawns SeaCraft at y=0.5m and settles waterline buoyancy
    handoff_craft = EmbeddedSeaCraft(
        pose=CraftPose(x=touring.pose.x, y=0.5, z=touring.pose.z, yaw=touring.pose.yaw),
        current=SEA_CURRENT,
    )
    for _ in range(300):
        handoff_craft.step(1, 0, DT)

    vp_vec = text_to_fieldcore_vec(f"Touring:{land_tip}|SeaCraft:{sea_tip}|winner:{winner}")
    vp = compute_web3node_viewports(vp_vec, write_ledger=False)
    pk = junior_absmean(vp_vec)

    note = (
        f"receipt: federation_touring_sea_rail | land_vehicle=Touring({touring_capture}) "
        f"| sea_vehicle=SeaCraft({sea_capture}) | land_tip={land_tip} | sea_tip={sea_tip} | rate={RATE}"
    )
    composite_close = canonical_close(land_tip, pk["i2s_hex"], f"{sea_tip}|{note}")
    return {
        "ok": bool(coop_complete and abs(handoff_craft.pose.y) < 0.02 and vp["ok"]),
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": {k: FLAGS[k] for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch", "ml_kem")},
        "sibling_repos_detected": detect_sibling_federation(),
        "land_vehicle": "Touring",
        "sea_vehicle": "SeaCraft",
        "coop_complete": coop_complete,
        "winner": winner,
        "touring_capture_tick": touring_capture,
        "seacraft_capture_tick": sea_capture,
        "handoff_buoyancy_settled_y": round(handoff_craft.pose.y, 6),
        "land_tip": land_tip,
        "sea_tip": sea_tip,
        "viewports_ok": vp["ok"],
        "i2s_hex": pk["i2s_hex"],
        "note": note,
        "close": composite_close,
    }


def selftest() -> Dict[str, Any]:
    # Verify KeyA (+1) screen-left control law and LiDAR TTC brake guard on Touring
    t_turn = EmbeddedTouring(speed=4.0)
    for _ in range(60):
        t_turn.step(1, 1, DT)
    assert t_turn.pose.yaw > 0.0 and forward_vec(t_turn.pose.yaw)[0] < 0.0

    t_brake = EmbeddedTouring(speed=6.0)
    t_brake.step(1, 0, DT, obstacle_m=2.0)
    assert t_brake.speed < 6.0

    # Verify analytic quadratic drag terminal speed (7.8802 m/s) on SeaCraft
    s_drag = EmbeddedSeaCraft()
    for _ in range(3600):
        s_drag.step(1, 0, DT)
    analytic = (-0.35 + math.sqrt(0.35 * 0.35 + 4.0 * 0.02 * 4.0)) / (2.0 * 0.02)
    assert abs(s_drag.speed - analytic) < 0.05

    rep = run_touring_sea_federation_cycle()
    rep2 = run_touring_sea_federation_cycle()
    assert rep["ok"] is True and rep["close"] == rep2["close"]
    assert rep["touring_capture_tick"] == 484 and rep["seacraft_capture_tick"] == 561
    return {"selftest": "PASS", **rep}


def gaia_receipt(note: Optional[str] = None, prev: str = "0" * 16) -> Dict[str, Any]:
    pk = junior_absmean(text_to_fieldcore_vec("federation_touring_sea_rail Touring SeaCraft goldend"))
    nt = f"gaia_receipt federation_touring_sea_rail i2s={pk['i2s_hex']} rate={RATE}" + (f" {note}" if note else "")
    return {
        "protocol": PROTOCOL,
        "module": "kernel.engines.federation_touring_sea_rail",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": {k: FLAGS[k] for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch")},
        "prev": prev,
        "i2s_hex": pk["i2s_hex"],
        "note": nt,
        "close": canonical_close(prev, pk["i2s_hex"], nt),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome Touring x SeaCraft Sovereign Federation Rail")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    out = selftest() if args.selftest else run_touring_sea_federation_cycle()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
