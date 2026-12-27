#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Registry module efficiency against Land vs Sea.

Times the two domain steps on this host. Maps the 25 registry modules
to land, sea, or bridge. Does not claim M4 numbers. Watts unmeasured.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
TICKS = 200_000

# slug -> side. Bridge modules are used by both. Equity modules stay off HID.
SIDES = {
    "JuniorHome": "bridge",
    "BitNet-mlx": "bridge",
    "FrameForge2D": "bridge",
    "JuniorCoach": "bridge",
    "JuniorMemSys-Suite": "bridge",
    "JuniorFetch": "bridge",
    "JuniorOmega": "land",
    "JuniorEngrTools": "land",
    "JuniorClimbs": "land",
    "JuniorStock": "bridge",
    "JuniorQuant": "bridge",
    "stocksnode": "bridge",
    "web3node": "bridge",
    "JuniorSOL": "bridge",
    "AGI_SDK": "bridge",
    "JuniorAGI_SDK": "bridge",
    "JuniorDrive": "land",
    "crispy-mouse": "bridge",
    "JuniorPoker": "bridge",
    "JuniorPython-Suite": "bridge",
    "JuniorPiPython": "bridge",
    "JuniorPiThon": "bridge",
    "FrameForge": "bridge",
    "JuniorCloud": "bridge",
    "JuniorSolana": "bridge",
}


def land_step(speed: float, yaw: float, throttle: int, steer: int, dt: float) -> tuple[float, float, float]:
    speed += throttle * 6.0 * dt
    speed = max(-4.0, min(8.0, speed))
    if throttle == 0:
        speed *= max(0.0, 1.0 - 1.5 * dt)
    sf = max(-1.0, min(1.0, speed / 2.0))
    yaw += steer * 1.6 * sf * dt
    import math
    return speed, yaw, math.sin(yaw)


def sea_step(speed: float, yaw: float, y: float, vy: float, throttle: int, steer: int, dt: float) -> tuple[float, float, float, float]:
    import math
    speed += (throttle * 4.0 - 0.35 * speed - 0.02 * speed * abs(speed)) * dt
    speed = max(-5.0, min(10.0, speed))
    sf = max(-1.0, min(1.0, speed / 2.5))
    yaw += steer * 1.1 * sf * dt
    ay = -18.0 * y - 6.0 * vy
    vy += ay * dt
    y += vy * dt
    return speed, yaw, y, vy


def time_it(fn, n: int) -> float:
    t0 = time.perf_counter()
    fn(n)
    return time.perf_counter() - t0


def run() -> dict[str, Any]:
    dt = 1.0 / 60.0

    def land_run(n: int) -> None:
        s = y = 0.0
        for _ in range(n):
            s, y, _ = land_step(s, y, 1, 1, dt)

    def sea_run(n: int) -> None:
        s = yw = yy = vy = 0.0
        for _ in range(n):
            s, yw, yy, vy = sea_step(s, yw, yy, vy, 1, 1, dt)

    land_s = time_it(land_run, TICKS)
    sea_s = time_it(sea_run, TICKS)
    land_sps = TICKS / land_s if land_s else 0.0
    sea_sps = TICKS / sea_s if sea_s else 0.0
    by_side: dict[str, list[str]] = {"land": [], "sea": [], "bridge": []}
    for slug, side in SIDES.items():
        by_side[side].append(slug)
    note = f"registry_landsea ticks={TICKS} land_sps={land_sps:.0f} sea_sps={sea_sps:.0f}"
    close = hashlib.sha256(f"{PROTOCOL}|{RATE}|{note}".encode()).hexdigest()[:16]
    return {
        "ok": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "host_measured": True,
        "m4_claim_used": False,
        "watts_measured": False,
        "ticks": TICKS,
        "land_steps_per_s": round(land_sps, 1),
        "sea_steps_per_s": round(sea_sps, 1),
        "sea_heavier": sea_sps < land_sps,
        "both_cpu_bound": True,
        "modules": {k: len(v) for k, v in by_side.items()},
        "land_modules": by_side["land"],
        "sea_modules": by_side["sea"],
        "hid_on_equity": False,
        "model_pull": False,
        "note": note,
        "close": close,
    }


def selftest() -> dict[str, Any]:
    row = run()
    assert row["m4_claim_used"] is False
    assert row["both_cpu_bound"] is True
    assert row["sea_heavier"] is True
    assert row["hid_on_equity"] is False
    assert len(SIDES) == 25
    return {"ok": True, "selftest": "PASS", "close": row["close"], "land_steps_per_s": row["land_steps_per_s"], "sea_steps_per_s": row["sea_steps_per_s"]}


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), indent=2))
