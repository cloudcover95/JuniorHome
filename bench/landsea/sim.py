#!/usr/bin/env python3
"""Land & Sea deterministic fixed-timestep sims.

Basis (controls skill, mandatory): yaw=0 faces world -Z, +yaw is CCW about +Y,
forward = (-sin(yaw), 0, -cos(yaw)). Chase cam behind the craft looking along
forward: screen-left is -X at yaw=0. KeyA -> steer +1 -> yaw increases ->
forward.x goes negative -> nose turns screen-left. KeyD is the mirror.
Vehicle A/D is yaw rate, never strafe. Auth/db off, no network, stdlib only.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

DT = 1.0 / 60.0
DT_CAP = 0.1


def forward(yaw: float) -> tuple[float, float, float]:
    return (-math.sin(yaw), 0.0, -math.cos(yaw))


def steer_from_keys(a: bool, d: bool) -> int:
    """Trit steer: A=+1 (left), D=-1 (right), both/neither=0."""
    return (1 if a else 0) - (1 if d else 0)


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0

    def as_dict(self) -> dict:
        return {"x": round(self.x, 6), "y": round(self.y, 6),
                "z": round(self.z, 6), "yaw": round(self.yaw, 6)}


@dataclass
class JuniorLandTouring:
    pose: Pose = field(default_factory=Pose)
    speed: float = 0.0          # m/s along forward
    max_speed: float = 8.0
    accel: float = 6.0
    turn_rate: float = 1.6      # rad/s at full steer, scaled by speed factor
    step_count: int = 0

    def step(self, throttle: int, steer: int, dt: float = DT) -> Pose:
        assert throttle in (-1, 0, 1) and steer in (-1, 0, 1), "trit inputs only"
        dt = min(dt, DT_CAP)
        self.speed += throttle * self.accel * dt
        self.speed = max(-self.max_speed / 2, min(self.max_speed, self.speed))
        if throttle == 0:  # rolling friction, deterministic
            self.speed *= max(0.0, 1.0 - 1.5 * dt)
        speed_factor = max(-1.0, min(1.0, self.speed / 2.0))
        self.pose.yaw += steer * self.turn_rate * speed_factor * dt
        fx, _, fz = forward(self.pose.yaw)
        self.pose.x += fx * self.speed * dt
        self.pose.z += fz * self.speed * dt
        self.step_count += 1
        return self.pose


LandRover = JuniorLandTouring  # compat alias (renamed 2026-12-26)


@dataclass
class SeaCraft:
    pose: Pose = field(default_factory=Pose)   # y = height above waterline
    speed: float = 0.0
    vy: float = 0.0
    max_speed: float = 10.0
    thrust: float = 4.0
    drag: float = 0.35          # linear+quadratic water resistance
    buoyancy_k: float = 18.0    # spring to waterline y=0
    buoyancy_c: float = 6.0     # damping
    turn_rate: float = 1.1
    current: tuple[float, float] = (0.0, 0.0)  # external velocity field (x,z) m/s
    step_count: int = 0

    def step(self, throttle: int, steer: int, dt: float = DT) -> Pose:
        assert throttle in (-1, 0, 1) and steer in (-1, 0, 1), "trit inputs only"
        dt = min(dt, DT_CAP)
        self.speed += (throttle * self.thrust
                       - self.drag * self.speed
                       - 0.02 * self.speed * abs(self.speed)) * dt
        self.speed = max(-self.max_speed / 2, min(self.max_speed, self.speed))
        # Signed speed factor: rudder authority follows flow direction, so in
        # reverse A still yaws the nose screen-left relative to travel.
        speed_factor = max(-1.0, min(1.0, self.speed / 2.5))
        self.pose.yaw += steer * self.turn_rate * speed_factor * dt
        fx, _, fz = forward(self.pose.yaw)
        self.pose.x += (fx * self.speed + self.current[0]) * dt
        self.pose.z += (fz * self.speed + self.current[1]) * dt
        # Buoyancy: damped spring to waterline, semi-implicit Euler.
        ay = -self.buoyancy_k * self.pose.y - self.buoyancy_c * self.vy
        self.vy += ay * dt
        self.pose.y += self.vy * dt
        self.step_count += 1
        return self.pose

    def hydro_state(self) -> dict:
        return {"pose": self.pose.as_dict(), "speed": round(self.speed, 6),
                "vy": round(self.vy, 6), "current": list(self.current),
                "buoyancy_offset": round(self.pose.y, 6)}


class FixedLoop:
    """Accumulator loop: physics at 1/60, frame delta capped at 0.1."""

    def __init__(self, craft):
        self.craft = craft
        self.acc = 0.0

    def advance(self, frame_dt: float, throttle: int, steer: int) -> int:
        self.acc += min(frame_dt, DT_CAP)
        steps = 0
        while self.acc >= DT:
            self.craft.step(throttle, steer, DT)
            self.acc -= DT
            steps += 1
        return steps
