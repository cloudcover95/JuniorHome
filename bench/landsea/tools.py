#!/usr/bin/env python3
"""MCP-style tool surface for Land/Sea teams. In-process dispatch; a loopback
MCP server can wrap dispatch() unchanged. Every mutating tool emits a receipt.
"""
from __future__ import annotations
import json, math
from pathlib import Path

try:
    from .land_terrain import Terrain, JuniorLandTouringTerrain, fabrication_plan, run_course
    from .receipts import FLAGS, ReceiptChain, pack_trits
    from .sea_engine import koirig_parity as sea_koirig_parity, run_sea_mission
    from .tritpack_interconnect import run_interconnect
    from .sim import DT, JuniorLandTouring, Pose, SeaCraft
except ImportError:  # direct-script / tests insert this dir on sys.path
    from land_terrain import Terrain, JuniorLandTouringTerrain, fabrication_plan, run_course
    from receipts import FLAGS, ReceiptChain, pack_trits
    from sea_engine import koirig_parity as sea_koirig_parity, run_sea_mission
    from tritpack_interconnect import run_interconnect
    from sim import DT, JuniorLandTouring, Pose, SeaCraft

_TERRAIN_INPUT = {"amplitude": {"type": "number", "minimum": 0, "maximum": 3, "default": 1.2},
                  "wavelength": {"type": "number", "minimum": 10, "maximum": 200, "default": 40}}

TOOL_SCHEMA = [
    {"name": "land_move", "team": "land", "description": "Step rover N fixed ticks",
     "input": {"throttle": {"type": "integer", "enum": [-1, 0, 1]},
               "steer": {"type": "integer", "enum": [-1, 0, 1], "note": "+1=A=left"},
               "ticks": {"type": "integer", "minimum": 1, "maximum": 3600}}},
    {"name": "land_get_pose", "team": "land", "input": {}},
    {"name": "land_terrain_sensors", "team": "land",
     "description": "Read-only terrain sensors at current rover pose (amp0=flat)",
     "input": dict(_TERRAIN_INPUT)},
    {"name": "land_terrain_course", "team": "land",
     "description": "Deterministic terrain course, same start/zone/score as versus land lane; receipt binds course tip",
     "input": dict(_TERRAIN_INPUT)},
    {"name": "land_fabrication_plan", "team": "land",
     "description": "Dry-run terrain-tile fabrication plan, hash-sealed, no machine output; receipt binds gcode sha256",
     "input": {**_TERRAIN_INPUT,
               "size_m": {"type": "number", "minimum": 1, "maximum": 100, "default": 20},
               "grid": {"type": "integer", "minimum": 2, "maximum": 101, "default": 21},
               "layer_mm": {"type": "number", "minimum": 0.05, "maximum": 1, "default": 0.2},
               "scale": {"type": "number", "minimum": 0.001, "maximum": 0.1, "default": 0.01}}},
    {"name": "sea_throttle", "team": "sea", "description": "Step craft N fixed ticks",
     "input": {"throttle": {"type": "integer", "enum": [-1, 0, 1]},
               "steer": {"type": "integer", "enum": [-1, 0, 1], "note": "+1=A=left"},
               "ticks": {"type": "integer", "minimum": 1, "maximum": 3600}}},
    {"name": "sea_get_hydro_state", "team": "sea", "input": {}},
    {"name": "sea_mission", "team": "sea",
     "description": "Deterministic sea capture mission vs baseline 561/427.9377, optional displacement disturbance; receipt binds mission tip",
     "input": {"disturb_tick": {"type": ["integer", "null"], "minimum": 1, "maximum": 3600, "default": None},
               "disturb_y": {"type": "number", "minimum": -3, "maximum": 3, "default": 0},
               "disturb_vy": {"type": "number", "minimum": -6, "maximum": 6, "default": 0}}},
    {"name": "sea_koirig_parity", "team": "sea",
     "description": "Step-for-step SeaCraft vs goldend KoiRig sea parity (drag/buoyancy/current, mixed trit script); read-only",
     "input": {}},
    {"name": "coord_handoff", "team": "coordinator",
     "description": "Shoreline handoff land->sea with composite receipt", "input": {}},
    {"name": "coord_receipts", "team": "coordinator", "input": {}},
    {"name": "coord_tritpack_interconnect", "team": "coordinator",
     "description": "Same trit script drives JuniorLand Touring + SeaCraft 600 ticks; sampled state junior_absmean -> gaia I2_S/MS + base243/BITCOS layout, receipt-chained Flagstaff 6/6; desktop /api/mce/land-sea/tritpack",
     "input": {}},
]


class LandSeaTools:
    """Non-overlapping surfaces: land owns rover + terrain/sensors/fabrication
    dry-run, sea owns craft, coordinator owns handoff + composite receipts."""

    def __init__(self):
        self.rover = JuniorLandTouring()
        self.craft = SeaCraft()
        self.land_receipts = ReceiptChain("land")
        self.sea_receipts = ReceiptChain("sea")
        self.coord_receipts = ReceiptChain("coordinator")

    def dispatch(self, name: str, args: dict | None = None) -> dict:
        args = args or {}
        handler = getattr(self, "tool_" + name.replace(".", "_"), None)  # dotted = legacy alias
        if handler is None:
            raise ValueError(f"unknown tool {name}")
        return handler(**args)

    @staticmethod
    def _check(throttle: int, steer: int, ticks: int) -> None:
        if throttle not in (-1, 0, 1) or steer not in (-1, 0, 1):
            raise ValueError("throttle/steer must be trit -1/0/+1")
        if not 1 <= ticks <= 3600:
            raise ValueError("ticks 1..3600")

    def tool_land_move(self, throttle: int = 0, steer: int = 0, ticks: int = 60) -> dict:
        self._check(throttle, steer, ticks)
        for _ in range(ticks):
            self.rover.step(throttle, steer, DT)
        data = {"throttle": throttle, "steer": steer, "pose": self.rover.pose.as_dict(), "speed": round(self.rover.speed, 6),
                "trit_hex": pack_trits([throttle, steer])}
        r = self.land_receipts.emit("land_move", data)
        return {**data, "receipt": r["hash"]}

    def tool_land_get_pose(self) -> dict:
        return {"pose": self.rover.pose.as_dict(), "speed": round(self.rover.speed, 6)}

    @staticmethod
    def _num(name: str, v, lo: float, hi: float) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"{name} {lo}..{hi}")
        return float(v)

    @classmethod
    def _terrain(cls, amplitude, wavelength) -> Terrain:
        return Terrain(amplitude=cls._num("amplitude", amplitude, 0, 3),
                       wavelength=cls._num("wavelength", wavelength, 10, 200))

    def tool_land_terrain_sensors(self, amplitude: float = 1.2, wavelength: float = 40.0) -> dict:
        t = self._terrain(amplitude, wavelength); p = self.rover.pose
        r = JuniorLandTouringTerrain(terrain=t, pose=Pose(x=p.x, y=t.height(p.x, p.z), z=p.z, yaw=p.yaw),
                         speed=self.rover.speed)
        return {"terrain": {"amplitude": t.amplitude, "wavelength": t.wavelength},
                "sensors": r.sensors(), "flags": dict(FLAGS), "bind": "127.0.0.1"}

    def tool_land_terrain_course(self, amplitude: float = 1.2, wavelength: float = 40.0) -> dict:
        t = self._terrain(amplitude, wavelength); course = run_course(t)
        data = {"terrain": {"amplitude": t.amplitude, "wavelength": t.wavelength},
                "capture_tick": course["capture_tick"], "score": course["score"],
                "course_tip": course["tip"], "course_verify": course["verify"]}
        r = self.land_receipts.emit("land_terrain_course", data)
        return {**data, "course": course, "flags": dict(FLAGS), "bind": "127.0.0.1",
                "receipt": r["hash"]}

    def tool_land_fabrication_plan(self, amplitude: float = 1.2, wavelength: float = 40.0,
                                   size_m: float = 20.0, grid: int = 21,
                                   layer_mm: float = 0.2, scale: float = 0.01) -> dict:
        t = self._terrain(amplitude, wavelength)
        if isinstance(grid, bool) or not isinstance(grid, int) or not 2 <= grid <= 101:
            raise ValueError("grid 2..101")
        plan = fabrication_plan(t, size_m=self._num("size_m", size_m, 1, 100), grid=grid,
                                layer_mm=self._num("layer_mm", layer_mm, 0.05, 1),
                                scale=self._num("scale", scale, 0.001, 0.1))
        r = self.land_receipts.emit("land_fabrication_plan",
                                    {"gcode_sha256": plan["gcode_sha256"], "layers": plan["layers"],
                                     "dry_run": True})
        return {**plan, "receipt": r["hash"]}

    def tool_sea_throttle(self, throttle: int = 0, steer: int = 0, ticks: int = 60) -> dict:
        self._check(throttle, steer, ticks)
        for _ in range(ticks):
            self.craft.step(throttle, steer, DT)
        data = {"throttle": throttle, "steer": steer, **self.craft.hydro_state(), "trit_hex": pack_trits([throttle, steer])}
        r = self.sea_receipts.emit("sea_throttle", data)
        return {**data, "receipt": r["hash"]}

    def tool_sea_get_hydro_state(self) -> dict:
        return self.craft.hydro_state()

    def tool_sea_mission(self, disturb_tick=None, disturb_y: float = 0.0,
                         disturb_vy: float = 0.0) -> dict:
        if disturb_tick is not None and (isinstance(disturb_tick, bool)
                or not isinstance(disturb_tick, int)
                or not 1 <= disturb_tick <= 3600):
            raise ValueError("disturb_tick 1..3600 or null")
        mission = run_sea_mission(
            disturb_tick=disturb_tick,
            disturb_y=self._num("disturb_y", disturb_y, -3, 3),
            disturb_vy=self._num("disturb_vy", disturb_vy, -6, 6))
        r = self.sea_receipts.emit("sea_mission", {
            "capture_tick": mission["capture_tick"], "score": mission["score"],
            "mission_tip": mission["receipts"]["tip"],
            "disturb_tick": disturb_tick})
        return {**mission, "receipt": r["hash"]}

    def tool_sea_koirig_parity(self) -> dict:
        return {**sea_koirig_parity(), "flags": dict(FLAGS),
                "bind": "127.0.0.1"}

    def tool_coord_handoff(self) -> dict:
        """Land pose becomes sea spawn at shoreline; composite receipt binds
        both team tips so either chain tampering breaks the handoff proof."""
        self.craft.pose.x = self.rover.pose.x
        self.craft.pose.z = self.rover.pose.z
        self.craft.pose.yaw = self.rover.pose.yaw
        self.craft.pose.y = 0.5  # dropped at waterline, buoyancy settles it
        data = {"from_pose": self.rover.pose.as_dict(),
                "to_pose": self.craft.pose.as_dict(),
                "land_tip": self.land_receipts.tip,
                "sea_tip": self.sea_receipts.tip}
        r = self.coord_receipts.emit("coord_handoff", data)
        return {**data, "receipt": r["hash"]}

    def tool_coord_tritpack_interconnect(self) -> dict:
        return run_interconnect(prev=self.coord_receipts.tip)

    def tool_coord_receipts(self) -> dict:
        return {"land": {"n": len(self.land_receipts.entries), "tip": self.land_receipts.tip,
                         "verify": self.land_receipts.verify()},
                "sea": {"n": len(self.sea_receipts.entries), "tip": self.sea_receipts.tip,
                        "verify": self.sea_receipts.verify()},
                "coordinator": {"n": len(self.coord_receipts.entries),
                                "tip": self.coord_receipts.tip,
                                "verify": self.coord_receipts.verify()}}


if __name__ == "__main__":
    print(json.dumps({"tools": TOOL_SCHEMA}, indent=1))
