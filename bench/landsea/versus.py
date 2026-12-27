#!/usr/bin/env python3
"""Land vs Sea versus/co-op match: deterministic shoreline capture race.

Mirrored starts, shared capture zone, fixed timestep 1/60, trit inputs from
heading-error controllers (steer +1 = A = left, per controls law). Land rover
races overland, sea craft races through water with buoyancy/drag/current.
First into the zone wins the versus point; both finishing inside the tick cap
is the co-op completion. Scoring is transparent arithmetic, receipts are
Goldend goldend-osai-omega/1 only (rate 0.05, Flagstaff 6 votes,
close=sha256(prev||pack||note)[:16]), coordinator composite binds both team
tips. Flags false, auth/db off, no network, stdlib only.
Registry-adjacent names: flow landsea_trit_automation,
workflow osai-landsea-handoff, server juniormce_landsea,
pieces piece:land-nav / piece:sea-pilot / piece:coord-handoff.
"""
from __future__ import annotations
import argparse
import json
import math

try:
    from .receipts import ReceiptChain, pack_trits
    from .sim import DT, JuniorLandTouring, Pose, SeaCraft
except ImportError:
    from receipts import ReceiptChain, pack_trits
    from sim import DT, JuniorLandTouring, Pose, SeaCraft

ZONE = (0.0, -60.0)          # shoreline capture zone centre (x, z)
ZONE_RADIUS = 4.0
LAND_START = (-20.0, 0.0)    # mirrored starts, equal distance to zone
SEA_START = (20.0, 0.0)
SEA_CURRENT = (0.3, 0.0)     # adverse cross-current for the sea lane
MAX_TICKS = 3600
SEGMENT_TICKS = 60           # receipt every simulated second per team
DEADBAND = 0.03              # rad heading-error deadband


def _wrap(angle: float) -> float:
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def heading_steer(pose: Pose, target: tuple[float, float]) -> int:
    """Trit steer toward target. forward=(-sin yaw,-cos yaw), so desired
    yaw = atan2(-dx,-dz); positive error needs yaw up = A = left = +1."""
    dx, dz = target[0] - pose.x, target[1] - pose.z
    error = _wrap(math.atan2(-dx, -dz) - pose.yaw)
    if error > DEADBAND:
        return 1
    if error < -DEADBAND:
        return -1
    return 0


def _cross_track(pose: Pose, start: tuple[float, float],
                 zone: tuple[float, float] = ZONE) -> float:
    """Perpendicular distance from the start->zone racing line."""
    ax, az = zone[0] - start[0], zone[1] - start[1]
    norm = math.hypot(ax, az)
    return abs((pose.x - start[0]) * az - (pose.z - start[1]) * ax) / norm


def _in_zone(pose: Pose, zone: tuple[float, float] = ZONE,
             radius: float = ZONE_RADIUS) -> bool:
    return math.hypot(pose.x - zone[0], pose.z - zone[1]) <= radius


class VersusMatch:
    def __init__(self, max_ticks: int = MAX_TICKS, zone=ZONE,
                 zone_radius: float = ZONE_RADIUS, land_start=LAND_START,
                 sea_start=SEA_START, sea_current=SEA_CURRENT):
        self.max_ticks = max_ticks
        self.zone, self.zone_radius = tuple(zone), zone_radius
        self.land_start, self.sea_start = tuple(land_start), tuple(sea_start)
        self.sea_current = tuple(sea_current)
        self.rover = JuniorLandTouring(pose=Pose(x=land_start[0], z=land_start[1]))
        self.craft = SeaCraft(pose=Pose(x=sea_start[0], z=sea_start[1]),
                              current=self.sea_current)
        self.land_receipts = ReceiptChain("land")
        self.sea_receipts = ReceiptChain("sea")
        self.coord_receipts = ReceiptChain("coordinator")
        self.result: dict | None = None

    def _segment(self, chain: ReceiptChain, action: str, craft,
                 throttle: int, steer: int, tick: int) -> None:
        data = {"throttle": throttle, "steer": steer, "tick": tick,
                "pose": craft.pose.as_dict(), "speed": round(craft.speed, 6),
                "trit_hex": pack_trits([throttle, steer])}
        chain.emit(action, data)

    def run(self) -> dict:
        teams = {
            "land": {"craft": self.rover, "chain": self.land_receipts,
                     "action": "land_move", "start": self.land_start,
                     "capture_tick": None, "cross": []},
            "sea": {"craft": self.craft, "chain": self.sea_receipts,
                    "action": "sea_throttle", "start": self.sea_start,
                    "capture_tick": None, "cross": []},
        }
        tick = 0
        while tick < self.max_ticks and any(
                t["capture_tick"] is None for t in teams.values()):
            tick += 1
            for team in teams.values():
                if team["capture_tick"] is not None:
                    continue
                craft = team["craft"]
                steer = heading_steer(craft.pose, self.zone)
                craft.step(1, steer, DT)
                team["cross"].append(_cross_track(craft.pose, team["start"], self.zone))
                if tick % SEGMENT_TICKS == 0:
                    self._segment(team["chain"], team["action"], craft,
                                  1, steer, tick)
                if _in_zone(craft.pose, self.zone, self.zone_radius):
                    team["capture_tick"] = tick
                    self._segment(team["chain"], team["action"] + "_capture",
                                  craft, 1, steer, tick)
        scores = {}
        for name, team in teams.items():
            cross = team["cross"] or [0.0]
            mean_cross = sum(cross) / len(cross)
            capture = team["capture_tick"]
            # Transparent score: finish fast, stay on line. No finish = 0 base.
            score = (max(0.0, 1000.0 - capture - 10.0 * mean_cross)
                     if capture is not None else 0.0)
            scores[name] = {
                "capture_tick": capture,
                "time_s": round(capture * DT, 4) if capture else None,
                "final_pose": team["craft"].pose.as_dict(),
                "final_speed": round(team["craft"].speed, 6),
                "mean_cross_track": round(mean_cross, 6),
                "max_cross_track": round(max(cross), 6),
                "receipts": len(team["chain"].entries),
                "tip": team["chain"].tip,
                "score": round(score, 4),
            }
        land_tick, sea_tick = (scores["land"]["capture_tick"],
                               scores["sea"]["capture_tick"])
        if land_tick is not None and (sea_tick is None or land_tick < sea_tick):
            winner = "land"
        elif sea_tick is not None and (land_tick is None or sea_tick < land_tick):
            winner = "sea"
        else:
            winner = "draw"
        composite = self.coord_receipts.emit("coord_versus_result", {
            "winner": winner, "ticks": tick,
            "land_tip": self.land_receipts.tip,
            "sea_tip": self.sea_receipts.tip,
            "land_score": scores["land"]["score"],
            "sea_score": scores["sea"]["score"],
            "coop_complete": land_tick is not None and sea_tick is not None,
        })
        self.result = {
            "ok": land_tick is not None and sea_tick is not None,
            "winner": winner,
            "ticks": tick,
            "zone": {"centre": list(self.zone), "radius": self.zone_radius},
            "land": scores["land"],
            "sea": scores["sea"],
            "coop_complete": land_tick is not None and sea_tick is not None,
            "receipts": {
                "land": {"n": len(self.land_receipts.entries),
                         "tip": self.land_receipts.tip,
                         "verify": self.land_receipts.verify()},
                "sea": {"n": len(self.sea_receipts.entries),
                        "tip": self.sea_receipts.tip,
                        "verify": self.sea_receipts.verify()},
                "coordinator": {"n": len(self.coord_receipts.entries),
                                "tip": self.coord_receipts.tip,
                                "verify": self.coord_receipts.verify()},
            },
            "chain_tip": composite["close"],
            "flags": {"mint": False, "socket": False, "fetch": False,
                      "model_pull": False, "ue5_launch": False,
                      "auth": False, "db": False, "bind": "127.0.0.1"},
        }
        return self.result


def run_match(max_ticks: int = MAX_TICKS) -> dict:
    return VersusMatch(max_ticks=max_ticks).run()


def selftest() -> dict:
    result = run_match()
    again = run_match()
    result = {**result, "deterministic": result == again}
    result["ok"] = bool(result["ok"] and result["deterministic"]
                        and all(v["verify"]
                                for v in result["receipts"].values()))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-ticks", type=int, default=MAX_TICKS)
    args = ap.parse_args()
    result = selftest() if args.selftest else run_match(args.max_ticks)
    print(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
