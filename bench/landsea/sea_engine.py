#!/usr/bin/env python3
"""JuniorSea engine slice: hydro sampler + displacement recovery over SeaCraft.

Additive only -- sim.py/versus.py untouched, so the versus baseline stays
sea capture_tick=561, score=427.9377 (current (0.3,0), zone (0,-60) r=4,
start (20,0)). Undisturbed mission here must reproduce it exactly: same
heading_steer controller, throttle +1, dt=1/60, A=+1=left.

Sampler: every 30 ticks records speed/y/vy, analytic drag accel
-(0.35v+0.02v|v|), buoyancy accel -18y-6vy (k=18, c=6, zeta=0.7071,
wn=4.2426 rad/s), current, distance to zone. A sample is valid only while
|y|<=0.35 and |vy|<=1.2 (sampler not awash/displaced).

Recovery: |y|>0.35 or |vy|>1.2 enters recover (throttle trit 0, steer still
heading trit); settled when |y|<0.05 and |vy|<0.15 for 12 consecutive ticks.
Honest limit: in this model buoyancy is decoupled from throttle, so recovery
buys no faster settling -- it caps speed/steer authority while displaced and
withholds valid samples; its cost is measured in capture ticks vs baseline.

Receipts: Goldend goldend-osai-omega/1 ReceiptChain("sea"), segment every
60 ticks + recovery/sample/capture events, Flagstaff 6 votes, rate 0.05,
bind 127.0.0.1, flags false. No socket/fetch/mint/db/auth, stdlib only.
Koirig parity measured: goldend/koirig.py sea drag fixed 2026-12-26 to
exact SeaCraft law (thrust 4 - 0.35v - 0.02v|v|, sf /2.5, buoyancy/current);
speed divergence at 600t now 0.0 (was 2.123548).
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path

try:
    from .receipts import FLAGS, PROTOCOL_ID, ReceiptChain, pack_trits
    from .sim import DT, DT_CAP, Pose, SeaCraft, forward, steer_from_keys
    from .versus import SEA_CURRENT, SEA_START, ZONE, ZONE_RADIUS, heading_steer
except ImportError:
    from receipts import FLAGS, PROTOCOL_ID, ReceiptChain, pack_trits
    from sim import DT, DT_CAP, Pose, SeaCraft, forward, steer_from_keys
    from versus import SEA_CURRENT, SEA_START, ZONE, ZONE_RADIUS, heading_steer

BASELINE = {"capture_tick": 561, "score": 427.9377}
SAMPLE_EVERY = 30
SEGMENT_TICKS = 60
MAX_TICKS = 3600
Y_TRIP, VY_TRIP = 0.35, 1.2          # recovery / sample-validity trip
Y_SETTLED, VY_SETTLED, SETTLE_TICKS = 0.05, 0.15, 12


def drag_accel(craft: SeaCraft) -> float:
    return -(craft.drag * craft.speed + 0.02 * craft.speed * abs(craft.speed))


def buoyancy_accel(craft: SeaCraft) -> float:
    return -craft.buoyancy_k * craft.pose.y - craft.buoyancy_c * craft.vy


def terminal_speed(craft: SeaCraft | None = None) -> float:
    """Analytic root of thrust = 0.35v + 0.02v^2 (full throttle)."""
    c = craft or SeaCraft()
    return (-c.drag + math.sqrt(c.drag ** 2 + 4 * 0.02 * c.thrust)) / (2 * 0.02)


def _cross_track(pose: Pose) -> float:
    ax, az = ZONE[0] - SEA_START[0], ZONE[1] - SEA_START[1]
    return abs((pose.x - SEA_START[0]) * az
               - (pose.z - SEA_START[1]) * ax) / math.hypot(ax, az)


class HydroSampler:
    def __init__(self, every: int = SAMPLE_EVERY):
        self.every = every
        self.samples: list[dict] = []

    def maybe_sample(self, tick: int, craft: SeaCraft) -> dict | None:
        if tick % self.every:
            return None
        s = {"tick": tick, "speed": round(craft.speed, 6),
             "y": round(craft.pose.y, 6), "vy": round(craft.vy, 6),
             "drag_accel": round(drag_accel(craft), 6),
             "buoyancy_accel": round(buoyancy_accel(craft), 6),
             "current": list(craft.current),
             "dist_zone": round(math.hypot(craft.pose.x - ZONE[0],
                                           craft.pose.z - ZONE[1]), 6),
             "valid": abs(craft.pose.y) <= Y_TRIP and abs(craft.vy) <= VY_TRIP}
        self.samples.append(s)
        return s

    def summary(self) -> dict:
        n = len(self.samples)
        valid = sum(s["valid"] for s in self.samples)
        return {"n": n, "valid": valid, "invalid": n - valid,
                "max_abs_y": round(max((abs(s["y"]) for s in self.samples),
                                       default=0.0), 6),
                "max_abs_vy": round(max((abs(s["vy"]) for s in self.samples),
                                        default=0.0), 6),
                "mean_speed": round(sum(s["speed"] for s in self.samples)
                                    / n, 6) if n else 0.0}


class Recovery:
    """Deterministic cruise/recover state machine (trit throttle out)."""

    def __init__(self):
        self.state = "cruise"
        self.events: list[dict] = []
        self._settled = 0
        self._since: int | None = None

    def throttle(self, tick: int, craft: SeaCraft) -> int:
        displaced = abs(craft.pose.y) > Y_TRIP or abs(craft.vy) > VY_TRIP
        if self.state == "cruise" and displaced:
            self.state, self._since, self._settled = "recover", tick, 0
            self.events.append({"event": "recover_start", "tick": tick,
                                "y": round(craft.pose.y, 6),
                                "vy": round(craft.vy, 6)})
        elif self.state == "recover":
            if abs(craft.pose.y) < Y_SETTLED and abs(craft.vy) < VY_SETTLED:
                self._settled += 1
                if self._settled >= SETTLE_TICKS:
                    self.state = "cruise"
                    self.events.append(
                        {"event": "recover_settled", "tick": tick,
                         "duration_ticks": tick - (self._since or tick)})
                    self._since = None
            else:
                self._settled = 0
        return 0 if self.state == "recover" else 1


def run_sea_mission(disturb_tick: int | None = None, disturb_y: float = 0.0,
                    disturb_vy: float = 0.0,
                    max_ticks: int = MAX_TICKS) -> dict:
    craft = SeaCraft(pose=Pose(x=SEA_START[0], z=SEA_START[1]),
                     current=SEA_CURRENT)
    sampler, recovery, chain = HydroSampler(), Recovery(), ReceiptChain("sea")
    cross: list[float] = []
    capture = None
    tick = 0
    while tick < max_ticks and capture is None:
        tick += 1
        if disturb_tick is not None and tick == disturb_tick:
            craft.pose.y += disturb_y
            craft.vy += disturb_vy
        throttle = recovery.throttle(tick, craft)
        steer = heading_steer(craft.pose, ZONE)
        craft.step(throttle, steer, DT)
        sampler.maybe_sample(tick, craft)
        cross.append(_cross_track(craft.pose))
        if tick % SEGMENT_TICKS == 0:
            chain.emit("sea_throttle", {
                "throttle": throttle, "steer": steer, "tick": tick,
                "pose": craft.pose.as_dict(),
                "speed": round(craft.speed, 6),
                "state": recovery.state,
                "trit_hex": pack_trits([throttle, steer])})
        if math.hypot(craft.pose.x - ZONE[0],
                      craft.pose.z - ZONE[1]) <= ZONE_RADIUS:
            capture = tick
    mean_cross = sum(cross) / len(cross) if cross else 0.0
    score = (max(0.0, 1000.0 - capture - 10.0 * mean_cross)
             if capture is not None else 0.0)
    chain.emit("sea_sample_summary", {
        "throttle": 0, "steer": 0, "capture_tick": capture,
        **sampler.summary(), "trit_hex": pack_trits([0, 0])})
    chain.emit("sea_capture", {
        "throttle": 1, "steer": 0, "capture_tick": capture,
        "score": round(score, 4), "recovery_events": len(recovery.events),
        "trit_hex": pack_trits([1, 0])})
    return {
        "ok": capture is not None,
        "capture_tick": capture,
        "time_s": round(capture * DT, 4) if capture else None,
        "score": round(score, 4),
        "baseline": dict(BASELINE),
        "delta_ticks_vs_baseline": (capture - BASELINE["capture_tick"]
                                    if capture else None),
        "delta_score_vs_baseline": round(score - BASELINE["score"], 4),
        "mean_cross_track": round(mean_cross, 6),
        "max_cross_track": round(max(cross), 6) if cross else 0.0,
        "final_pose": craft.pose.as_dict(),
        "final_speed": round(craft.speed, 6),
        "terminal_speed_analytic": round(terminal_speed(), 6),
        "sampler": sampler.summary(),
        "recovery": {"events": recovery.events,
                     "final_state": recovery.state},
        "receipts": {"n": len(chain.entries), "tip": chain.tip,
                     "verify": chain.verify()},
        "protocol": PROTOCOL_ID, "rate": 0.05, "bind": "127.0.0.1",
        "flags": dict(FLAGS), "dt": DT, "dt_cap": DT_CAP,
    }


def koirig_parity(ticks: int = 600) -> dict:
    """Measure goldend/koirig.py sea parity; never import-fail the slice."""
    goldend_root = Path(__file__).resolve().parents[2] / "goldend"
    if str(goldend_root) not in sys.path:
        sys.path.insert(0, str(goldend_root))
    try:
        from goldend.koirig import DT as K_DT, DT_CAP as K_CAP, Craft, steer_trit
    except Exception as exc:  # parity unmeasured, reported not hidden
        return {"measured": False, "error": type(exc).__name__}
    sea, koi = SeaCraft(), Craft("sea")
    for _ in range(ticks):  # straight full throttle: drag terminal approach
        sea.step(1, 0, DT)
        koi.step(0, 1, DT)   # koirig arg order is (steer, throttle)
    # Step-for-step mixed trit script: reverse/coast/steer both ways,
    # adverse current, displaced buoyancy (y=0.8, vy=2.5), start speed -1.
    m_sea = SeaCraft(pose=Pose(x=20.0, y=0.8), current=(0.3, -0.1))
    m_sea.vy, m_sea.speed = 2.5, -1.0
    m_koi = Craft("sea", x=20.0, current=(0.3, -0.1))
    m_koi.y, m_koi.vy, m_koi.speed = 0.8, 2.5, -1.0
    script = ([(1, 1)] * 90 + [(0, 1)] * 60 + [(-1, -1)] * 60
              + [(1, -1)] * 90 + [(0, 0)] * 60 + [(-1, 1)] * 30)
    max_dev = 0.0  # (throttle, steer) pairs, all trit
    for throttle, steer in script:
        m_sea.step(throttle, steer, DT)
        m_koi.step(steer, throttle, DT)
        max_dev = max(max_dev, abs(m_sea.pose.x - m_koi.x),
                      abs(m_sea.pose.y - m_koi.y),
                      abs(m_sea.pose.z - m_koi.z),
                      abs(m_sea.pose.yaw - m_koi.yaw),
                      abs(m_sea.speed - m_koi.speed),
                      abs(m_sea.vy - m_koi.vy))
    a = Craft("sea"); a.speed = 4.0
    for _ in range(60):
        a.step(steer_trit("KeyA"), 1, DT)
    return {
        "measured": True, "ticks": ticks,
        "dt_equal": K_DT == DT, "dt_cap_equal": K_CAP == DT_CAP,
        "turn_equal": koi.turn == SeaCraft().turn_rate,
        "max_speed_equal": koi.max_speed == SeaCraft().max_speed,
        "steer_A": steer_trit("KeyA"), "steer_D": steer_trit("KeyD"),
        "steer_matches_sim": (steer_trit("KeyA") == steer_from_keys(True, False)
                              and steer_trit("KeyD")
                              == steer_from_keys(False, True)),
        "koirig_A_yaw_60t": round(a.yaw, 6),
        "koirig_A_forward_x": round(forward(a.yaw)[0], 6),
        "sea_speed_600t": round(sea.speed, 6),
        "koirig_speed_600t": round(koi.speed, 6),
        "speed_divergence": round(koi.speed - sea.speed, 6),
        "mixed_ticks": len(script), "mixed_max_dev": max_dev,
        "mixed_final": {"x": round(m_sea.pose.x, 6),
                        "z": round(m_sea.pose.z, 6),
                        "yaw": round(m_sea.pose.yaw, 6),
                        "speed": round(m_sea.speed, 6)},
        "ok": bool(K_DT == DT and K_CAP == DT_CAP
                   and koi.turn == SeaCraft().turn_rate
                   and koi.max_speed == SeaCraft().max_speed
                   and steer_trit("KeyA") == 1 and steer_trit("KeyD") == -1
                   and koi.speed == sea.speed and max_dev == 0.0),
        "note": "exact step-for-step parity: drag 4-0.35v-0.02v|v|, sf /2.5, "
                "buoyancy -18y-6vy, current; mixed reverse/coast/steer",
    }


def selftest() -> dict:
    base = run_sea_mission()
    again = run_sea_mission()
    disturbed = run_sea_mission(disturb_tick=180, disturb_y=0.8,
                                disturb_vy=2.5)
    parity = koirig_parity()
    ok = (base["capture_tick"] == BASELINE["capture_tick"]
          and base["score"] == BASELINE["score"]
          and base == again
          and base["receipts"]["verify"] and disturbed["receipts"]["verify"]
          and disturbed["ok"]
          and len(disturbed["recovery"]["events"]) == 2
          and disturbed["sampler"]["invalid"] > 0
          and parity.get("ok") is True
          and not any(base["flags"].values()))
    return {"ok": bool(ok), "baseline_mission": base,
            "disturbed_mission": disturbed, "koirig_parity": parity,
            "deterministic": base == again}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    result = selftest() if args.selftest else run_sea_mission()
    print(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
