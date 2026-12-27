#!/usr/bin/env python3
"""JuniorLand terrain/sensor/fabrication slice (additive, probe-only).

Does not modify sim.JuniorLandTouring or versus baseline (capture 484, score
513.1583). Flat terrain (amplitude=0) reduces tick-for-tick to JuniorLandTouring.
A=left (+1 yaw, CCW about +Y, yaw0=-Z, forward=(-sin,-cos)), dt=1/60 cap 0.1.
Goldend goldend-osai-omega/1 receipts only, loopback, all flags false,
no network/auth/db, stdlib only. Fabrication is a dry-run plan (hash-sealed
G-code text in memory); nothing is sent to a machine.
KoiRig parity: constants/formulas mirror goldend/goldend/koirig.py land
craft (DT, DT_CAP, turn 1.6, max_speed 8.0, accel 6.0, steer A=+1/D=-1);
koirig_parity() verifies against that file when present, else constants.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from dataclasses import dataclass, field
try:
    from .receipts import ReceiptChain, pack_trits, FLAGS
    from .sim import DT, DT_CAP, JuniorLandTouring, Pose, forward, steer_from_keys
    from .versus import heading_steer, ZONE, ZONE_RADIUS, LAND_START
except ImportError:
    from receipts import ReceiptChain, pack_trits, FLAGS
    from sim import DT, DT_CAP, JuniorLandTouring, Pose, forward, steer_from_keys
    from versus import heading_steer, ZONE, ZONE_RADIUS, LAND_START

G = 9.81
KOIRIG = {"dt": DT, "dt_cap": DT_CAP, "turn_land": 1.6, "max_speed_land": 8.0,
          "accel_land": 6.0, "steer_a": 1, "steer_d": -1}

@dataclass(frozen=True)
class Terrain:
    """Analytic deterministic heightfield h(x,z), metres. amplitude=0=flat."""
    amplitude: float = 1.2
    wavelength: float = 40.0
    def height(self, x: float, z: float) -> float:
        if self.amplitude == 0.0: return 0.0
        k = 2 * math.pi / self.wavelength
        return self.amplitude * (0.6 * math.sin(k * x) * math.cos(k * z)
                                 + 0.4 * math.sin(0.5 * k * (x + z)))
    def gradient(self, x: float, z: float) -> tuple[float, float]:
        if self.amplitude == 0.0: return (0.0, 0.0)
        k = 2 * math.pi / self.wavelength; a = self.amplitude
        dhx = a * (0.6 * k * math.cos(k * x) * math.cos(k * z)
                   + 0.2 * k * math.cos(0.5 * k * (x + z)))
        dhz = a * (-0.6 * k * math.sin(k * x) * math.sin(k * z)
                   + 0.2 * k * math.cos(0.5 * k * (x + z)))
        return (dhx, dhz)
    def slope_along(self, x: float, z: float, yaw: float) -> float:
        """dh/ds along forward; + = uphill."""
        gx, gz = self.gradient(x, z); fx, _, fz = forward(yaw)
        return gx * fx + gz * fz
    def traction(self, x: float, z: float) -> float:
        """mu in [0.35,1]: falls with gradient magnitude; flat=1 exactly."""
        gx, gz = self.gradient(x, z)
        return max(0.35, min(1.0, 1.0 - 1.5 * math.hypot(gx, gz)))

@dataclass
class JuniorLandTouringTerrain:
    terrain: Terrain = field(default_factory=Terrain)
    pose: Pose = field(default_factory=Pose)
    speed: float = 0.0; max_speed: float = 8.0; accel: float = 6.0
    turn_rate: float = 1.6; step_count: int = 0; slip_ticks: int = 0
    def step(self, throttle: int, steer: int, dt: float = DT) -> Pose:
        assert throttle in (-1, 0, 1) and steer in (-1, 0, 1), "trit inputs only"
        dt = min(dt, DT_CAP)
        mu = self.terrain.traction(self.pose.x, self.pose.z)
        grade = self.terrain.slope_along(self.pose.x, self.pose.z, self.pose.yaw)
        # Grade resistance only on terrain; flat: mu=1, grade=0 -> JuniorLandTouring eq.
        a = throttle * self.accel * mu - G * grade / math.sqrt(1 + grade * grade) * (1 if self.terrain.amplitude else 0)
        if throttle and mu < self.accel / (G * 0.85) and self.terrain.amplitude:
            self.slip_ticks += 1  # mu below grip budget for full accel (counted)
        self.speed += a * dt
        self.speed = max(-self.max_speed / 2, min(self.max_speed, self.speed))
        if throttle == 0:
            self.speed *= max(0.0, 1.0 - 1.5 * dt)
        speed_factor = max(-1.0, min(1.0, self.speed / 2.0))
        self.pose.yaw += steer * self.turn_rate * speed_factor * dt
        fx, _, fz = forward(self.pose.yaw)
        self.pose.x += fx * self.speed * dt
        self.pose.z += fz * self.speed * dt
        self.pose.y = self.terrain.height(self.pose.x, self.pose.z)
        self.step_count += 1
        return self.pose
    def sensors(self, max_range: float = 20.0, step_m: float = 0.5) -> dict:
        """Forward/left(A)/right(D) height samples + range to steep slope.
        Left of forward (-sin,-cos) is (-cos, +sin) in xz (yaw+90deg)."""
        fx, _, fz = forward(self.pose.yaw)
        lx, lz = -math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        h = lambda dx, dz: round(self.terrain.height(self.pose.x + dx, self.pose.z + dz), 6)
        rng = max_range
        d = step_m
        while d <= max_range:
            if abs(self.terrain.slope_along(self.pose.x + fx * d, self.pose.z + fz * d, self.pose.yaw)) > 0.35:
                rng = d; break
            d += step_m
        grade = self.terrain.slope_along(self.pose.x, self.pose.z, self.pose.yaw)
        return {"height_m": round(self.pose.y, 6), "grade": round(grade, 6),
                "traction_mu": round(self.terrain.traction(self.pose.x, self.pose.z), 6),
                "h_fwd_2m": h(2 * fx, 2 * fz), "h_left_2m": h(2 * lx, 2 * lz),
                "h_right_2m": h(-2 * lx, -2 * lz),
                "steep_range_m": rng,
                "obstacle_trit": 1 if rng < 4 else 0,
                "speed": round(self.speed, 6), "pose": self.pose.as_dict()}

TerrainRover = JuniorLandTouringTerrain  # compat alias

def fabrication_plan(terrain: Terrain, size_m: float = 20.0, grid: int = 21,
                     layer_mm: float = 0.2, scale: float = 0.01) -> dict:
    """Dry-run terrain-tile print plan: scaled heightmap -> layers/path/
    material/time estimates + hash-sealed G-code text. No machine output."""
    assert grid >= 2 and size_m > 0 and layer_mm > 0
    hs = [[terrain.height(-size_m/2 + size_m*i/(grid-1),
                           -size_m/2 + size_m*j/(grid-1))
           for i in range(grid)] for j in range(grid)]
    lo, hi = min(min(r) for r in hs), max(max(r) for r in hs)
    relief_mm = (hi - lo) * 1000 * scale
    layers = max(1, math.ceil(relief_mm / layer_mm))
    # Raster path per layer over scaled tile, 40 mm/s, 0.45 mm line width.
    tile_mm = size_m * 1000 * scale
    path_mm = layers * grid * tile_mm
    volume_mm3 = path_mm * 0.45 * layer_mm
    lines = ["; JuniorLand terrain tile dry-run", "G21 ; mm", "G90 ; absolute"]
    for n in range(layers):
        lines.append(f"; layer {n+1}/{layers} z={round((n+1)*layer_mm,3)}")
        lines.append(f"G1 X0 Y0 Z{round((n+1)*layer_mm,3)} F2400")
        lines.append(f"G1 X{round(tile_mm,3)} Y{round(tile_mm,3)} F2400")
    gcode = "\n".join(lines) + "\n"
    return {"grid": grid, "size_m": size_m, "scale": scale,
            "height_min_m": round(lo, 6), "height_max_m": round(hi, 6),
            "relief_mm": round(relief_mm, 4), "layers": layers,
            "path_mm": round(path_mm, 2), "volume_mm3": round(volume_mm3, 2),
            "est_time_s": round(path_mm / 40.0, 2), "gcode_lines": len(lines),
            "gcode_sha256": hashlib.sha256(gcode.encode()).hexdigest(),
            "dry_run": True, "flags": dict(FLAGS), "bind": "127.0.0.1"}

def koirig_parity() -> dict:
    """Constants + A-left + flat step-for-step vs goldend koirig.py if present.
    Craft.step(steer, throttle) arg order is koirig's; JuniorLandTouringTerrain is
    step(throttle, steer). 390-tick mixed trit script, dev must be exactly 0."""
    out = {"constants": dict(KOIRIG), "source": "constants", "ok": True,
           "a_is_left": steer_from_keys(True, False) == 1 and forward(0.1)[0] < 0}
    try:
        import importlib.util, pathlib
        p = pathlib.Path(__file__).resolve().parents[2] / "goldend/goldend/koirig.py"
        if p.is_file():
            spec = importlib.util.spec_from_file_location("koirig", p)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            c = m.Craft("land")
            script = [(1,1)]*90 + [(1,0)]*90 + [(1,-1)]*90 + [(0,0)]*60 + [(-1,1)]*60
            r = JuniorLandTouringTerrain(terrain=Terrain(amplitude=0.0)); dev = 0.0
            for th, st in script:
                c.step(st, th, DT); r.step(th, st, DT)
                dev = max(dev, abs(c.x-r.pose.x), abs(c.z-r.pose.z),
                          abs(c.yaw-r.pose.yaw), abs(c.speed-r.speed))
            out.update(source=str(p), dt_match=m.DT == DT, cap_match=m.DT_CAP == DT_CAP,
                       turn_match=c.turn == 1.6, max_match=c.max_speed == 8.0,
                       steer_match=(m.steer_trit("KeyA"), m.steer_trit("KeyD")) == (1, -1),
                       step_ticks=len(script), step_max_dev=dev, step_match=dev == 0.0)
            out["ok"] = all(out[k] for k in ("dt_match","cap_match","turn_match","max_match","steer_match","step_match","a_is_left"))
    except Exception as e:  # parity source unreadable != parity proven
        out.update(ok=False, error=repr(e))
    return out

def run_course(terrain: Terrain, max_ticks: int = 3600) -> dict:
    """Same start/zone/controller/score as versus land lane."""
    r = JuniorLandTouringTerrain(terrain=terrain, pose=Pose(x=LAND_START[0], z=LAND_START[1]))
    chain = ReceiptChain("land"); cross = []; capture = None
    ax, az = ZONE[0]-LAND_START[0], ZONE[1]-LAND_START[1]; norm = math.hypot(ax, az)
    for tick in range(1, max_ticks + 1):
        steer = heading_steer(r.pose, ZONE); r.step(1, steer, DT)
        cross.append(abs((r.pose.x-LAND_START[0])*az - (r.pose.z-LAND_START[1])*ax)/norm)
        if tick % 60 == 0 or math.hypot(r.pose.x-ZONE[0], r.pose.z-ZONE[1]) <= ZONE_RADIUS:
            chain.emit("land_terrain_move", {"throttle": 1, "steer": steer, "tick": tick,
                       "pose": r.pose.as_dict(), "speed": round(r.speed, 6),
                       "sensors": r.sensors(), "trit_hex": pack_trits([1, steer])})
        if math.hypot(r.pose.x-ZONE[0], r.pose.z-ZONE[1]) <= ZONE_RADIUS:
            capture = tick; break
    mean_cross = sum(cross)/len(cross) if cross else 0.0
    return {"capture_tick": capture, "time_s": round(capture*DT,4) if capture else None,
            "score": round(max(0.0, 1000-capture-10*mean_cross),4) if capture else 0.0,
            "mean_cross_track": round(mean_cross,6), "final_pose": r.pose.as_dict(),
            "final_speed": round(r.speed,6), "slip_ticks": r.slip_ticks,
            "receipts": len(chain.entries), "tip": chain.tip, "verify": chain.verify(),
            "sensors": r.sensors()}

def selftest() -> dict:
    flat, hill = run_course(Terrain(amplitude=0.0)), run_course(Terrain())
    again = run_course(Terrain())
    # Flat tick-for-tick vs JuniorLandTouring on a mixed trit script.
    a, b = JuniorLandTouring(), JuniorLandTouringTerrain(terrain=Terrain(amplitude=0.0))
    script = [(1,1)]*90 + [(1,0)]*90 + [(1,-1)]*90 + [(0,0)]*60 + [(-1,1)]*60
    max_dev = 0.0
    for th, st in script:
        a.step(th, st, DT); b.step(th, st, DT)
        max_dev = max(max_dev, abs(a.pose.x-b.pose.x), abs(a.pose.z-b.pose.z),
                      abs(a.pose.yaw-b.pose.yaw), abs(a.speed-b.speed))
    fab = fabrication_plan(Terrain()); parity = koirig_parity()
    ok = (flat["capture_tick"] == 484 and flat["score"] == 513.1583
          and max_dev == 0.0 and hill == again and hill["verify"]
          and parity["ok"] and fab["dry_run"] and not any(fab["flags"].values()))
    return {"ok": bool(ok), "baseline_flat": flat, "terrain": hill,
            "deterministic": hill == again, "flat_max_dev_vs_juniorland_touring": max_dev,
            "delta_capture_ticks": (hill["capture_tick"]-484) if hill["capture_tick"] else None,
            "delta_score": round(hill["score"]-513.1583,4),
            "fabrication": fab, "koirig_parity": parity,
            "flags": dict(FLAGS), "bind": "127.0.0.1", "pin": "pin:probe-only"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    ap.parse_args(); r = selftest(); print(json.dumps(r, indent=1))
    raise SystemExit(0 if r["ok"] else 1)
