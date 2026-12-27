"""Scene: native 1v1 (player vs CPU) match simulation, UI-free.

Protocol: goldend-osai-omega/1. 2D loopback only. BitNet scores CPU intent only;
the float sim (FrameForge sim.py / math_kb.py) owns percent, stocks and blast.

Source attribution: Native FrameForge 1v1 (player vs CPU) match simulation.

What comes from the repos (called, not copied):
  FrameForge python/frameforge/sim.py          FighterState / Match (percent, stocks, apply_hit, air step)
  FrameForge python/frameforge/math_kb.py      knockback, Sakurai angle, hitstun, hitlag  (via apply_hit)
  FrameForge python/frameforge/hitbox.py       arc_points / hits (attack hit detection)
  FrameForge python/frameforge/shield_stun.py  shield stun frames
  FrameForge python/frameforge/combo_scaling.py  combo damage scaling
  FrameForge python/frameforge/di_angle.py     directional influence on launch angle
  FrameForge python/frameforge/landing_lag.py  aerial landing lag / autocancel
  FrameForge python/frameforge/replay.py       input/state replay recording
  FrameForge data/*.json                       fighters, movesets, stages, palettes, stages/_legal_profile
  FrameForge2D engine/dash_curve_2d.py         dash burst curve
  FrameForge2D engine/hitstop_2d.py            hit-stop frames
  FrameForge2D engine/knockback_decay_2d.py    per-frame knockback decay
  FrameForge2D engine/swept_aabb_2d.py         swept landing on platforms
  FrameForge2D engine/trit_tick_2d.py          8x16 ternary CPU-intent policy + skip-zero matvec
  FrameForge2D site/js/adapter.js              behaviour reference for the CPU feature vector and blast/respawn

Glue written here (not in the repos): input mapping, ground movement state, jumps and
double jumps, platform landing, attacks with startup/active/endlag, shield and shield
damage, grabs and throws, stocks/KO/respawn loop, match timer, win/lose, CPU intent ->
controller inputs, ledge-free recovery. Rules kept: the Python sim owns knockback,
percent and stocks; the BitNet policy scores CPU intent only (never scales knockback);
no walk-offs, walls or hazards; original roster only.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from jhcore import paths
from ports.scene import data as ffdata

SIM_HZ = 120
FPS_SCALE = 0.5          # FrameForge2D data/engine speeds are per 60 Hz frame; sim runs at 120 Hz
KB_DECAY_PER_TICK = 0.51 ** (0.05 * FPS_SCALE)   # knockback_decay_2d default decay, per 60 Hz frame

BODY_W = 8.0
BODY_H = 15.0
RESPAWN_FRAMES = 90
MATCH_SECONDS = 8 * 60


@dataclass
class Input:
    x: int = 0          # -1, 0, 1
    y: int = 0          # -1 (down), 0, 1 (up)
    jump: bool = False
    attack: bool = False
    smash: bool = False
    shield: bool = False
    grab: bool = False


# Frame data (startup, active end, total) - written here; repo movesets carry damage/kb only.
# Aerial landing lag from FrameForge landing_lag.Aerial where the move is an aerial.
MOVE_FRAMES = {
    "jab":     {"start": 3, "end": 5, "total": 16, "reach": 15.0},
    "tilt":    {"start": 6, "end": 9, "total": 26, "reach": 18.0},
    "smash":   {"start": 13, "end": 16, "total": 42, "reach": 21.0},
    "aerial":  {"start": 7, "end": 11, "total": 32, "reach": 18.0, "landing_lag": 12, "ac_before": 4, "ac_after": 26},
    "special": {"start": 10, "end": 14, "total": 36, "reach": 22.0, "landing_lag": 14, "ac_before": 5, "ac_after": 30},
    "grab":    {"start": 6, "end": 8, "total": 30, "reach": 12.0},
    "throw":   {"start": 1, "end": 1, "total": 18, "reach": 12.0},
}


class _Repo:
    """Lazy handles to repo modules."""
    def __init__(self):
        self.sim = ffdata.ff_module("sim")
        self.kb = ffdata.ff_module("math_kb")
        self.hitbox = ffdata.ff_module("hitbox")
        self.shield_stun = ffdata.ff_module("shield_stun")
        self.combo = ffdata.ff_module("combo_scaling")
        self.di = ffdata.ff_module("di_angle")
        self.landing = ffdata.ff_module("landing_lag")
        self.replay = ffdata.ff_module("replay")
        self.dash = ffdata.ff2d_engine("dash_curve_2d")
        self.hitstop = ffdata.ff2d_engine("hitstop_2d")
        self.decay = ffdata.ff2d_engine("knockback_decay_2d")
        self.sweep = ffdata.ff2d_engine("swept_aabb_2d")
        self.trit = ffdata.ff2d_engine("trit_tick_2d")


_repo: _Repo | None = None


def repo() -> _Repo:
    global _repo
    if _repo is None:
        _repo = _Repo()
    return _repo


class Policy:
    """CPU intent policy. Prefers the shipped FrameForge policy.ffbn; falls back to the
    FrameForge2D default 8x16 ternary policy shipped in engine/trit_tick_2d.py."""

    def __init__(self):
        r = repo()
        self.source = ""
        self.note = ""
        self.kind = ""
        meta_p = paths.frameforge_root() / "data" / "ai" / "policy.ffbn.json"
        ffbn = paths.frameforge_root() / "data" / "ai" / "policy.ffbn"
        meta = {}
        try:
            meta = json.loads(meta_p.read_text())
        except Exception:
            pass
        self.shipped_meta = meta
        if ffbn.is_file() and meta.get("present"):
            try:
                bq = ffdata.ff_module("bitnet_quant")
                self.tern, self.rows, self.cols, self.scale = bq.load_ffbn(ffbn)
                self.kind, self.source = "ffbn", str(ffbn)
                return
            except Exception as e:
                self.note = f"shipped policy.ffbn unreadable: {e}"
        self.kind = "ff2d_default"
        self.packed = r.trit.DEFAULT_POLICY_8X16
        self.source = "FrameForge2D engine/trit_tick_2d.py DEFAULT_POLICY_8X16"
        self.note = (f"Shipped FrameForge data/ai/policy.ffbn.json says present={meta.get('present')!r} and no "
                     f"policy.ffbn weights file exists in the repo, so the CPU uses the FrameForge2D default "
                     f"8x16 ternary intent policy.")

    def logits(self, feat16: list[int]) -> list[float]:
        r = repo()
        if self.kind == "ffbn":
            bq = ffdata.ff_module("bitnet_quant")
            return bq.matvec(self.tern, self.rows, self.cols, [float(v) for v in feat16[:self.cols]], self.scale)
        lg, _ = r.trit.trit_matvec_8x16(self.packed, feat16)
        return lg

    def describe(self) -> dict:
        return {"kind": self.kind, "source": self.source, "note": self.note, "shipped_meta": self.shipped_meta,
                "role": "cpu_policy_logits_only", "scale_knockback": False}


@dataclass
class Body:
    slot: int
    fid: str
    cpu: bool
    st: object                      # sim.FighterState
    attrs: dict
    moves: dict
    jumps_used: int = 0
    action: str = "idle"            # idle|attack|shield|hitstun|grab|grabbed|ledge?|dead
    move_id: str = ""
    move_frame: int = 0
    move_hit: bool = False
    hitlag: int = 0
    shield_hp: float = 60.0
    shield_stun: int = 0
    stun_is_shield: bool = False
    facing_lock: bool = False
    dash_frame: int = -1
    dash_dir: int = 0
    drop_through: int = 0
    on_platform: str = "main"
    invuln: int = 0
    respawn_timer: int = 0
    dead: bool = False
    grabbed_by: int = -1
    holding: int = -1
    grab_timer: int = 0
    combo_hits: int = 0
    last_hit_by: int = -1
    kos: int = 0
    falls: int = 0
    prev_x: float = 0.0
    prev_y: float = 0.0
    fast_falling: bool = False
    land_lag: int = 0
    color: str = "#cccccc"
    name: str = ""
    platform_drop_input: bool = False

    @property
    def x(self):
        return self.st.x

    @property
    def y(self):
        return self.st.y


class Game:
    def __init__(self, content: ffdata.Content, p1: str, cpu: str, stage: str, stocks: int = 3,
                 difficulty: str = "normal", time_limit_s: int = MATCH_SECONDS, record: bool = True):
        self.r = repo()
        self.content = content
        self.stage_id = stage if stage in content.stages else next(iter(content.stages))
        self.stage = content.stages[self.stage_id]
        self.blast = dict(self.stage.get("blastzones") or {})
        legal = content._safe(content.ff_data / "stages" / "_legal_profile.json", {})
        for k in ("left", "right", "top", "bottom"):
            self.blast.setdefault(k, legal.get("blastzones", {}).get(k, {"left": -232, "right": 232, "top": 212, "bottom": -128}[k]))
        self.platforms = [dict(p) for p in self.stage.get("platforms") or legal.get("platforms", [])]
        self.rules = dict(self.stage.get("rules") or {})
        self.main = next((p for p in self.platforms if p.get("solid")), self.platforms[0])
        self.stocks = max(1, min(5, int(stocks)))
        self.difficulty = difficulty if difficulty in ("easy", "normal", "hard") else "normal"
        self.time_limit = int(time_limit_s) * SIM_HZ
        self.match = self.r.sim.Match()
        self.bodies: list[Body] = []
        for slot, (fid, is_cpu) in enumerate(((p1, False), (cpu, True))):
            fid = fid if fid in content.fighters and fid in content.movesets else content.fighter_ids()[0]
            st = self.r.sim.FighterState(fighter_id=fid)
            attrs = content.attrs(fid)
            st.weight = float(attrs.get("weight", 100))
            st.stocks = self.stocks
            st.x = -40.0 if slot == 0 else 40.0
            st.facing = 1 if slot == 0 else -1
            self.match.fighters.append(st)
            b = Body(slot=slot, fid=fid, cpu=is_cpu, st=st, attrs=attrs, moves=content.moves(fid),
                     color=content.color(fid), name=content.fighter_name(fid))
            self.bodies.append(b)
        self.frame = 0
        self.hitstop = self.r.hitstop.HitStop()
        self.policy = Policy()
        self.paused = False
        self.over = False
        self.winner: int | None = None
        self.result = ""
        self.events: list[str] = []
        self.replay = self.r.replay.Replay() if record else None
        self.cpu_last_intent: dict = {}
        self.effects: list[dict] = []   # visual hit sparks: {x,y,t}
        self.dash_curves = {}
        for b in self.bodies:
            ds = float(b.attrs.get("dash_speed", 1.8)) * FPS_SCALE
            self.dash_curves[b.slot] = self.r.dash.DashCurve(burst_speed=ds * 1.5, run_speed=ds, decay=0.85)

    # ---------------- helpers ----------------
    def _other(self, b: Body) -> Body:
        return self.bodies[1 - b.slot]

    def time_left_s(self) -> float:
        return max(0.0, (self.time_limit - self.frame) / SIM_HZ)

    def hud(self) -> list[dict]:
        return [{"name": b.name, "fid": b.fid, "percent": b.st.percent, "stocks": b.st.stocks, "cpu": b.cpu,
                 "color": b.color, "dead": b.dead, "kos": b.kos} for b in self.bodies]

    # ---------------- CPU ----------------
    def cpu_input(self, b: Body) -> Input:
        foe = self._other(b)
        me = b.st
        inp = Input()
        if b.dead or foe.dead:
            return inp
        dx = foe.x - me.x
        dy = foe.y - me.y
        adx, ady = abs(dx), abs(dy)
        recover = abs(me.x) > 78 or me.y < -10
        d = self.difficulty
        rng = 20 if d == "easy" else (18 if d == "hard" else 19)
        close = adx < rng and ady < 16
        period = 42 if d == "easy" else (22 if d == "hard" else 30)
        burst_w = 10 if d == "easy" else (12 if d == "hard" else 11)
        burst = ((self.frame // 2 + 13 * b.slot) % period) < burst_w
        grab_pulse = ((self.frame // 2 + 19 * b.slot) % 90) < 4
        f = [0] * 16
        if recover:
            f[0] = -1 if me.x > 0 else 1
        f[1] = (1 if dx > 0 else -1) if (not recover and adx > 10) else 0
        f[2] = ((1 if dx > 0 else -1) if (dx != 0 or me.facing >= 0) else -1) if (not recover and adx <= 10) else 0
        f[3] = 1 if dy > 12 else (-1 if dy < -10 else 0)
        f[4] = 1 if (me.y < -8 or (not me.grounded and me.vy < -0.4 and me.y < 4)) else 0
        f[5] = 1 if (dy > 8 and b.jumps_used < int(b.attrs.get("jumps", 2))) else 0
        f[6] = 1 if (not recover and close and burst) else 0
        f[7] = 1 if (d != "easy" and close and foe.action == "attack") else 0
        f[8] = 1 if (not recover and close and me.grounded and grab_pulse) else 0
        L = self.policy.logits(f)
        lx = 1 if L[0] > L[1] else (-1 if L[1] > L[0] else 0)
        ly = 1 if L[2] > L[3] else (-1 if L[3] > L[2] else 0)
        inp.x, inp.y = lx, ly
        inp.jump = L[4] > 0
        inp.attack = L[5] > 0
        inp.shield = L[6] > 0
        inp.grab = L[7] > 0
        if ly < 0:
            inp.y = 0   # CPU never fast-falls on purpose here
        # Glue: the policy has no platform awareness; a CPU standing on a side platform
        # with the foe below drops through (down input) so matches cannot stall.
        if me.grounded and b.on_platform != "main" and foe.y < me.y - 6 and (self.frame // 30) % 2 == 0:
            inp.y = -1
        if inp.attack and adx < rng and dx * me.facing < 0 and me.grounded and me.hitstun == 0:
            me.facing = 1 if dx > 0 else -1
        if inp.attack and foe.st.percent > 90 and me.grounded and adx < rng and self.frame % 3 == 0:
            inp.smash = True
        self.cpu_last_intent = {"features": f, "logits": list(L), "x": lx, "y": ly, "jump": inp.jump,
                                "attack": inp.attack, "shield": inp.shield, "grab": inp.grab}
        return inp

    # ---------------- main step ----------------
    def step(self, p1_input: Input) -> None:
        if self.paused or self.over:
            return
        inputs = [p1_input, self.cpu_input(self.bodies[1])]
        if self.replay is not None:
            b0 = self.bodies[0]
            self.replay.push(self.r.replay.Pose(self.frame, b0.x, b0.y, b0.st.vx, b0.st.vy, b0.st.percent,
                                                b0.st.stocks, b0.action))
        self.frame += 1
        self.match.frame = self.frame
        for e in self.effects:
            e["t"] -= 1
        self.effects = [e for e in self.effects if e["t"] > 0]
        if self.hitstop.tick():
            return
        for b, inp in zip(self.bodies, inputs):
            self._step_body(b, inp)
        self._hits()
        self._blast()
        self._check_end()

    def _step_body(self, b: Body, inp: Input) -> None:
        st = b.st
        if b.dead:
            return
        if b.respawn_timer > 0:
            b.respawn_timer -= 1
            if b.respawn_timer == 0:
                b.invuln = 120
            return
        if b.invuln > 0:
            b.invuln -= 1
        b.prev_x, b.prev_y = st.x, st.y
        if b.hitlag > 0:
            b.hitlag -= 1
            return
        a = b.attrs
        if b.grabbed_by >= 0:
            h = self.bodies[b.grabbed_by]
            if h.holding != b.slot:
                b.grabbed_by = -1
            else:
                st.x = h.x + h.st.facing * 7
                st.y = h.y
                return
        if b.holding >= 0:
            b.grab_timer -= 1
            v = self.bodies[b.holding]
            if inp.attack or inp.grab or b.grab_timer <= 0:
                self._throw(b, v, inp)
            return
        if st.hitstun > 0:
            st.hitstun -= 1
            if st.hitstun == 0:
                b.combo_hits = 0
            # DI: defender's stick nudges the launch angle (FrameForge di_angle)
            if not st.grounded and (inp.x or inp.y) and st.hitstun > 0:
                self._apply_di(b, inp)
        controllable = st.hitstun == 0 and b.land_lag == 0 and b.shield_stun == 0
        if b.land_lag > 0:
            b.land_lag -= 1
        if b.shield_stun > 0:
            b.shield_stun -= 1

        # shield
        shielding = False
        if b.action == "attack":
            self._advance_move(b)
        elif controllable and st.grounded and inp.shield and b.shield_hp > 0:
            shielding = True
            b.action = "shield"
            b.shield_hp = max(0.0, b.shield_hp - 0.07)
        elif b.action == "shield":
            b.action = "idle"
        if not shielding and b.shield_hp < 60:
            b.shield_hp = min(60.0, b.shield_hp + 0.04)

        # attacks / grabs
        if controllable and b.action != "attack" and not shielding:
            if inp.grab and st.grounded:
                self._start_move(b, "grab")
            elif inp.attack or inp.smash:
                if st.grounded:
                    mv = "smash" if inp.smash else ("tilt" if inp.x else "jab")
                else:
                    mv = "aerial" if not inp.smash else "special"
                if mv not in b.moves:
                    mv = "jab" if "jab" in b.moves else next(iter(b.moves))
                if inp.x and st.grounded:
                    st.facing = inp.x
                self._start_move(b, mv)

        busy = b.action == "attack"
        # horizontal movement
        if st.grounded:
            walk = float(a.get("walk_speed", 1.4)) * FPS_SCALE
            if controllable and not busy and not shielding and inp.x:
                if b.dash_dir != inp.x or b.dash_frame < 0:
                    b.dash_dir, b.dash_frame = inp.x, 0
                sp = self.dash_curves[b.slot].speed_at(b.dash_frame // 2)
                b.dash_frame += 1
                st.vx = inp.x * max(sp, walk)
                st.facing = inp.x
            else:
                b.dash_frame, b.dash_dir = -1, 0
                if not (st.hitstun > 0):
                    st.vx *= 0.8
                    if abs(st.vx) < 0.05:
                        st.vx = 0.0
            if inp.y < 0 and st.grounded and b.on_platform != "main" and controllable:
                b.drop_through = 16
                st.grounded = False
                st.vy = -0.2
                inp = Input(x=inp.x)   # dropping: ignore jump/attack on this frame
        else:
            air = float(a.get("air_speed", 0.85)) * FPS_SCALE
            if controllable and inp.x and not (busy and b.move_frame < 4):
                st.vx += inp.x * air * 0.12
                mx = air * 1.3
                st.vx = max(-mx, min(mx, st.vx))

        # jumps
        jumps = int(a.get("jumps", 2))
        if controllable and inp.jump and not getattr(b, "_jump_held", False) and b.drop_through == 0:
            if st.grounded and not shielding:
                st.vy = float(a.get("jump_v", 3.0)) * FPS_SCALE * 1.25
                st.grounded = False
                b.jumps_used = 1
                b.fast_falling = False
                if b.action == "attack":
                    b.action = "idle"
            elif not st.grounded and b.jumps_used < jumps:
                st.vy = float(a.get("double_jump_v", a.get("jump_v", 3.0))) * FPS_SCALE * 1.25
                b.jumps_used += 1
                b.fast_falling = False
        b._jump_held = inp.jump
        if not st.grounded and inp.y < 0 and st.vy < 0 and controllable:
            b.fast_falling = True

        # integrate
        if st.grounded:
            st.x += st.vx
            self._walk_edges(b)
        else:
            g = float(a.get("gravity", 0.17)) * FPS_SCALE * FPS_SCALE * 1.6
            tv = float(a.get("terminal_velocity", 2.4)) * FPS_SCALE
            if b.fast_falling:
                tv = float(a.get("fast_fall_speed", tv * 1.3 / FPS_SCALE)) * FPS_SCALE
            if st.hitstun > 0:
                st.vx *= KB_DECAY_PER_TICK
                st.vy *= KB_DECAY_PER_TICK
            st.vy -= g
            if st.hitstun == 0 and st.vy < -tv:
                st.vy = -tv if not b.fast_falling else max(st.vy, -tv)
            st.x += st.vx
            new_y = st.y + st.vy
            self._land(b, new_y)
        if b.drop_through > 0:
            b.drop_through -= 1

    def _walk_edges(self, b: Body) -> None:
        """No walk-offs: a grounded fighter stops at the platform edge (rules.walk_offs is false)."""
        if self.rules.get("walk_offs") is True:
            return
        st = b.st
        p = next((p for p in self.platforms if p["id"] == b.on_platform), self.main)
        left, right = p["x"] - p["w"] / 2 + 1.5, p["x"] + p["w"] / 2 - 1.5
        if st.x < left or st.x > right:
            if b.on_platform == "main" or st.hitstun == 0:
                st.x = max(left, min(right, st.x))
                st.vx = 0.0
            else:
                st.grounded = False

    def _land(self, b: Body, new_y: float) -> None:
        st = b.st
        if st.vy > 0:
            st.y = new_y
            return
        landed = None
        for p in self.platforms:
            if b.drop_through > 0 and not p.get("solid"):
                continue
            top = float(p["y"]) if p.get("solid") else float(p["y"]) + float(p["h"]) / 2
            if p.get("solid"):
                top = 0.0 if p["id"] == "main" else top
            half = float(p["w"]) / 2
            if not (p["x"] - half <= st.x <= p["x"] + half):
                continue
            if b.prev_y >= top - 0.01 and new_y <= top:
                # swept check using FrameForge2D swept AABB (body box vs platform slab)
                box_a = (st.x - BODY_W / 2, b.prev_y, BODY_W, BODY_H)
                slab = (p["x"] - half, top - float(p["h"]), float(p["w"]), float(p["h"]))
                res = self.r.sweep.sweep(box_a, slab, (0.0, new_y - b.prev_y))
                if res is None and abs(b.prev_y - top) > 0.01:
                    continue
                if landed is None or top > landed[0]:
                    landed = (top, p)
        if landed:
            top, p = landed
            was_aerial = b.action == "attack" and b.move_id in ("aerial", "special")
            st.y = top
            st.vy = 0.0
            st.vx *= 0.7
            st.grounded = True
            b.jumps_used = 0
            b.fast_falling = False
            b.on_platform = p["id"]
            if was_aerial:
                mf = MOVE_FRAMES.get(b.move_id, {})
                try:
                    aer = self.r.landing.Aerial(b.move_id, mf["start"], mf["end"], mf["total"], mf.get("landing_lag", 10),
                                                autocancel_before=mf.get("ac_before", 0), autocancel_after=mf.get("ac_after", 10**9))
                    b.land_lag = self.r.landing.landing_lag_for(aer, b.move_frame)
                except Exception:
                    b.land_lag = mf.get("landing_lag", 10)
                b.action = "idle"
            elif b.action == "attack":
                b.action = "idle"
        else:
            st.y = new_y

    def _start_move(self, b: Body, mv: str) -> None:
        b.action = "attack"
        b.move_id = mv
        b.move_frame = 0
        b.move_hit = False

    def _advance_move(self, b: Body) -> None:
        b.move_frame += 1
        total = MOVE_FRAMES.get(b.move_id, MOVE_FRAMES["jab"])["total"]
        if b.move_id == "grab" and b.move_hit:
            return
        if b.move_frame >= total:
            b.action = "idle"
            b.move_id = ""

    def _apply_di(self, b: Body, inp: Input) -> None:
        st = b.st
        speed = math.hypot(st.vx, st.vy)
        if speed < 0.01:
            return
        # DI is measured from the launch angle of this hit, so holding the stick cannot
        # rotate the trajectory again on every frame (limit stays MAX_DI_DEG = 18).
        launch = getattr(b, "launch_deg", None)
        if launch is None:
            launch = b.launch_deg = math.degrees(math.atan2(st.vy, st.vx))
        stick = math.degrees(math.atan2(inp.y, inp.x))
        new = self.r.di.di_launch_angle(launch, stick, 1.0)
        rad = math.radians(new)
        st.vx, st.vy = speed * math.cos(rad), speed * math.sin(rad)

    # ---------------- combat ----------------
    def _hits(self) -> None:
        for b in self.bodies:
            if b.dead or b.action != "attack" or b.move_hit or b.respawn_timer > 0:
                continue
            mf = MOVE_FRAMES.get(b.move_id, MOVE_FRAMES["jab"])
            if not (mf["start"] <= b.move_frame <= mf["end"]):
                continue
            v = self._other(b)
            if v.dead or v.respawn_timer > 0 or v.invuln > 0:
                continue
            pts = self.r.hitbox.arc_points(b.x, b.y, b.st.facing, reach=mf["reach"], lift=7.0, n=5)
            if not self.r.hitbox.hits(pts, v.x, v.y + BODY_H * 0.5, radius=8.0):
                continue
            b.move_hit = True
            if b.move_id == "grab":
                if v.st.grounded and v.action != "shield" and v.grabbed_by < 0 and v.st.hitstun == 0:
                    b.holding = v.slot
                    v.grabbed_by = b.slot
                    b.grab_timer = 90
                    v.action = "grabbed"
                continue
            self._connect(b, v, b.move_id)

    def _connect(self, b: Body, v: Body, move_id: str) -> None:
        mv = b.moves.get(move_id) or b.moves.get("jab") or next(iter(b.moves.values()))
        dmg = float(mv.get("dmg", 5))
        vst = v.st
        self.effects.append({"x": v.x, "y": v.y + 8, "t": 10})
        if v.action == "shield" and v.shield_stun == 0 or (v.action == "shield"):
            v.shield_hp -= dmg * 1.2
            v.shield_stun = self.r.shield_stun.shield_stun(dmg)
            v.st.vx = b.st.facing * dmg * 0.15
            self.hitstop.trigger(self.r.hitstop.hitstop_frames(dmg) // 2)
            if v.shield_hp <= 0:
                v.shield_hp = 30
                v.action = "idle"
                vst.hitstun = 180
                v.shield_stun = 0
                self.events.append(f"{v.name}'s shield broke")
            return
        v.combo_hits += 1
        scaled = dmg * self.r.combo.scale_for_hit(v.combo_hits - 1)
        before = vst.percent
        vst.percent += 0.0
        # sim.apply_hit owns percent + knockback; feed it the scaled damage
        vst.apply_hit(scaled, float(mv.get("kbg", 60)), float(mv.get("bkb", 20)), float(mv.get("ang", 361)))
        if b.st.facing < 0:
            vst.vx = -vst.vx   # launch away from the attacker
        v.last_hit_by = b.slot
        v.launch_deg = None   # new hit: DI reference is this launch
        v.action = "hitstun"
        v.holding = -1
        lag = self.r.kb.hitlag_frames(scaled)
        v.hitlag = lag
        b.hitlag = lag
        self.hitstop.trigger(self.r.hitstop.hitstop_frames(scaled))
        _ = before

    def _throw(self, b: Body, v: Body, inp: Input) -> None:
        b.holding = -1
        v.grabbed_by = -1
        v.action = "idle"
        mv = b.moves.get("throw") or {"dmg": 7, "kbg": 60, "bkb": 50, "ang": 45}
        if inp.x and inp.x != b.st.facing:
            b.st.facing = inp.x
        self._connect(b, v, "throw")
        b.action = "idle"
        b.move_id = ""

    def _blast(self) -> None:
        bz = self.blast
        for b in self.bodies:
            if b.dead or b.respawn_timer > 0:
                continue
            st = b.st
            if st.x < bz["left"] or st.x > bz["right"] or st.y > bz["top"] or st.y < bz["bottom"]:
                st.stocks -= 1
                b.falls += 1
                killer = self._other(b)
                if b.last_hit_by == killer.slot:
                    killer.kos += 1
                self.events.append(f"{b.name} was KO'd")
                if b.holding >= 0:
                    self.bodies[b.holding].grabbed_by = -1
                    b.holding = -1
                if b.grabbed_by >= 0:
                    self.bodies[b.grabbed_by].holding = -1
                    b.grabbed_by = -1
                if st.stocks <= 0:
                    b.dead = True
                    continue
                st.x = -40.0 if b.slot == 0 else 40.0
                st.y = 60.0
                st.vx = st.vy = 0.0
                st.percent = 0.0
                st.hitstun = 0
                st.grounded = False
                b.action = "idle"
                b.jumps_used = 0
                b.respawn_timer = RESPAWN_FRAMES
                b.last_hit_by = -1
                b.combo_hits = 0
                b.shield_hp = 60.0

    def _check_end(self) -> None:
        p, c = self.bodies
        if p.dead or c.dead:
            self.over = True
            self.winner = 1 if p.dead and not c.dead else (0 if c.dead and not p.dead else None)
        elif self.frame >= self.time_limit:
            self.over = True
            kp = (p.st.stocks, -p.falls, -p.st.percent)
            kc = (c.st.stocks, -c.falls, -c.st.percent)
            self.winner = 0 if kp > kc else (1 if kc > kp else None)
        if self.over:
            self.result = "Draw" if self.winner is None else ("You win!" if self.winner == 0 else "CPU wins")

    def snapshot(self) -> dict:
        return {"frame": self.frame, "stage": self.stage_id, "over": self.over, "result": self.result,
                "fighters": [{"fid": b.fid, "x": round(b.x, 2), "y": round(b.y, 2), "percent": round(b.st.percent, 1),
                              "stocks": b.st.stocks, "action": b.action, "move": b.move_id} for b in self.bodies]}


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    _signal = "ports.scene.fight 2D fight match simulation protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.scene.fight gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    return {
        "protocol": _PROTOCOL,
        "module": "ports.scene.fight",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": {k: FLAGS[k] for k in
                  ("mint", "socket", "fetch", "model_pull", "ue5_launch")},
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }
