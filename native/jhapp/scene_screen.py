"""Scene screen: native 2D 1v1 (player vs CPU) drawn with cairo. No browser, no web view.

Protocol: goldend-osai-omega/1. Source attribution: FrameForge / FrameForge2D data and engines.
"""
from __future__ import annotations

import math

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gdk, GLib, Gtk  # noqa: E402

from jhcore import modules as jmods
from ports.scene import data as scenedata
from ports.scene import fight

from . import widgets as W

KEYS_HELP = ("Move: A/D or Left/Right   Jump: W, Up or Space   Attack: J   Smash: K   Shield: L or Shift   "
             "Grab: U   Down: S or Down (fast-fall / drop through platform)   Pause: P or Esc   "
             "After a match: Enter = rematch, M = menu")

LEFT = {"a", "Left"}
RIGHT = {"d", "Right"}
UP = {"w", "Up", "space"}
DOWN = {"s", "Down"}
SHIELD = {"l", "Shift_L", "Shift_R"}


class SceneArea(Gtk.DrawingArea):
    def __init__(self, screen):
        super().__init__()
        self.screen = screen
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.set_focusable(True)
        self.set_draw_func(self.draw)
        kc = Gtk.EventControllerKey()
        kc.connect("key-pressed", self.on_key)
        kc.connect("key-released", self.on_release)
        self.add_controller(kc)
        click = Gtk.GestureClick()
        click.connect("pressed", lambda *a: self.grab_focus())
        self.add_controller(click)

    def on_key(self, c, keyval, keycode, state):
        name = Gdk.keyval_name(keyval) or ""
        s = self.screen
        if s.game is None:
            return False
        if name in ("p", "Escape"):
            if not s.game.over:
                s.game.paused = not s.game.paused
            return True
        if s.game.over and name in ("Return", "KP_Enter"):
            s.start_match()
            return True
        if name in ("m",) and (s.game.over or s.game.paused):
            s.show_menu()
            return True
        s.held.add(name)
        if name in ("j",):
            s.pressed.add("attack")
        if name in ("k",):
            s.pressed.add("smash")
        if name in ("u",):
            s.pressed.add("grab")
        if name in UP:
            s.pressed.add("jump")
        return True

    def on_release(self, c, keyval, keycode, state):
        self.screen.held.discard(Gdk.keyval_name(keyval) or "")

    # ---------- drawing ----------
    def draw(self, area, cr, w, h):
        s = self.screen
        g = s.game
        if g is None:
            cr.set_source_rgb(0.08, 0.09, 0.12)
            cr.paint()
            return
        cols = s.content.stage_colors(g.stage_id)
        bg = W.hex_rgb(cols.get("bg", "#1c2a3a"))
        far = W.hex_rgb(cols.get("far", "#3a5a78"))
        plat = W.hex_rgb(cols.get("plat", "#8ea4b8"))
        cr.set_source_rgb(*bg)
        cr.paint()
        # distant hills
        cr.set_source_rgba(*far, 0.55)
        for i, (cx, r) in enumerate(((0.2, 0.28), (0.55, 0.36), (0.85, 0.25))):
            cr.arc(w * cx, h * 0.72, w * r * 0.5, math.pi, 2 * math.pi)
            cr.fill()
        bz = g.blast
        scale = min(w / (bz["right"] - bz["left"] + 40), h / (bz["top"] - bz["bottom"] + 60))
        cxw = (bz["left"] + bz["right"]) / 2
        cyw = (bz["bottom"] + bz["top"]) / 2 - 10

        def X(x):
            return w / 2 + (x - cxw) * scale

        def Y(y):
            return h / 2 - (y - cyw) * scale

        for p in g.platforms:
            x0, x1 = X(p["x"] - p["w"] / 2), X(p["x"] + p["w"] / 2)
            if p.get("solid"):
                top = Y(0)
                cr.set_source_rgb(*[c * 0.7 for c in plat])
                cr.rectangle(x0, top, x1 - x0, max(8, p["h"] * scale))
                cr.fill()
                cr.set_source_rgb(*plat)
                cr.rectangle(x0, top, x1 - x0, 4)
                cr.fill()
            else:
                top = Y(p["y"] + p["h"] / 2)
                cr.set_source_rgb(*plat)
                cr.rectangle(x0, top, x1 - x0, max(4, p["h"] * scale))
                cr.fill()
        for b in g.bodies:
            if b.dead:
                continue
            self._fighter(cr, g, b, X, Y, scale)
        for e in g.effects:
            cr.set_source_rgba(1, 0.9, 0.4, min(1, e["t"] / 10))
            cr.arc(X(e["x"]), Y(e["y"]), 6 + (10 - e["t"]) * 1.5, 0, 2 * math.pi)
            cr.fill()
        self._hud(cr, g, w, h)

    def _fighter(self, cr, g, b, X, Y, scale):
        col = W.hex_rgb(b.color)
        x, y = X(b.x), Y(b.y)
        bw, bh = fight.BODY_W * scale, fight.BODY_H * scale
        if b.respawn_timer > 0:
            cr.set_source_rgba(*col, 0.35)
        elif b.invuln > 0 and (g.frame // 6) % 2:
            cr.set_source_rgba(*col, 0.5)
        else:
            cr.set_source_rgb(*col)
        r = bw / 2
        cr.move_to(x - r, y)
        cr.line_to(x - r, y - bh + r)
        cr.arc(x, y - bh + r, r, math.pi, 2 * math.pi)
        cr.line_to(x + r, y)
        cr.close_path()
        cr.fill()
        # face / facing
        cr.set_source_rgb(0.05, 0.05, 0.05)
        cr.arc(x + b.st.facing * r * 0.45, y - bh + r * 0.9, max(1.5, r * 0.18), 0, 2 * math.pi)
        cr.fill()
        pal = self.screen.content.palette(b.fid)
        if pal.get("accent"):
            cr.set_source_rgb(*W.hex_rgb(pal["accent"]))
            cr.rectangle(x - r, y - bh * 0.45, bw, max(2, bh * 0.1))
            cr.fill()
        if b.action == "attack" and b.move_id:
            mf = fight.MOVE_FRAMES.get(b.move_id, fight.MOVE_FRAMES["jab"])
            if mf["start"] <= b.move_frame <= mf["end"]:
                pts = fight.repo().hitbox.arc_points(b.x, b.y, b.st.facing, reach=mf["reach"], lift=7.0, n=5)
                cr.set_source_rgba(1, 1, 1, 0.55)
                for px, py in pts:
                    cr.arc(X(px), Y(py), 3.5 * scale / 2, 0, 2 * math.pi)
                    cr.fill()
        if b.action == "shield":
            cr.set_source_rgba(0.4, 0.7, 1.0, 0.35)
            rad = bh * 0.65 * max(0.3, b.shield_hp / 60)
            cr.arc(x, y - bh / 2, rad, 0, 2 * math.pi)
            cr.fill()
        cr.set_source_rgb(1, 1, 1)
        cr.select_font_face("Sans")
        cr.set_font_size(11)
        tag = f"P{b.slot + 1}" if not b.cpu else "CPU"
        cr.move_to(x - 8, y - bh - 6)
        cr.show_text(tag)

    def _hud(self, cr, g, w, h):
        cr.select_font_face("Sans")
        hud = g.hud()
        for i, hh in enumerate(hud):
            x = w * (0.27 if i == 0 else 0.73)
            col = W.hex_rgb(hh["color"])
            cr.set_source_rgb(*col)
            cr.set_font_size(16)
            name = hh["name"] + (" (CPU)" if hh["cpu"] else "")
            cr.move_to(x - 60, h - 62)
            cr.show_text(name)
            cr.set_source_rgb(1, 1, 1)
            cr.set_font_size(34)
            cr.move_to(x - 60, h - 26)
            cr.show_text(f"{hh['percent']:.0f}%")
            for s in range(max(0, hh["stocks"])):
                cr.set_source_rgb(*col)
                cr.arc(x - 54 + s * 16, h - 12, 5, 0, 2 * math.pi)
                cr.fill()
        t = int(g.time_left_s())
        cr.set_source_rgb(1, 1, 1)
        cr.set_font_size(22)
        cr.move_to(w / 2 - 30, 32)
        cr.show_text(f"{t // 60}:{t % 60:02d}")
        msg = None
        if g.over:
            msg = f"{g.result}    Enter = rematch, M = menu"
        elif g.paused:
            msg = "Paused    P = resume, M = menu"
        if msg:
            cr.set_source_rgba(0, 0, 0, 0.6)
            cr.rectangle(w * 0.15, h * 0.38, w * 0.7, 70)
            cr.fill()
            cr.set_source_rgb(1, 1, 1)
            cr.set_font_size(28)
            cr.move_to(w * 0.18, h * 0.38 + 45)
            cr.show_text(msg)


class SceneScreen:
    id = "scene"
    title = "Scene"

    def __init__(self, app):
        self.app = app
        self.game = None
        self.held: set = set()
        self.pressed: set = set()
        self.timer = None
        self.content = scenedata.Content()
        self.stack = Gtk.Stack()
        self.stack.add_named(self._menu(), "menu")
        self.area = SceneArea(self)
        self.stack.add_named(self.area, "fight")
        self.stack.set_visible_child_name("menu")

    @property
    def widget(self):
        return self.stack

    def _menu(self):
        box, sw = W.page("Scene", "Native 2D fight: you vs CPU. Drawn by GTK/cairo; the Python sim owns percent, "
                                  "stocks and blast zones. Content from the FrameForge and FrameForge2D sources.")
        self.content = scenedata.Content()
        grid = Gtk.Grid(column_spacing=12, row_spacing=8)
        fids = self.content.fighter_ids()
        self.fnames = [self.content.fighter_name(f) for f in fids]
        self.fids = fids
        sids = list(self.content.stages)
        self.sids = sids
        self.p1 = W.combo(self.fnames, 0)
        self.cpu = W.combo(self.fnames, max(0, len(self.fnames) - 1))
        self.stage = W.combo([self.content.stage_name(s) for s in sids], 1 if len(sids) > 1 else 0)
        self.stocks = W.combo(["1", "2", "3", "4", "5"], 2)
        self.diff = W.combo(["easy", "normal", "hard"], 1)
        self.time = W.combo(["2 minutes", "3 minutes", "5 minutes", "8 minutes"], 1)
        presets = ["(none)"] + sorted(self.content.presets)
        self.preset = W.combo(presets, 0)
        rows = [("Your fighter", self.p1), ("CPU fighter", self.cpu), ("Stage", self.stage), ("Stocks", self.stocks),
                ("CPU difficulty", self.diff), ("Time limit", self.time), ("Match preset (installed modules)", self.preset)]
        for i, (t, wdg) in enumerate(rows):
            grid.attach(W.label(t), 0, i, 1, 1)
            grid.attach(wdg, 1, i, 1, 1)
        box.append(grid)
        self.menu_msg = W.label("")
        box.append(W.row(W.button("Start match", lambda b: self.start_match(from_menu=True), "suggested-action"), self.menu_msg))
        box.append(W.heading("Controls"))
        box.append(W.label(KEYS_HELP))
        pol = fight.Policy().describe()
        box.append(W.heading("CPU policy"))
        box.append(W.label(f"Source: {pol['source']}. Role: CPU intent only; never scales knockback."))
        if pol.get("note"):
            box.append(W.label(pol["note"]))
        mods = jmods.list_modules()
        box.append(W.heading("Installed modules"))
        box.append(W.table(mods, ["id", "name", "origin", "contents", "enabled"]) if mods else W.label("None installed. Use Build a module."))
        if self.content.errors:
            box.append(W.label("Content warnings: " + "; ".join(self.content.errors)))
        return sw

    def refresh_menu(self):
        old = self.stack.get_child_by_name("menu")
        if old is not None:
            self.stack.remove(old)
        self.stack.add_named(self._menu(), "menu")
        if self.game is None:
            self.stack.set_visible_child_name("menu")

    def start_match(self, from_menu=False):
        self.content = scenedata.Content()
        p1 = self.fids[self.p1.get_selected()] if self.fids else "vesper"
        cpu = self.fids[self.cpu.get_selected()] if self.fids else "forge"
        stage = self.sids[self.stage.get_selected()]
        stocks = int(W.combo_text(self.stocks) or 3)
        diff = W.combo_text(self.diff)
        tl = {"2 minutes": 120, "3 minutes": 180, "5 minutes": 300, "8 minutes": 480}.get(W.combo_text(self.time), 180)
        pname = W.combo_text(self.preset)
        if from_menu and pname and pname != "(none)" and pname in self.content.presets:
            pr = self.content.presets[pname]
            p1, cpu, stage = pr.get("p1", p1), pr.get("cpu", cpu), pr.get("stage", stage)
            stocks = int(pr.get("stocks", stocks))
            diff = pr.get("difficulty", diff)
        try:
            self.game = fight.Game(self.content, p1, cpu, stage, stocks, diff, time_limit_s=tl)
        except Exception as e:
            self.menu_msg.set_text(f"Could not start: {type(e).__name__}: {e}")
            return
        self.held.clear()
        self.pressed.clear()
        self.stack.set_visible_child_name("fight")
        self.area.grab_focus()
        if self.timer is None:
            self.timer = GLib.timeout_add(1000 // fight.SIM_HZ, self._tick)

    def show_menu(self):
        if self.timer is not None:
            GLib.source_remove(self.timer)
            self.timer = None
        self.game = None
        self.refresh_menu()
        self.stack.set_visible_child_name("menu")

    def _input(self):
        h = self.held
        i = fight.Input()
        i.x = (1 if h & RIGHT else 0) - (1 if h & LEFT else 0)
        i.y = (1 if h & UP else 0) - (1 if h & DOWN else 0)
        i.jump = "jump" in self.pressed or bool(h & UP)
        i.attack = "attack" in self.pressed
        i.smash = "smash" in self.pressed
        i.grab = "grab" in self.pressed
        i.shield = bool(h & SHIELD)
        self.pressed.clear()
        return i

    def _tick(self):
        if self.game is None:
            self.timer = None
            return False
        try:
            self.game.step(self._input())
        except Exception as e:
            self.game.paused = True
            self.app.log.exception("scene step failed: %s", e)
        self.area.queue_draw()
        return True

    def on_show(self):
        if self.game is None:
            self.refresh_menu()
