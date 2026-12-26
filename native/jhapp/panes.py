"""panes: header bar content, footer status bar, right "control" pane.

Protocol: goldend-osai-omega/1

Additive window features for the native JuniorHome app. attach(app) is called once from
main.py after the window is built. Nothing here listens on the network.

The right pane "control" shows the ternary 1.58 suite (JuniorOSai / JuniorLLM kernels via
jhcore.osaibridge -> ports.osai) and the Linux / ARM architecture of this machine. It only
shows values read on this machine; anything missing says "not available". The engine
self-check is never run automatically (button only). system.status is not called either,
because it compiles the C kernels; the kernel build state is read from the files instead.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk, Pango  # noqa: E402

from jhcore import osaibridge, paths  # noqa: E402

from . import theme  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
NA = "not available"
MONITOR_MAX_AGE_S = 60


# ---------------------------------------------------------------- data (no GTK)
def gguf_setting(app) -> str | None:
    try:
        from jhcore import inference
        return inference.gguf_path(app.settings) or None
    except Exception:
        return None


def slot_state(gguf: str | None = None) -> dict:
    ok, r = osaibridge.call("slot", "status", gguf, with_sha=False)
    if ok and isinstance(r, dict):
        return r
    return {"state": NA, "error": str(r)}


def gate_pins() -> dict:
    ok, r = osaibridge.call("system", "gate_state")
    if ok and isinstance(r, dict):
        return r
    return {"error": str(r)}


def cpu_flags(cpuinfo: str = "/proc/cpuinfo") -> set:
    try:
        flags = set()
        for line in Path(cpuinfo).read_text().splitlines():
            k, _, v = line.partition(":")
            if k.strip() in ("flags", "Features"):
                flags.update(v.split())
        return flags
    except Exception:
        return set()


def arch_info() -> dict:
    m = platform.machine() or NA
    flags = cpu_flags()
    if m in ("aarch64", "arm64") or m.startswith("arm"):
        simd = "NEON/ASIMD present" if ({"asimd", "neon"} & flags) else (
            "NEON/ASIMD not listed" if flags else NA)
    elif m in ("x86_64", "amd64"):
        have = [f for f in ("avx2", "avx512f") if f in flags]
        simd = "NEON/ASIMD: n/a on x86_64" + (f" ({', '.join(have)} present)" if have else "")
    else:
        simd = NA
    return {"machine": m, "system": platform.system() or NA, "release": platform.release() or NA,
            "simd": simd, "cpu_count": os.cpu_count()}


def compiler_info() -> dict:
    cc = shutil.which("cc") or shutil.which("gcc")
    cross = shutil.which("aarch64-linux-gnu-gcc")
    return {"c_compiler": cc or "not found", "aarch64_cross": cross or "not found"}


def kernel_build_state() -> dict:
    """Read-only: which C kernel libraries exist. Does not compile."""
    out = {}
    d = paths.data_dir() / "osai" / "lib"
    for n in ("bitplane", "i2s_pack"):
        so = d / f"lib{n}.so"
        out[f"lib{n}.so (app data)"] = "built" if so.is_file() else "not built"
    try:
        from jhcore import paths as _p
        llm = _p.repos_root() / "JuniorLLM" / "rails" / "linux"
        out["JuniorLLM rails/linux/libjunior_bitplane.so"] = "present" if (llm / "libjunior_bitplane.so").is_file() else "missing"
        for n in ("bitplane.c", "i2s_pack.c"):
            out[f"JuniorLLM rails/linux/{n}"] = "present" if (llm / n).is_file() else "missing"
    except Exception as e:
        out["repo kernels"] = f"{NA} ({type(e).__name__})"
    return out


def kernel_files() -> list:
    ok = osaibridge.module("config")
    if ok is None:
        return []
    try:
        llm = ok.repo("JuniorLLM")
    except Exception:
        return []
    rows = []
    for rel, what in (("junior_bitnet/i2s.py", "I2_S pack/unpack"), ("junior_bitnet/bitlinear.py", "BitLinear"),
                      ("junior_osai/kernels/bitplane.py", "bit-plane matvec (numpy)"),
                      ("junior_osai/kernels/front.py", "float -> ternary front"),
                      ("junior_osai/kernels/stack.py", "layer pick t0/t1/t2")):
        rows.append((f"{what}", "present" if llm is not None and (llm / rel).is_file() else
                     ("JuniorLLM repo missing" if llm is None else "missing")))
    return rows


def monitor_candidates() -> list:
    env = os.environ.get("JH_MONITOR_JSON", "").strip()
    c = [Path(env)] if env else []
    try:
        c.append(paths.repos_root().parent / "monitor" / "data" / "latest.json")
    except Exception:
        pass
    return c


def monitor_state(now: float | None = None) -> dict:
    now = time.time() if now is None else now
    for p in monitor_candidates():
        try:
            if not p.is_file():
                continue
            d = json.loads(p.read_text())
            age = now - float(d.get("epoch", 0))
            if age > MONITOR_MAX_AGE_S:
                return {"on": False, "text": f"monitor stale ({int(age)} s old)", "path": str(p)}
            cpu = d.get("cpu_total_pct")
            mem = (d.get("mem") or {}).get("used_pct")
            if cpu is None or mem is None:
                return {"on": False, "text": "monitor data incomplete", "path": str(p)}
            return {"on": True, "cpu": cpu, "mem": mem, "path": str(p),
                    "text": f"cpu {cpu:.1f}%  mem {mem:.1f}%"}
        except Exception as e:
            return {"on": False, "text": f"monitor unreadable ({type(e).__name__})", "path": str(p)}
    return {"on": False, "text": "monitor off"}


def pins_text(g: dict) -> str:
    d = g.get("defaults") if isinstance(g, dict) else None
    if not isinstance(d, dict):
        return f"pins {NA}"
    locks = g.get("hard_locks_hold")
    return ("paper " + str(d.get("paper")).lower() + ", model_pull " + str(d.get("model_pull")).lower()
            + ", mint " + str(d.get("mint")).lower()
            + " | hard locks " + ({True: "hold", False: "FAIL"}.get(locks, NA)))


def gate_text(g: dict) -> str:
    og = g.get("osai_gate") if isinstance(g, dict) else None
    if isinstance(og, dict) and "ok" in og:
        return "ok" if og.get("ok") else "not ok"
    if isinstance(g, dict) and g.get("osai_gate_error"):
        return NA
    return NA


# ---------------------------------------------------------------- widgets
def _label(text, css=None, x=0.0):
    l = Gtk.Label(label=text, xalign=x)
    l.set_ellipsize(3)  # Pango.EllipsizeMode.END
    if css:
        l.add_css_class(css)
    return l


class Chrome:
    def __init__(self, app):
        self.app = app
        self.accent = theme.current()
        self.provider = Gtk.CssProvider()
        self.timer = None

    # ---- header
    def build_header(self, header):
        self.header = header
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        box.append(_label("JuniorHome", "jh-title"))
        self.protocol_lbl = _label(PROTOCOL, "jh-protocol")
        box.append(self.protocol_lbl)
        box.append(_label("127.0.0.1", "jh-chip"))
        box.append(_label("paper", "jh-chip amber"))
        self.slot_chip = _label("model slot: ...", "jh-chip")
        box.append(self.slot_chip)
        header.set_title_widget(box)

        self.accent_dd = Gtk.DropDown.new_from_strings(["accent: off"] + [f"accent: {n}" for n in theme.PALETTES])
        self.accent_dd.set_selected(theme.NAMES.index(self.accent))
        self.accent_dd.set_tooltip_text("maroon / amber accent for the new window features")
        self.accent_dd.connect("notify::selected", self._on_accent)
        header.pack_end(self.accent_dd)
        self.toggle = Gtk.ToggleButton(label="control")
        self.toggle.set_tooltip_text("show or hide the right control pane")
        self.toggle.connect("toggled", self._on_toggle)
        header.pack_end(self.toggle)

    def _on_accent(self, dd, _pspec):
        name = theme.NAMES[dd.get_selected()]
        self.set_accent(name)
        try:
            theme.save(name)
        except Exception as e:
            self.app.log.warning("accent not saved: %s", e)

    def set_accent(self, name):
        self.accent = name if name in theme.NAMES else "off"
        css = theme.css(self.accent)
        self.provider.load_from_data(css.encode())
        on = bool(css)
        for w, cls in ((self.header, "jh-accent"), (self.app.list, "jh-accent"),
                       (self.footer, "jh-footer"), (self.pane, "jh-control")):
            (w.add_css_class if on else w.remove_css_class)(cls)
        (self.app.win.add_css_class if on else self.app.win.remove_css_class)("jh-accent-scope")

    # ---- footer
    def build_footer(self):
        self.footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
        self.f_loop = _label("loopback 127.0.0.1")
        self.f_pins = _label("pins ...")
        self.f_gate = _label("gate ...")
        self.f_mon = _label("monitor ...")
        self.f_screen = _label("", "dim", 1.0)
        self.f_screen.set_hexpand(True)
        for w in (self.f_loop, self.f_pins, self.f_gate, self.f_mon, self.f_screen):
            self.footer.append(w)
        return self.footer

    # ---- right pane
    def build_pane(self):
        self.pane = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.pane.set_size_request(300, -1)
        for m in ("top", "bottom", "start", "end"):
            getattr(self.pane, f"set_margin_{m}")(8)
        self.pane.append(_label("JuniorHome central control", "jh-pane-title"))
        self.pane.append(_label("ternary 1.58 + linux / arm suite", "dim-label"))

        btns = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        b1 = Gtk.Button(label="refresh")
        b1.connect("clicked", lambda b: self.refresh())
        self.check_btn = Gtk.Button(label="run engine self-check")
        self.check_btn.add_css_class("jh-accent-btn")
        self.check_btn.connect("clicked", lambda b: self.self_check())
        btns.append(b1)
        btns.append(self.check_btn)
        self.pane.append(btns)
        self.check_out = Gtk.Label(label="self-check not run", xalign=0, wrap=True)
        self.check_out.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.check_out.set_max_width_chars(30)
        self.check_out.set_selectable(True)
        self.pane.append(self.check_out)

        self.sections = {}
        for key, title in (("slot", "model slot"), ("ternary", "ternary 1.58 suite"),
                           ("build", "kernel build state"), ("arch", "linux / arm architecture"),
                           ("gate", "pins / gate")):
            exp = Gtk.Expander(label=title)
            exp.set_expanded(True)
            body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            exp.set_child(body)
            self.sections[key] = body
            self.pane.append(exp)

        # ternary legend: +1 / 0 / -1 colour coding of the active accent
        leg = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        for t, c in (("+1", "jh-trit-pos"), ("0", "jh-trit-zero"), ("-1", "jh-trit-neg")):
            leg.append(_label(t, c))
        leg.prepend(_label("trit coding:", "dim-label"))
        self.pane.append(leg)

        sw = Gtk.ScrolledWindow()
        sw.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        sw.set_overlay_scrolling(False)  # always show the scrollbar so the pane is visibly scrollable
        sw.set_vexpand(True)
        self.pane_scroll = sw
        sw.set_child(self.pane)
        self.revealer = Gtk.Revealer()
        self.revealer.set_transition_type(Gtk.RevealerTransitionType.SLIDE_LEFT)
        self.revealer.set_child(sw)
        self.revealer.set_reveal_child(False)
        self.pane_sep = Gtk.Separator(orientation=Gtk.Orientation.VERTICAL)
        self.pane_sep.set_visible(False)
        return self.revealer

    def _on_toggle(self, b):
        on = b.get_active()
        self.revealer.set_reveal_child(on)
        self.pane_sep.set_visible(on)
        if on:
            self.refresh()

    @staticmethod
    def _fill(box, rows):
        child = box.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            box.remove(child)
            child = nxt
        for k, v in rows:
            l = Gtk.Label(xalign=0, wrap=True)
            l.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            l.set_max_width_chars(30)
            l.set_text(f"{k}: {v}" if k else str(v))
            l.set_selectable(True)
            box.append(l)

    # ---- refresh (background thread for the osai reads)
    def refresh(self):
        from . import screens as S
        gguf = gguf_setting(self.app)
        self.f_mon.set_text(monitor_state()["text"])

        def work():
            return {"slot": slot_state(gguf), "gate": gate_pins(), "kernels": kernel_files(),
                    "build": kernel_build_state(), "arch": arch_info(), "cc": compiler_info(),
                    "core": osaibridge.location()}

        def done(d):
            if not isinstance(d, dict) or "slot" not in d:
                self.check_out.set_text(f"status failed: {d}")
                return
            slot = d["slot"]
            st = slot.get("state", NA)
            self.slot_chip.set_text(f"model slot: {st}")
            self._fill(self.sections["slot"], [("state", st), ("path", slot.get("path") or "none"),
                                               ("runtime", "found" if (slot.get("runtime") or {}).get("found") else "not found"),
                                               ("target", slot.get("target", NA))]
                       + ([("error", slot["error"])] if slot.get("error") else []))
            krows = [("module core", d["core"])] + list(d["kernels"]) if d["kernels"] else [("kernels", NA)]
            self._fill(self.sections["ternary"], krows)
            self._fill(self.sections["build"], list(d["build"].items()))
            a, c = d["arch"], d["cc"]
            self._fill(self.sections["arch"], [("machine", a["machine"]), ("os", f"{a['system']} {a['release']}"),
                                               ("cpus", a["cpu_count"]), ("simd", a["simd"]),
                                               ("c compiler", c["c_compiler"]),
                                               ("aarch64 cross compiler", c["aarch64_cross"])])
            g = d["gate"]
            self._fill(self.sections["gate"], [("pins", pins_text(g)), ("gate", gate_text(g))]
                       + ([("error", g["error"])] if g.get("error") else []))
            self.f_pins.set_text(pins_text(g))
            self.f_gate.set_text("osai gate: " + gate_text(g))

        S.run_bg(work, done)

    def self_check(self):
        from . import screens as S
        self.check_btn.set_sensitive(False)
        self.check_out.set_text("running engine self-check...")

        def done(res):
            self.check_btn.set_sensitive(True)
            ok, r = res if isinstance(res, tuple) else (False, res)
            if not ok or not isinstance(r, dict):
                self.check_out.set_text(f"self-check failed: {r}")
                return
            if r.get("error"):
                self.check_out.set_text(f"self-check error: {r['error']}")
                return
            checks = r.get("checks") or {}
            lines = [f"self-check: {'all checks passed' if r.get('ok') else 'a check failed'}"]
            for n, c in checks.items():
                v = c.get("ok") if isinstance(c, dict) else c
                lines.append(f"  {n}: " + {True: "pass", False: "FAIL", None: "not built"}.get(v, str(v)))
            if r.get("errors"):
                lines.append("errors: " + json.dumps(r["errors"])[:300])
            self.check_out.set_text("\n".join(lines))

        S.run_bg(lambda: osaibridge.call("engine", "self_check"), done)

    def tick(self):
        self.f_mon.set_text(monitor_state()["text"])
        try:
            sid = self.app.stack.get_visible_child_name()
            title = dict(self.app.nav).get(sid, sid)
            self.f_screen.set_text(f"screen: {title}")
        except Exception:
            pass
        return True


def attach(app):
    """Add header content, footer and the right control pane to an already built window."""
    ch = Chrome(app)
    header = app.win.get_titlebar()
    split = app.win.get_child()
    revealer = ch.build_pane()
    split.append(ch.pane_sep)
    split.append(revealer)
    footer = ch.build_footer()
    outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    app.win.set_child(None)
    split.set_vexpand(True)
    outer.append(split)
    outer.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))
    outer.append(footer)
    app.win.set_child(outer)
    if isinstance(header, Gtk.HeaderBar):
        ch.build_header(header)
    display = app.win.get_display()
    Gtk.StyleContext.add_provider_for_display(display, ch.provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1)
    ch.set_accent(ch.accent)
    app.chrome = ch
    ch.refresh()
    ch.tick()
    ch.timer = GLib.timeout_add_seconds(5, ch.tick)
    return ch
