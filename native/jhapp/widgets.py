"""Small GTK4 widget helpers shared by the screens."""
from __future__ import annotations

import json
import math

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk, Pango  # noqa: E402


def page(title: str, subtitle: str = "") -> tuple[Gtk.Box, Gtk.ScrolledWindow]:
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
    box.set_margin_top(16)
    box.set_margin_bottom(16)
    box.set_margin_start(20)
    box.set_margin_end(20)
    t = Gtk.Label(label=title, xalign=0)
    t.add_css_class("title-1")
    box.append(t)
    if subtitle:
        s = Gtk.Label(label=subtitle, xalign=0, wrap=True)
        s.add_css_class("dim-label")
        box.append(s)
    sw = Gtk.ScrolledWindow()
    sw.set_child(box)
    sw.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
    return box, sw


def label(text: str, css: str | None = None, wrap: bool = True) -> Gtk.Label:
    l = Gtk.Label(label=text, xalign=0, wrap=wrap)
    l.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
    if css:
        l.add_css_class(css)
    return l


def heading(text: str) -> Gtk.Label:
    return label(text, "title-3")


def mono(text: str = "") -> Gtk.TextView:
    tv = Gtk.TextView()
    tv.set_editable(False)
    tv.set_monospace(True)
    tv.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
    tv.get_buffer().set_text(text)
    tv.add_css_class("card")
    return tv


def set_text(tv: Gtk.TextView, text) -> None:
    if not isinstance(text, str):
        text = json.dumps(text, indent=2, default=str)
    tv.get_buffer().set_text(text)


def button(text: str, cb, css: str | None = None) -> Gtk.Button:
    b = Gtk.Button(label=text)
    b.connect("clicked", cb)
    if css:
        b.add_css_class(css)
    return b


def row(*widgets, spacing=8) -> Gtk.Box:
    b = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=spacing)
    for w in widgets:
        b.append(w)
    return b


def combo(items: list[str], active: int = 0) -> Gtk.DropDown:
    d = Gtk.DropDown.new_from_strings(items)
    if items:
        d.set_selected(max(0, min(active, len(items) - 1)))
    return d


def combo_text(d: Gtk.DropDown) -> str:
    m = d.get_model()
    i = d.get_selected()
    if m is None or i == Gtk.INVALID_LIST_POSITION:
        return ""
    return m.get_string(i)


def set_combo_items(d: Gtk.DropDown, items: list[str], keep: str | None = None) -> None:
    d.set_model(Gtk.StringList.new(items))
    if keep in items:
        d.set_selected(items.index(keep))


def table(rows: list[dict], columns: list[str] | None = None) -> Gtk.Grid:
    g = Gtk.Grid(column_spacing=14, row_spacing=4)
    if not rows:
        g.attach(label("(none)"), 0, 0, 1, 1)
        return g
    cols = columns or list(rows[0].keys())
    for j, c in enumerate(cols):
        h = label(str(c), "heading", wrap=False)
        g.attach(h, j, 0, 1, 1)
    for i, r in enumerate(rows, start=1):
        for j, c in enumerate(cols):
            v = r.get(c, "")
            if isinstance(v, float):
                v = f"{v:.2f}"
            elif not isinstance(v, str):
                v = json.dumps(v, default=str) if isinstance(v, (dict, list)) else str(v)
            l = label(v)
            l.set_selectable(True)
            l.set_max_width_chars(60)
            g.attach(l, j, i, 1, 1)
    return g


def clear(container) -> None:
    child = container.get_first_child()
    while child is not None:
        nxt = child.get_next_sibling()
        container.remove(child)
        child = nxt


def hex_rgb(h: str, default=(0.7, 0.7, 0.7)) -> tuple[float, float, float]:
    try:
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except Exception:
        return default


class MeshView(Gtk.DrawingArea):
    """Native cairo renderer for a 3D mesh or point cloud (orthographic, drag to rotate)."""

    def __init__(self, height=380):
        super().__init__()
        self.vertices: list = []
        self.faces: list = []
        self.points: list = []
        self.color = (0.85, 0.5, 0.3)
        self.yaw = 0.6
        self.pitch = -0.25
        self.message = ""
        self.set_content_height(height)
        self.set_hexpand(True)
        self.set_draw_func(self._draw)
        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._drag_begin)
        drag.connect("drag-update", self._drag_update)
        self.add_controller(drag)

    def set_mesh(self, vertices, faces, color=None, message=""):
        self.vertices, self.faces, self.points = list(vertices or []), list(faces or []), []
        if color:
            self.color = tuple(color[:3])
        self.message = message
        self.queue_draw()

    def set_points(self, points, color=None, message=""):
        self.points, self.vertices, self.faces = list(points or []), [], []
        if color:
            self.color = tuple(color[:3])
        self.message = message
        self.queue_draw()

    def _drag_begin(self, g, x, y):
        self._start = (self.yaw, self.pitch)

    def _drag_update(self, g, dx, dy):
        self.yaw = self._start[0] + dx * 0.01
        self.pitch = max(-1.5, min(1.5, self._start[1] + dy * 0.01))
        self.queue_draw()

    def _project(self, pts, w, h):
        if not pts:
            return [], 1.0
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        out = []
        for p in pts:
            x, y, z = float(p[0]), float(p[1]), float(p[2])
            x1 = x * cy + z * sy
            z1 = -x * sy + z * cy
            y1 = y * cp - z1 * sp
            z2 = y * sp + z1 * cp
            out.append((x1, y1, z2))
        xs = [p[0] for p in out]
        ys = [p[1] for p in out]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
        scale = 0.8 * min(w, h) / span
        cx = (max(xs) + min(xs)) / 2
        cyy = (max(ys) + min(ys)) / 2
        return [(w / 2 + (p[0] - cx) * scale, h / 2 - (p[1] - cyy) * scale, p[2]) for p in out], scale

    def _draw(self, area, cr, w, h):
        cr.set_source_rgb(0.08, 0.09, 0.12)
        cr.paint()
        if self.points:
            proj, _ = self._project(self.points, w, h)
            cr.set_source_rgba(*self.color, 0.85)
            for x, y, _ in proj:
                cr.arc(x, y, 1.8, 0, 2 * math.pi)
                cr.fill()
        elif self.vertices and self.faces:
            proj, _ = self._project(self.vertices, w, h)
            tris = []
            for f in self.faces:
                try:
                    a, b, c = proj[f[0]], proj[f[1]], proj[f[2]]
                except (IndexError, TypeError):
                    continue
                tris.append(((a[2] + b[2] + c[2]) / 3, a, b, c))
            tris.sort(key=lambda t: t[0])
            zs = [t[0] for t in tris] or [0]
            zmin, zmax = min(zs), max(zs)
            for z, a, b, c in tris:
                ux, uy = b[0] - a[0], b[1] - a[1]
                vx, vy = c[0] - a[0], c[1] - a[1]
                nz = ux * vy - uy * vx
                shade = 0.45 + 0.55 * ((z - zmin) / (zmax - zmin + 1e-9))
                if nz < 0:
                    shade *= 0.7
                cr.set_source_rgb(*(min(1, ch * shade) for ch in self.color))
                cr.move_to(a[0], a[1])
                cr.line_to(b[0], b[1])
                cr.line_to(c[0], c[1])
                cr.close_path()
                cr.fill()
        else:
            cr.set_source_rgb(0.7, 0.7, 0.7)
            cr.move_to(16, h / 2)
            cr.show_text(self.message or "nothing to draw")
        if self.message and (self.points or self.vertices):
            cr.set_source_rgba(1, 1, 1, 0.7)
            cr.move_to(10, h - 10)
            cr.show_text(self.message)


class Plot(Gtk.DrawingArea):
    """Simple line plot drawn with cairo. series: list of (name, [values], rgb)."""

    def __init__(self, height=240):
        super().__init__()
        self.series: list = []
        self.title = ""
        self.set_content_height(height)
        self.set_hexpand(True)
        self.set_draw_func(self._draw)

    def set_series(self, series, title=""):
        self.series = [(n, [float(v) for v in vals if isinstance(v, (int, float))], c) for n, vals, c in series]
        self.title = title
        self.queue_draw()

    def _draw(self, area, cr, w, h):
        cr.set_source_rgb(0.08, 0.09, 0.12)
        cr.paint()
        vals = [v for _, s, _ in self.series for v in s]
        cr.select_font_face("Sans")
        cr.set_font_size(12)
        if not vals:
            cr.set_source_rgb(0.7, 0.7, 0.7)
            cr.move_to(12, h / 2)
            cr.show_text(self.title or "no data")
            return
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            hi = lo + 1
        pad_l, pad_t, pad_b = 50, 24, 20
        cr.set_source_rgba(1, 1, 1, 0.5)
        cr.move_to(8, 16)
        cr.show_text(self.title)
        for frac in (0, 0.5, 1):
            y = pad_t + (1 - frac) * (h - pad_t - pad_b)
            cr.set_source_rgba(1, 1, 1, 0.12)
            cr.move_to(pad_l, y)
            cr.line_to(w - 10, y)
            cr.stroke()
            cr.set_source_rgba(1, 1, 1, 0.6)
            cr.move_to(4, y + 4)
            cr.show_text(f"{lo + frac * (hi - lo):.3g}")
        lx = pad_l
        for name, s, col in self.series:
            if not s:
                continue
            cr.set_source_rgb(*col)
            n = len(s)
            for i, v in enumerate(s):
                x = pad_l + (w - pad_l - 10) * (i / max(1, n - 1))
                y = pad_t + (1 - (v - lo) / (hi - lo)) * (h - pad_t - pad_b)
                if i == 0:
                    cr.move_to(x, y)
                else:
                    cr.line_to(x, y)
            cr.stroke()
            cr.move_to(lx, h - 6)
            cr.show_text(name)
            lx += 12 + 7 * len(name)
