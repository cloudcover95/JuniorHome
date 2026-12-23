"""theme: maroon / amber accent palettes layered on the greyscale base.

Protocol: goldend-osai-omega/1

The greyscale base (GTK Adwaita dark: header #292929, sidebar #313131, surface #353535,
text #eeeeec) is not changed. Accent CSS only targets the new additions (header bar,
footer status bar, right control pane, window chips) and the active item of the existing
left nav. accent "off" loads no CSS at all, so the colours are the greyscale base.
Default when neither is set: "goldend".

Selection order: env JH_ACCENT, then <config dir>/accent.json {"accent": name}, then "off".
Palette inventory and contrast ratios: native/theme/PALETTE.md.
"""
from __future__ import annotations

import json
import os

PROTOCOL = "goldend-osai-omega/1"

BASE = {"header": "#292929", "sidebar": "#313131", "surface": "#353535", "text": "#eeeeec",
        "muted": "#a6a6a5", "nav_selected_gtk": "#15539e"}

# Each palette: maroon scale (deep -> light tint), amber scale (deep -> light), roles.
PALETTES = {
    "ember": {
        "title": "ember (launcher --ember + FrameForge emberfall oxblood)",
        "maroon": {"deep": "#3a160e", "fill": "#6a2818", "mid": "#8c3a24", "tint": "#d08a80"},
        "amber": {"deep": "#8a4a22", "mid": "#e07a4a", "main": "#f0b060", "light": "#f6c88a"},
        "header_fill": "#3a160e", "header_rule": "#e07a4a", "nav_active": "#6a2818",
        "nav_active_bar": "#f0b060", "focus": "#f0b060", "warning": "#f0b060",
        "trit_pos": "#f0b060", "trit_zero": "#a6a6a5", "trit_neg": "#d08a80",
        "chip_fill": "#6a2818", "pane_rule": "#6a2818",
    },
    "burgundy": {
        "title": "burgundy (true maroon, hue ~352) + launcher gold",
        "maroon": {"deep": "#2e1218", "fill": "#5e2230", "mid": "#7a2e3c", "tint": "#d99aa0"},
        "amber": {"deep": "#8a6a2a", "mid": "#d9b35a", "main": "#e6c98a", "light": "#f2e0b8"},
        "header_fill": "#2e1218", "header_rule": "#d9b35a", "nav_active": "#5e2230",
        "nav_active_bar": "#d9b35a", "focus": "#d9b35a", "warning": "#e6c98a",
        "trit_pos": "#e6c98a", "trit_zero": "#a6a6a5", "trit_neg": "#d99aa0",
        "chip_fill": "#5e2230", "pane_rule": "#5e2230",
    },
    "goldend": {
        "title": "goldend (JuniorOmega sovereign gold + oxblood), amber-forward",
        "maroon": {"deep": "#3b1416", "fill": "#722f37", "mid": "#8c3a46", "tint": "#d68e95"},
        "amber": {"deep": "#8a7020", "mid": "#d4ad36", "main": "#e6c35c", "light": "#f2dc92"},
        "header_fill": "#3b1416", "header_rule": "#d4ad36", "nav_active": "#722f37",
        "nav_active_bar": "#e6c35c", "focus": "#e6c35c", "warning": "#e6c35c",
        "trit_pos": "#e6c35c", "trit_zero": "#a6a6a5", "trit_neg": "#d68e95",
        "chip_fill": "#722f37", "pane_rule": "#722f37",
    },
}
NAMES = ("off",) + tuple(PALETTES)
DEFAULT = "goldend"  # picked by the owner; "off" stays selectable


def accent_file():
    from jhcore import paths
    return paths.config_dir() / "accent.json"


def current() -> str:
    env = os.environ.get("JH_ACCENT", "").strip().lower()
    if env in NAMES:
        return env
    try:
        name = str(json.loads(accent_file().read_text()).get("accent", "")).lower()
        if name in NAMES:
            return name
    except Exception:
        pass
    return DEFAULT


def save(name: str) -> str:
    name = name if name in NAMES else DEFAULT
    f = accent_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"accent": name, "protocol": PROTOCOL}) + "\n")
    return name


def css(name: str) -> str:
    """Accent CSS for one palette. Empty string for 'off' or unknown names."""
    p = PALETTES.get(name)
    if not p:
        return ""
    t = BASE["text"]
    return f"""
/* accent: {name}. Only new additions and the active nav item. */
headerbar.jh-accent {{ background: {p['header_fill']}; color: {t}; box-shadow: inset 0 -2px {p['header_rule']}; }}
headerbar.jh-accent label.jh-title {{ font-weight: bold; color: {t}; }}
headerbar.jh-accent label.jh-protocol {{ color: {p['amber']['light']}; }}
label.jh-chip {{ background: {p['chip_fill']}; color: {t}; border-radius: 9px; padding: 1px 8px; }}
label.jh-chip.amber {{ background: transparent; color: {p['amber']['main']}; border: 1px solid {p['amber']['mid']}; }}
label.jh-chip.warn {{ background: transparent; color: {p['warning']}; border: 1px solid {p['warning']}; }}
.sidebar.jh-accent row:selected {{ background: {p['nav_active']}; color: {t}; box-shadow: inset 3px 0 {p['nav_active_bar']}; }}
.jh-footer {{ background: {p['header_fill']}; color: {t}; padding: 3px 10px; box-shadow: inset 0 2px {p['header_rule']}; }}
.jh-footer label.dim {{ color: {p['amber']['light']}; }}
.jh-control {{ background: #313131; box-shadow: inset 2px 0 {p['pane_rule']}; }}
.jh-control label.jh-pane-title {{ font-weight: bold; color: {p['amber']['main']}; }}
.jh-control label.jh-section {{ color: {p['amber']['light']}; font-weight: bold; }}
.jh-control button.jh-accent-btn {{ border-color: {p['amber']['mid']}; }}
.jh-control expander title {{ color: {t}; }}
.jh-trit-pos {{ color: {p['trit_pos']}; font-weight: bold; }}
.jh-trit-zero {{ color: {p['trit_zero']}; font-weight: bold; }}
.jh-trit-neg {{ color: {p['trit_neg']}; font-weight: bold; }}
.jh-accent-scope *:focus {{ outline-color: {p['focus']}; }}
"""


# ---- contrast helpers (WCAG 2.x relative luminance) ----
def _lum(h: str) -> float:
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return round((la + 0.05) / (lb + 0.05), 2)
