"""JuniorHome native app: one GTK4 window with a sidebar of native screens.

Protocol: goldend-osai-omega/1
Usage: juniorhome [--screen ID] [--version]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Make sibling packages importable both from a source checkout and from /opt/juniorhome.
_HERE = Path(__file__).resolve().parent          # .../jhapp
_LIB = _HERE.parent                              # .../native or /opt/juniorhome/lib
for p in (str(_LIB), str(_LIB.parent) if (_LIB.parent / "ports").is_dir() else str(_LIB)):
    if p not in sys.path:
        sys.path.insert(0, p)
if (_LIB / "ports").is_dir() and str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

import gi  # noqa: E402

gi.require_version("Gtk", "4.0")
from gi.repository import Gio, GLib, Gtk  # noqa: E402

from jhcore import VERSION, logs, paths, settings as settings_mod, state as state_mod  # noqa: E402
from jhcore.supervisor import InstanceLock, Supervisor  # noqa: E402

APP_ID = "llc.juniorcloud.JuniorHome"

# Optional screen modules (may be absent).
OPTIONAL_SCREEN_MODULES = ("osai_screen", "llm_screen", "agent_screen", "mce_screen")

CSS = b"""
.sidebar { min-width: 190px; }
.sidebar row { padding: 6px 10px; }
label.error { color: #e05050; font-weight: bold; }
"""

NAV = [
    ("home", "Home"),
    ("scene", "Scene"),
    ("builder", "Build a module"),
    ("stonefield", "StoneField"),
    ("avatar", "Avatar"),
    ("omega", "JuniorOmega"),
    ("koirig", "KoiRig"),
    ("prompt", "JuniorLLM Prompt"),
    ("inference", "Inference"),
    ("hardware", "Hardware"),
    ("stock", "JuniorStock paper"),
    ("repos", "Repos"),
    ("climbs_members", "Climbs: Members"),
    ("climbs_waiver", "Climbs: Waiver"),
    ("climbs_checkin", "Climbs: Check-in"),
    ("climbs_sales", "Climbs: Sales"),
    ("settings", "Settings"),
    ("logs", "Logs"),
]


class JuniorHomeApp(Gtk.Application):
    def __init__(self, start_screen: str | None = None):
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.NON_UNIQUE)
        self.start_screen = start_screen
        self.settings, self.settings_problems = settings_mod.load()
        self.log = logs.setup(self.settings["log_max_bytes"], self.settings["log_backups"])
        self.supervisor = Supervisor(self.settings)
        self.screens: dict = {}
        self.nav: list = list(NAV)
        self.optional_errors: dict = {}
        self.lock = InstanceLock()

    def do_activate(self):
        win = self.props.active_window
        if win is not None:
            win.present()
            return
        self.build()

    def build(self):
        from . import builder_screen, scene_screen, screens as S
        self.win = Gtk.ApplicationWindow(application=self, title="JuniorHome")
        self.win.set_default_size(1280, 820)
        header = Gtk.HeaderBar()
        header.set_title_widget(Gtk.Label(label="JuniorHome"))
        self.win.set_titlebar(header)
        self.apply_theme()
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_display(self.win.get_display(), provider,
                                                  Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        def _try_screen(title, factory):
            try:
                return factory()
            except Exception as e:
                self.log.warning("screen %s unavailable: %s", title, e)
                from . import widgets as W
                class _UnavailableScreen(S.Screen):
                    def __init__(self, app):
                        super().__init__(app)
                        box, self.widget = W.page(title, "This screen requires sibling repositories not present in this checkout.")
                        err = W.label(f"Unavailable: {type(e).__name__}: {e}")
                        err.add_css_class("error")
                        box.append(err)
                return _UnavailableScreen(self)

        self.scene = _try_screen("Scene", lambda: scene_screen.SceneScreen(self))
        self.screens = {
            "home": S.HomeScreen(self),
            "scene": self.scene,
            "builder": _try_screen("Build a module", lambda: builder_screen.BuilderScreen(self)),
            "stonefield": S.StoneFieldScreen(self),
            "avatar": S.AvatarScreen(self),
            "omega": S.OmegaScreen(self),
            "koirig": S.KoiRigScreen(self),
            "prompt": S.PromptScreen(self),
            "inference": S.InferenceScreen(self),
            "hardware": S.HardwareScreen(self),
            "stock": S.StockScreen(self),
            "repos": S.ReposScreen(self),
            "climbs_members": S.ClimbsScreen(self, "members"),
            "climbs_waiver": S.ClimbsScreen(self, "waiver"),
            "climbs_checkin": S.ClimbsScreen(self, "checkin"),
            "climbs_sales": S.ClimbsScreen(self, "sales"),
            "settings": S.SettingsScreen(self),
            "logs": S.LogsScreen(self),
        }
        self.load_optional_screens()
        self.stack = Gtk.Stack()
        self.stack.set_transition_type(Gtk.StackTransitionType.NONE)
        for sid, _ in self.nav:
            self.stack.add_named(self.screens[sid].widget, sid)
        self.list = Gtk.ListBox()
        self.list.add_css_class("sidebar")
        self.list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        for sid, title in self.nav:
            row = Gtk.ListBoxRow()
            row.set_child(Gtk.Label(label=title, xalign=0))
            row.screen_id = sid
            self.list.append(row)
        self.list.connect("row-selected", self._on_select)
        side = Gtk.ScrolledWindow()
        side.set_child(self.list)
        side.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        split = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        split.append(side)
        split.append(Gtk.Separator(orientation=Gtk.Orientation.VERTICAL))
        self.stack.set_hexpand(True)
        split.append(self.stack)
        self.win.set_child(split)
        self.win.connect("close-request", self._on_close)
        self.attach_panes()
        initial = self.start_screen
        if not initial:
            st, _ = state_mod.load()
            initial = st.get("last_screen") or "home"
        self.show_screen(initial)
        self.win.present()
        self.log.info("window opened (GTK %d.%d.%d)", Gtk.get_major_version(), Gtk.get_minor_version(),
                      Gtk.get_micro_version())

    def load_optional_screens(self):
        """Add screens from optional files written by other workers (osai_screen, llm_screen).

        A missing file, an import error, or a screen that fails to build must never stop the
        window from opening; the problem is logged and the other screens stay available.
        """
        import importlib
        for modname in OPTIONAL_SCREEN_MODULES:
            try:
                mod = importlib.import_module(f".{modname}", __package__)
            except ModuleNotFoundError as e:
                if e.name in (f"{__package__}.{modname}", modname):
                    continue
                self.optional_errors[modname] = f"{type(e).__name__}: {e}"
                self.log.warning("optional screen %s not loaded: %s", modname, e)
                continue
            except Exception as e:
                self.optional_errors[modname] = f"{type(e).__name__}: {e}"
                self.log.warning("optional screen %s not loaded: %s", modname, e)
                continue
            try:
                added = self._screens_from_module(mod)
            except Exception as e:
                added = []
                self.optional_errors[modname] = f"{type(e).__name__}: {e}"
                self.log.warning("optional screen %s failed to build: %s", modname, e)
            for sid, title, scr in added:
                if sid in self.screens or not hasattr(scr, "widget"):
                    continue
                self.screens[sid] = scr
                # put new screens before Settings
                pos = next((i for i, (s, _) in enumerate(self.nav) if s == "settings"), len(self.nav))
                self.nav.insert(pos, (sid, title))

    def _screens_from_module(self, mod) -> list:
        """Accept a few shapes: register(app) -> list/dict, SCREENS list, or a Screen class."""
        out = []
        res = None
        if callable(getattr(mod, "register", None)):
            res = mod.register(self)
        elif hasattr(mod, "SCREENS"):
            res = mod.SCREENS
        else:
            cls = getattr(mod, "Screen", None) or next(
                (v for k, v in vars(mod).items()
                 if isinstance(v, type) and k.endswith("Screen") and v.__module__ == mod.__name__), None)
            if cls is not None:
                res = [cls(self)]
        if isinstance(res, dict):
            res = [(k, v) for k, v in res.items()]
        for item in res or []:
            if isinstance(item, tuple) and len(item) == 3:
                sid, title, scr = item
            elif isinstance(item, tuple) and len(item) == 2:
                sid, scr = item
                title = getattr(scr, "title", sid)
            else:
                scr = item
                sid = getattr(scr, "id", None) or mod.__name__.rsplit(".", 1)[-1]
                title = getattr(scr, "title", sid)
            if isinstance(scr, type):
                scr = scr(self)
            out.append((str(sid), str(title or sid), scr))
        return out

    def attach_panes(self):
        """Header chips, footer status bar and right control pane (jhapp.panes). Never blocks the window."""
        try:
            from . import panes
            panes.attach(self)
        except Exception as e:
            self.log.warning("panes not attached: %s", e)

    def apply_theme(self):
        st = Gtk.Settings.get_default()
        if st is not None:
            st.set_property("gtk-application-prefer-dark-theme", self.settings.get("theme", "dark") == "dark")

    def _on_select(self, lb, row):
        if row is not None:
            self.show_screen(row.screen_id, select=False)

    def navigate(self, sid: str) -> str:
        return self.show_screen(sid, select=True)

    def show_screen(self, sid: str, select: bool = True):
        if sid not in self.screens:
            sid = "home"
        self.stack.set_visible_child_name(sid)
        if select:
            idx = [s for s, _ in self.nav].index(sid)
            self.list.select_row(self.list.get_row_at_index(idx))
        try:
            self.screens[sid].on_show()
        except Exception as e:
            self.log.exception("screen %s failed: %s", sid, e)
        try:
            state_mod.set_last_screen(sid)
        except Exception as e:
            self.log.warning("could not persist last_screen %s: %s", sid, e)
        if sid == "scene" and hasattr(self.scene, "area"):
            self.scene.area.grab_focus()
        return sid

    def scene_changed(self):
        try:
            self.scene.refresh_menu()
        except Exception as e:
            self.log.exception("scene refresh failed: %s", e)

    def _on_close(self, win):
        self.shutdown_all()
        return False

    def shutdown_all(self):
        try:
            self.supervisor.stop_all()
        finally:
            self.lock.release()
        self.log.info("quit: all services stopped")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="juniorhome", description="JuniorHome native desktop app")
    ap.add_argument("--screen", default=None, help="screen to open first")
    ap.add_argument("--version", action="store_true")
    ap.add_argument("--status", action="store_true", help="print folders and exit")
    a = ap.parse_args(argv)
    if a.version:
        print(f"juniorhome {VERSION}")
        return 0
    paths.ensure_dirs()
    if a.status:
        print(f"juniorhome {VERSION}\nmode: {paths.install_mode()}\nconfig: {paths.config_dir()}\n"
              f"data: {paths.data_dir()}\nstate: {paths.state_dir()}")
        return 0
    log = logs.setup()
    app = JuniorHomeApp(a.screen)
    if not app.lock.acquire():
        log.info("another instance holds the lock (pid %s); exiting", app.lock.owner_pid())
        print("JuniorHome is already running.", file=sys.stderr)
        return 3
    try:
        return app.run([])
    finally:
        app.shutdown_all()


if __name__ == "__main__":
    raise SystemExit(main())
