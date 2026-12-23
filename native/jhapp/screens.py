"""Native GTK4 screens for JuniorHome (everything except Scene and the module builder)."""
from __future__ import annotations

import json
import platform
import threading
from datetime import datetime

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402

from jhcore import VERSION, climbs, flagstaff, inference, logs, modules_local, osaibridge, paths, settings as settings_mod, state as state_mod

from . import widgets as W


def run_bg(fn, done):
    """Run fn in a thread; call done(result) on the GTK main loop."""
    def work():
        try:
            res = fn()
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {e}"}
        GLib.idle_add(lambda: (done(res), False)[1])
    threading.Thread(target=work, daemon=True).start()


class Screen:
    id = ""
    title = ""

    def __init__(self, app):
        self.app = app

    def on_show(self):
        pass


# ---------------- Home ----------------
class HomeScreen(Screen):
    id, title = "home", "Home"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("JuniorHome", "Standalone native Linux app. Local core, loopback only, works offline.")
        self.summary = W.label("")
        box.append(self.summary)
        self.flagstaff_lbl = W.label("", "title-3")
        box.append(self.flagstaff_lbl)
        self.history_lbl = W.label("")
        box.append(self.history_lbl)
        box.append(W.heading("Modules"))
        self.modbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        box.append(self.modbox)
        box.append(W.heading("Local services"))
        self.svc = W.label("")
        box.append(self.svc)
        box.append(W.row(W.button("Refresh", lambda b: self.on_show())))

    def on_show(self):
        fs = state_mod.safe_call(flagstaff.evaluate)
        if fs["ok"]:
            r = fs["value"]
            self.flagstaff_lbl.set_text(f"Flagstaff 6-vote: {r['status']} ({r['passed']}/{r['total']})")
        else:
            self.flagstaff_lbl.set_text(f"Flagstaff check error: {fs['error']}")
        runs = state_mod.safe_call(state_mod.recent_runs, 5)
        if runs["ok"] and runs["value"]:
            latest = runs["value"][0]
            self.history_lbl.set_text(f"Recent local runs: {len(runs['value'])} (latest: {latest.get('kind')} - {latest.get('summary')})")
        else:
            self.history_lbl.set_text("No module runs recorded yet. Open Scene, StoneField, or KoiRig to run a check.")
        scene_note = "unavailable"
        try:
            from ports.scene import data as sd
            c = sd.Content()
            scene_note = (f"{len(c.fighter_ids())} fighters, {len(c.stages)} stages, "
                          f"{len([m for m in c.user_modules if m['enabled']])} enabled user modules")
        except Exception as e:
            scene_note = f"unavailable ({type(e).__name__}: {e})"
        inf = inference.status(self.app.settings)
        try:
            cc = climbs.Climbs().counts()
        except Exception as e:
            cc = {"error": str(e)}
        self.summary.set_text(
            f"Version {VERSION}   |   running from: {paths.install_mode()}   |   protocol goldend-osai-omega/1\n"
            f"Data: {paths.data_dir()}\nConfig: {paths.config_dir()}\nLogs: {paths.log_dir()}\n"
            f"Scene content: {scene_note}\n"
            f"Inference: {inf['status']}   |   JuniorClimbs records: {cc}\n"
            f"Local core: {osaibridge.location()}")
        W.clear(self.modbox)
        checks = [
            ("StoneField", lambda: modules_local.stonefield_status()["status"]),
            ("KoiRig", lambda: "works" if "route" in modules_local.koirig_route("land", "filter") else "broken"),
            ("Hardware detection", lambda: modules_local.hardware_status()["status"]),
            ("JuniorOmega visuals", lambda: "available" if osaibridge.call("omega", "overview")[0] else "not available yet"),
            ("JuniorLLM prompts", lambda: "available" if osaibridge.call("prompts", "templates")[0] else "not available yet"),
            ("JuniorStock paper research", lambda: "available" if osaibridge.call("stock", "known_problems")[0] else "not available yet"),
            ("Repo catalogue", lambda: "available" if osaibridge.call("catalogue", "catalogue")[0] else "not available yet"),
        ]
        for name, fn in checks:
            try:
                st = fn()
            except Exception as e:
                st = f"error: {e}"
            self.modbox.append(W.label(f"{name}: {st}"))
        svcs = self.app.supervisor.status()
        self.svc.set_text("\n".join(f"{s['label']}: {s['state']}" for s in svcs) if svcs else
                          "No background services are needed: every module runs in this process.")


# ---------------- StoneField ----------------
class StoneFieldScreen(Screen):
    id, title = "stonefield", "StoneField"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("StoneField", "Climbing gym field module (packs/stonefield/field.py), called in-process. "
                                                "Inputs are values you choose; output is computed by the repo code.")
        self.status = W.label("")
        box.append(self.status)
        grid = Gtk.Grid(column_spacing=10, row_spacing=6)
        self.spins = {}
        for i, (k, d) in enumerate((("hold_wear", 0.4), ("traffic", 0.2), ("lidar", 0.6))):
            s = Gtk.SpinButton.new_with_range(0, 1, 0.01)
            s.set_digits(2)
            s.set_value(d)
            self.spins[k] = s
            grid.attach(W.label(k), 0, i, 1, 1)
            grid.attach(s, 1, i, 1, 1)
        box.append(grid)
        box.append(W.row(W.button("Run tick", lambda b: self.run(), "suggested-action")))
        self.out = W.mono()
        box.append(self.out)
        box.append(W.heading("Hold wear sweep (simulated input sweep, computed by repo code)"))
        self.plot = W.Plot()
        box.append(self.plot)

    def run(self):
        v = {k: s.get_value() for k, s in self.spins.items()}
        W.set_text(self.out, modules_local.stonefield_tick(v["hold_wear"], v["traffic"], v["lidar"]))

    def on_show(self):
        self.status.set_text("Status: " + modules_local.stonefield_status()["status"])
        self.run()
        xs = [i / 20 for i in range(21)]
        margin, trit = [], []
        for x in xs:
            r = modules_local.stonefield_tick(x, 0.2, 0.6)
            env = r.get("envelope", {}) if isinstance(r, dict) else {}
            margin.append(env.get("margin", 0) if isinstance(env, dict) else 0)
            trit.append(env.get("trit", 0) if isinstance(env, dict) else 0)
        self.plot.set_series([("margin", margin, (0.4, 0.8, 1.0)), ("trit", trit, (1.0, 0.6, 0.3))],
                             "hold_wear 0..1 -> envelope margin / trit")


# ---------------- Avatar ----------------
class AvatarScreen(Screen):
    id, title = "avatar", "Avatar"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("Avatar", "Cub, the local box avatar from the FrameForge skin catalogue. Drawn natively with cairo; drag to rotate.")
        self.view = W.MeshView(420)
        box.append(self.view)
        self.info = W.mono()
        box.append(self.info)

    def on_show(self):
        ok, m = osaibridge.call("omega", "cub_mesh")
        if not ok or not isinstance(m, dict) or not m.get("vertices"):
            local = modules_local.cub_mesh()
            if local.get("vertices"):
                m = local
        if "vertices" in m:
            self.view.set_mesh(m["vertices"], m.get("faces", []), m.get("baseColorFactor"), "drag to rotate")
        W.set_text(self.info, m)


# ---------------- JuniorOmega ----------------
class OmegaScreen(Screen):
    id, title = "omega", "JuniorOmega"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("JuniorOmega", "Visual layer from the local core (ports.osai.omega), drawn natively.")
        self.view = W.MeshView(400)
        box.append(self.view)
        self.kind = W.combo(["ellipsoid", "torus", "sphere"])
        box.append(W.row(W.label("Synthetic mesh:"), self.kind,
                         W.button("Show synthetic (labelled test data)", lambda b: self.synthetic()),
                         W.button("Send synthetic to local receiver", lambda b: self.send()),
                         W.button("CAD bracket mesh", lambda b: self.cad())))
        self.plot = W.Plot(200)
        box.append(self.plot)
        box.append(W.button("Plot StoneField series", lambda b: self.series()))
        self.info = W.mono()
        box.append(self.info)

    def _na(self, msg):
        self.view.set_mesh([], [], message="not available yet")
        W.set_text(self.info, str(msg))

    def on_show(self):
        ok, ov = osaibridge.call("omega", "overview")
        if not ok:
            return self._na(ov)
        W.set_text(self.info, ov)
        self.cad()

    def synthetic(self):
        kind = W.combo_text(self.kind)
        ok, pts = osaibridge.call("omega", "synthetic_mesh", kind)
        if not ok:
            return self._na(pts)
        self.view.set_points(pts, (0.5, 0.8, 1.0), f"synthetic test data: {kind}")

    def send(self):
        kind = W.combo_text(self.kind)
        W.set_text(self.info, "sending...")

        def done(r):
            if isinstance(r, dict) and r.get("points"):
                self.view.set_points(r["points"], (1.0, 0.8, 0.4), f"{r.get('label', 'synthetic test data')}")
            W.set_text(self.info, {k: v for k, v in r.items() if k != "points"} if isinstance(r, dict) else r)
        run_bg(lambda: (lambda t: t[1])(osaibridge.call("omega", "send_synthetic", kind)), done)

    def cad(self):
        ok, m = osaibridge.call("omega", "cad_box")
        if not ok or not isinstance(m, dict) or "vertices" not in m:
            return self._na(m if not ok else m)
        self.view.set_mesh(m["vertices"], m.get("faces", []), (0.7, 0.75, 0.8), m.get("label", "cad"))

    def series(self):
        ok, s = osaibridge.call("omega", "stonefield_series", 21)
        if not ok:
            return W.set_text(self.info, s)
        rows = s.get("rows", [])
        self.plot.set_series([("hold_wear", [r.get("hold_wear", 0) for r in rows], (0.4, 0.8, 1.0)),
                              ("margin", [r.get("margin") or 0 for r in rows], (1.0, 0.6, 0.3)),
                              ("trit", [r.get("trit") or 0 for r in rows], (0.6, 1.0, 0.5))],
                             s.get("inputs_note", "StoneField series"))
        W.set_text(self.info, {k: v for k, v in s.items() if k != "rows"})


# ---------------- KoiRig ----------------
class KoiRigScreen(Screen):
    id, title = "koirig", "KoiRig"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("KoiRig", "Deck-control / automation router (web3node/koirig.py). Read-only routing check.")
        names = modules_local.koirig_names()
        self.kind = W.combo(["land", "sea"])
        self.name = W.combo(sorted(set(names["land"]) | set(names["sea"])) or ["filter"])
        box.append(W.row(W.label("Side:"), self.kind, W.label("Name:"), self.name,
                         W.button("Route", lambda b: self.run(), "suggested-action")))
        self.out = W.mono()
        box.append(self.out)

    def run(self):
        W.set_text(self.out, modules_local.koirig_route(W.combo_text(self.kind), W.combo_text(self.name)))

    def on_show(self):
        self.run()


# ---------------- Prompt ----------------
class PromptScreen(Screen):
    id, title = "prompt", "JuniorLLM Prompt"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("JuniorLLM Prompt", "Pick a prompt or role, edit it, preview exactly what is sent, save it, "
                                                      "and run it through JuniorLLM routing and guardrails.")
        self.na = W.label("")
        box.append(self.na)
        self.templates = []
        self.tpl = W.combo(["(loading)"])
        self.tpl.connect("notify::selected", lambda *a: self.pick())
        self.saved = W.combo(["(none)"])
        box.append(W.row(W.label("Template:"), self.tpl, W.label("Saved:"), self.saved,
                         W.button("Load saved", lambda b: self.load_saved())))
        self.body = Gtk.TextView()
        self.body.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.body.set_size_request(-1, 160)
        fr = Gtk.Frame()
        fr.set_child(self.body)
        box.append(fr)
        self.vars = Gtk.Entry()
        self.vars.set_placeholder_text('values as JSON, e.g. {"name": "Ada"}')
        self.name = Gtk.Entry()
        self.name.set_placeholder_text("name to save as")
        box.append(W.row(W.label("Values:"), self.vars))
        box.append(W.row(W.button("Preview", lambda b: self.preview()), W.button("Check guardrails", lambda b: self.rails()),
                         self.name, W.button("Save", lambda b: self.save()),
                         W.button("Send", lambda b: self.send(), "suggested-action")))
        self.status = W.label("")
        box.append(self.status)
        box.append(W.heading("Preview / result"))
        self.out = W.mono()
        box.append(self.out)

    def _body(self):
        b = self.body.get_buffer()
        return b.get_text(b.get_start_iter(), b.get_end_iter(), True)

    def _values(self):
        t = self.vars.get_text().strip()
        if not t:
            return {}
        try:
            v = json.loads(t)
            return v if isinstance(v, dict) else {}
        except Exception:
            self.status.set_text("Values must be a JSON object; ignoring them.")
            return {}

    def on_show(self):
        ok, t = osaibridge.call("prompts", "templates")
        if not ok:
            self.na.set_text(f"Prompt tools {t}.")
            return
        self.na.set_text("")
        self.templates = t if isinstance(t, list) else []
        W.set_combo_items(self.tpl, [x.get("name", x.get("id", "?")) for x in self.templates] or ["(none)"])
        self.refresh_saved()
        st = inference.status(self.app.settings)
        self.status.set_text(f"Inference: {st['status']}")

    def refresh_saved(self):
        ok, s = osaibridge.call("prompts", "list_saved")
        names = [x.get("name") for x in s] if ok and isinstance(s, list) else []
        W.set_combo_items(self.saved, names or ["(none)"])

    def pick(self):
        i = self.tpl.get_selected()
        if 0 <= i < len(self.templates):
            self.body.get_buffer().set_text(self.templates[i].get("body", ""))

    def load_saved(self):
        n = W.combo_text(self.saved)
        if not n or n == "(none)":
            return
        ok, d = osaibridge.call("prompts", "load", n)
        if ok and isinstance(d, dict) and "body" in d:
            self.body.get_buffer().set_text(d["body"])
            self.vars.set_text(json.dumps(d.get("values") or {}))
        else:
            self.status.set_text(f"Could not load {n}: {d}")

    def preview(self):
        ok, r = osaibridge.call("prompts", "render", self._body(), self._values())
        W.set_text(self.out, r if ok else f"not available yet: {r}")

    def rails(self):
        ok, r = osaibridge.call("prompts", "rails", self._body())
        W.set_text(self.out, r if ok else f"not available yet: {r}")

    def save(self):
        n = self.name.get_text().strip()
        if not n:
            return self.status.set_text("Type a name to save as.")
        tid = ""
        i = self.tpl.get_selected()
        if 0 <= i < len(self.templates):
            tid = self.templates[i].get("id", "")
        ok, r = osaibridge.call("prompts", "save", n, self._body(), self._values(), tid)
        self.status.set_text(f"Saved {n}." if ok and isinstance(r, dict) and r.get("saved") else f"Not saved: {r}")
        self.refresh_saved()

    def send(self):
        st = inference.status(self.app.settings)
        url = st["ollama"]["url"]
        gguf = inference.gguf_path(self.app.settings) or None
        body, vals = self._body(), self._values()
        W.set_text(self.out, "working...")

        def done(r):
            if isinstance(r, dict):
                lines = [f"Result: {r.get('result', '')}"]
                if r.get("answer") is not None:
                    lines.append(f"Answer (from {r.get('answered_by')}):\n{r['answer']}")
                lines.append("Sent text:\n" + str(r.get("sent_text", r.get("final_prompt", ""))))
                W.set_text(self.out, "\n\n".join(lines))
            else:
                W.set_text(self.out, f"not available yet: {r}")
        run_bg(lambda: osaibridge.call("prompts", "send", body, vals, "chat", url, gguf)[1], done)


# ---------------- Inference ----------------
class InferenceScreen(Screen):
    id, title = "inference", "Inference"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("Inference", "Local models only: your own Ollama on 127.0.0.1 or a GGUF file you set. "
                                               "JuniorHome never downloads models.")
        self.big = W.label("", "title-2")
        box.append(self.big)
        self.out = W.mono()
        box.append(self.out)
        box.append(W.row(
            W.button("Check again", lambda b: self.on_show()),
            W.button("Open Settings", lambda b: self.app.navigate("settings"), "suggested-action"),
        ))

    def on_show(self):
        res = state_mod.safe_call(inference.status, self.app.settings)
        if not res["ok"]:
            self.big.set_text(f"Inference check error: {res['error']}")
            W.set_text(self.out, res)
            return
        st = res["value"]
        self.big.set_text(st["status"] if st["status"] == "model connected" else
                          "no model connected - set your Ollama URL or JUNIOR_GGUF in Settings")
        W.set_text(self.out, st)


# ---------------- Hardware ----------------
class HardwareScreen(Screen):
    id, title = "hardware", "Hardware"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("Hardware", "Read-only detection of this machine and JuniorCloud devices.")
        self.out = W.mono()
        box.append(self.out)
        box.append(W.button("Refresh", lambda b: self.on_show()))

    def on_show(self):
        res = state_mod.safe_call(modules_local.hardware_status)
        W.set_text(self.out, res["value"] if res["ok"] else {"error": res["error"]})


# ---------------- JuniorStock ----------------
class StockScreen(Screen):
    id, title = "stock", "JuniorStock paper"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("JuniorStock paper research", "Paper mode only. No broker, no credentials, no orders. "
                                                                "Prices are SIMULATED unless labelled otherwise.")
        self.banner = W.label("", "title-3")
        box.append(self.banner)
        self.plot = W.Plot(280)
        box.append(self.plot)
        self.ind = W.Plot(200)
        box.append(self.ind)
        box.append(W.button("Run research", lambda b: self.on_show()))
        self.out = W.mono()
        box.append(self.out)

    def on_show(self):
        ok, r = osaibridge.call("stock", "research")
        if not ok:
            self.banner.set_text(f"JuniorStock research {r}")
            self.plot.set_series([], "not available yet")
            return
        self.banner.set_text(f"{r.get('label', 'SIMULATED')} data - {r.get('data_note', '')}")
        prices = r.get("prices", {})
        self.plot.set_series([("close (simulated)", prices.get("closes", []), (0.4, 0.8, 1.0))], "Simulated closes")
        inds = r.get("indicators", {})
        series = []
        palette = [(1, 0.6, 0.3), (0.6, 1, 0.5), (1, 0.4, 0.6), (0.8, 0.8, 0.3)]
        for i, (n, d) in enumerate(list(inds.items())[:4]):
            series.append((n, d.get("trits", []), palette[i % 4]))
        self.ind.set_series(series, "Indicator trits (-1, 0, 1)")
        W.set_text(self.out, {"mode": r.get("mode"), "indicators": list(inds), "errors": r.get("errors"),
                              "known_problems": r.get("known_problems"), "risk_source": (r.get("risk") or {}).get("source")})


# ---------------- Repos ----------------
class ReposScreen(Screen):
    id, title = "repos", "Repos"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("Repos", "Catalogue of the JuniorCloud repositories known to the local core.")
        box.append(W.button("Refresh", lambda b: self.load(True)))
        self.note = W.label("")
        box.append(self.note)
        self.tbl = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.append(self.tbl)

    def load(self, refresh=False):
        res = state_mod.safe_call(osaibridge.call, "catalogue", "catalogue", refresh)
        W.clear(self.tbl)
        if not res["ok"]:
            self.note.set_text(f"Repo catalogue error: {res['error']}")
            return
        ok, c = res["value"]
        if not ok:
            self.note.set_text(f"Repo catalogue {c}")
            return
        repos = c.get("repos", [])
        if not repos:
            self.note.set_text("No repositories found under JH_REPOS. Click Refresh after cloning sibling repos.")
            return
        self.note.set_text(f"{len(repos)} repos. {c.get('note', '')}")
        self.tbl.append(W.table(repos, ["repo", "what", "commit", "branch", "runs_here"]))

    def on_show(self):
        self.load(False)


# ---------------- Settings ----------------
class SettingsScreen(Screen):
    id, title = "settings", "Settings"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("Settings", f"Saved in {settings_mod.settings_file()}")
        grid = Gtk.Grid(column_spacing=10, row_spacing=8)
        self.ollama = Gtk.Entry(hexpand=True)
        self.gguf = Gtk.Entry(hexpand=True)
        self.theme = W.combo(["dark", "light"])
        self.rlimit = Gtk.SpinButton.new_with_range(0, 20, 1)
        for i, (t, w) in enumerate((("Ollama URL (loopback only)", self.ollama), ("GGUF file path (JUNIOR_GGUF)", self.gguf),
                                    ("Theme", self.theme), ("Service restart limit", self.rlimit))):
            grid.attach(W.label(t), 0, i, 1, 1)
            grid.attach(w, 1, i, 1, 1)
        box.append(grid)
        self.msg = W.label("")
        box.append(W.row(W.button("Save", lambda b: self.save(), "suggested-action"), self.msg))
        box.append(W.label("Models are never downloaded. Only loopback (127.0.0.1) Ollama URLs are used."))

    def on_show(self):
        s = self.app.settings
        self.ollama.set_text(s.get("ollama_url", ""))
        self.gguf.set_text(s.get("gguf_path", ""))
        self.theme.set_selected(0 if s.get("theme") == "dark" else 1)
        self.rlimit.set_value(s.get("restart_limit", 3))

    def save(self):
        url = self.ollama.get_text().strip()
        if not inference.is_loopback(url):
            self.msg.set_text("Not saved: the Ollama URL must be http://127.0.0.1:<port> (loopback only).")
            return
        s = dict(self.app.settings)
        s.update(ollama_url=url, gguf_path=self.gguf.get_text().strip(), theme=W.combo_text(self.theme),
                 restart_limit=int(self.rlimit.get_value()))
        self.app.settings = settings_mod.save(s)
        self.app.apply_theme()
        from jhcore import gate
        gate.record("settings.save", {"ollama_url": url})
        self.msg.set_text("Saved.")


# ---------------- Logs ----------------
class LogsScreen(Screen):
    id, title = "logs", "Logs"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("Logs", f"Rotating logs in {paths.log_dir()}")
        self.pick = W.combo(["(none)"])
        self.pick.connect("notify::selected", lambda *a: self.show_log())
        box.append(W.row(W.label("File:"), self.pick, W.button("Refresh", lambda b: self.on_show())))
        self.view = W.mono()
        self.view.set_size_request(-1, 420)
        box.append(self.view)

    def on_show(self):
        self.files = logs.list_logs()
        W.set_combo_items(self.pick, [f["name"] for f in self.files] or ["(none)"])
        self.show_log()

    def show_log(self):
        n = W.combo_text(self.pick)
        f = next((f for f in getattr(self, "files", []) if f["name"] == n), None)
        W.set_text(self.view, logs.tail(f["path"]) if f else "(no logs yet)")


# ---------------- JuniorClimbs ----------------
class ClimbsScreen(Screen):
    def __init__(self, app, kind):
        super().__init__(app)
        self.kind = kind
        self.id = "climbs_" + kind
        self.title = {"members": "Climbs: Members", "waiver": "Climbs: Waiver", "checkin": "Climbs: Check-in",
                      "sales": "Climbs: Sales"}[kind]
        box, self.widget = W.page(self.title, "JuniorClimbs gym records stored in SQLite "
                                             f"({climbs.db_path()}). Errors are shown as they are; nothing reports "
                                             "success unless it was saved." + (" No payment processing." if kind == "sales" else ""))
        self.msg = W.label("")
        getattr(self, "_build_" + kind)(box)
        box.append(self.msg)
        self.listbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.append(self.listbox)

    def db(self):
        return climbs.Climbs()

    def say(self, r):
        if isinstance(r, dict):
            self.msg.set_text(r.get("message") if r.get("ok") else "Error: " + str(r.get("error")))
        else:
            self.msg.set_text(str(r))
        self.msg.remove_css_class("error")
        if isinstance(r, dict) and not r.get("ok"):
            self.msg.add_css_class("error")
        self.refresh()

    def _entry(self, ph):
        e = Gtk.Entry()
        e.set_placeholder_text(ph)
        return e

    def _build_members(self, box):
        self.name = self._entry("full name (required)")
        self.email = self._entry("email (optional)")
        self.phone = self._entry("phone (optional)")
        self.dob = self._entry("date of birth YYYY-MM-DD (optional)")
        box.append(W.heading("Add member"))
        box.append(W.row(self.name, self.email))
        box.append(W.row(self.phone, self.dob, W.button("Add member", lambda b: self.add(), "suggested-action")))
        self.search = self._entry("search members")
        self.search.connect("changed", lambda e: self.refresh())
        box.append(self.search)

    def add(self):
        self.say(self.db().add_member(self.name.get_text(), self.email.get_text(), self.phone.get_text(), self.dob.get_text()))

    def _build_waiver(self, box):
        self.who = self._entry("member id, full name or email")
        box.append(self.who)
        self.checks = []
        for q in climbs.Climbs().waiver_questions():
            c = Gtk.CheckButton(label=q)
            self.checks.append(c)
            box.append(c)
        self.sig = self._entry("type full name as signature")
        box.append(W.row(self.sig, W.button("Sign waiver", lambda b: self.sign(), "suggested-action")))

    def sign(self):
        self.say(self.db().sign_waiver(self.who.get_text(), [c.get_active() for c in self.checks], self.sig.get_text()))

    def _build_checkin(self, box):
        self.who = self._entry("member id, full name or email")
        self.who.connect("activate", lambda e: self.checkin())
        box.append(W.row(self.who, W.button("Check in", lambda b: self.checkin(), "suggested-action")))

    def checkin(self):
        self.say(self.db().check_in(self.who.get_text()))

    def _build_sales(self, box):
        self.who = self._entry("member id, full name or email")
        self.item = W.combo(["day_pass", "merch", "food_drink", "membership", "other"])
        self.amount = Gtk.SpinButton.new_with_range(0, 100000, 0.5)
        self.amount.set_digits(2)
        self.amount.set_value(25)
        self.pay = W.combo(["cash", "card", "account_balance", "other"])
        self.desc = self._entry("description (optional)")
        box.append(W.row(self.who, W.label("Item:"), self.item))
        box.append(W.row(W.label("Amount:"), self.amount, W.label("Paid by (recorded only):"), self.pay, self.desc,
                         W.button("Record sale", lambda b: self.sell(), "suggested-action")))

    def sell(self):
        self.say(self.db().sell(self.who.get_text(), W.combo_text(self.item), self.amount.get_value(),
                                W.combo_text(self.pay), self.desc.get_text()))

    def _empty_hint(self, text: str, action_label: str | None = None, target: str | None = None):
        self.listbox.append(W.label(text))
        if action_label and target:
            self.listbox.append(W.button(action_label, lambda b: self.app.navigate(target), "suggested-action"))

    def refresh(self):
        W.clear(self.listbox)
        try:
            db = self.db()
            counts = db.counts()
            if self.kind == "members":
                rows = db.members(self.search.get_text().strip())
                self.listbox.append(W.heading(f"Members ({len(rows)})"))
                if not rows:
                    self._empty_hint("No members yet. Enter a full name above and click Add member.")
                else:
                    self.listbox.append(W.table(rows, ["full_name", "status", "waiver_signed", "email", "phone", "current_balance", "id"]))
            elif self.kind == "waiver":
                rows = db.waivers()
                self.listbox.append(W.heading(f"Signed waivers ({len(rows)})"))
                if counts["members"] == 0:
                    self._empty_hint("No members yet. Add a member first before signing a waiver.", "Go to Climbs: Members", "climbs_members")
                elif not rows:
                    self._empty_hint("No signed waivers yet. Enter a member above, check all questions, and sign.")
                else:
                    self.listbox.append(W.table(rows, ["full_name", "signed_at", "signature_name", "version"]))
            elif self.kind == "checkin":
                rows = db.checkins()
                self.listbox.append(W.heading(f"Recent check-ins ({len(rows)})"))
                if counts["members"] == 0:
                    self._empty_hint("No members yet. Add a member and sign their waiver before checking in.", "Go to Climbs: Members", "climbs_members")
                elif not rows:
                    self._empty_hint("No check-ins recorded yet. Active members can check in above.")
                else:
                    self.listbox.append(W.table(rows, ["timestamp", "full_name", "method"]))
            else:
                rows = db.sales()
                total = sum(r["amount"] for r in rows)
                self.listbox.append(W.heading(f"Recorded sales ({len(rows)}), total {total:.2f}"))
                if counts["members"] == 0:
                    self._empty_hint("No members yet. Add a member first before recording a sale.", "Go to Climbs: Members", "climbs_members")
                elif not rows:
                    self._empty_hint("No sales recorded yet. Select an item and amount above to record a ledger entry.")
                else:
                    self.listbox.append(W.table(rows, ["timestamp", "full_name", "type", "amount", "payment_method", "description"]))
        except Exception as e:
            err = W.label(f"Could not read records: {type(e).__name__}: {e}")
            err.add_css_class("error")
            self.listbox.append(err)

    def on_show(self):
        self.refresh()
