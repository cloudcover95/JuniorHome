"""JuniorLLM session screen: templates, fill-in, guardrails, send, local history, model slot.

Protocol: goldend-osai-omega/1. Native GTK4 only. Loaded by main.py as an optional screen module.
Long work runs off the UI thread; errors are shown in the screen.
"""
from __future__ import annotations

import json

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

from jhcore import osaibridge, paths  # noqa: E402

from . import screens as S  # noqa: E402
from . import widgets as W  # noqa: E402


def _configure():
    """Point ports.osai at the app's own data folder (same as osaibridge does)."""
    osaibridge.module("config")


def _gguf(app):
    try:
        from jhcore import inference
        return inference.gguf_path(app.settings) or None
    except Exception:
        return None


def _ollama(app):
    try:
        return app.settings.get("ollama_url") or None
    except Exception:
        return None


class LlmScreen(S.Screen):
    id, title = "llm", "JuniorLLM session"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("JuniorLLM session", "In-house local inference path: prompt templates, fill-in, "
                                  "JuniorLLM guardrails, send to the local model slot, and local history. "
                                  "No model is ever downloaded.")
        self.slot = W.label("", "title-3")
        box.append(self.slot)
        self.templates = []
        self.tpl = W.combo(["(loading)"])
        self.tpl.connect("notify::selected", lambda *a: self.pick())
        box.append(W.row(W.label("Template:"), self.tpl))
        self.body = Gtk.TextView()
        self.body.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.body.set_size_request(-1, 140)
        fr = Gtk.Frame()
        fr.set_child(self.body)
        box.append(fr)
        self.vars = Gtk.Entry()
        self.vars.set_placeholder_text('values as JSON, e.g. {"objective": "plan the week"}')
        box.append(W.row(W.label("Values:"), self.vars))
        box.append(W.row(W.button("Preview", lambda b: self.preview()),
                         W.button("Check guardrails", lambda b: self.check()),
                         W.button("Send", lambda b: self.send(), "suggested-action"),
                         W.button("Refresh history", lambda b: self.refresh_history()),
                         W.button("Clear history", lambda b: self.clear_history())))
        self.status = W.label("")
        self.status.set_selectable(True)
        box.append(self.status)
        box.append(W.heading("Preview / result"))
        self.out = W.mono()
        box.append(self.out)
        box.append(W.heading("History (app data folder)"))
        self.hist = W.mono()
        box.append(self.hist)

    def _body(self):
        b = self.body.get_buffer()
        return b.get_text(b.get_start_iter(), b.get_end_iter(), True)

    def _values(self):
        t = self.vars.get_text().strip()
        if not t:
            return {}
        try:
            v = json.loads(t)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
        self.error("Values must be a JSON object; ignoring them.")
        return {}

    def error(self, msg):
        self.status.set_text(str(msg))
        self.status.add_css_class("error")

    def ok(self, msg):
        self.status.remove_css_class("error")
        self.status.set_text(str(msg))

    def on_show(self):
        try:
            _configure()
            ok, t = osaibridge.call("session", "templates")
            if not ok:
                return self.error(f"Session backend {t}.")
            self.templates = t if isinstance(t, list) else []
            W.set_combo_items(self.tpl, [x.get("name", x.get("id", "?")) for x in self.templates] or ["(none)"])
            self.refresh_history()
        except Exception as e:
            self.error(f"Could not load templates: {type(e).__name__}: {e}")
        gguf, url = _gguf(self.app), _ollama(self.app)

        def done(r):
            if isinstance(r, tuple) and r[0]:
                m = r[1]
                self.slot.set_text("Model slot: " + str(m.get("label")))
            else:
                self.slot.set_text("Model slot: status unavailable")
        S.run_bg(lambda: osaibridge.call("session", "model_state", gguf, url), done)

    def pick(self):
        i = self.tpl.get_selected()
        if 0 <= i < len(self.templates):
            self.body.get_buffer().set_text(self.templates[i].get("body", ""))

    def preview(self):
        try:
            ok, r = osaibridge.call("session", "render", self._body(), self._values())
            if not ok:
                return self.error(f"Preview {r}")
            self.ok("Preview: unfilled " + ", ".join(r.get("unfilled") or []) if r.get("unfilled") else "Preview: all placeholders filled")
            W.set_text(self.out, r.get("final_prompt", ""))
        except Exception as e:
            self.error(f"Preview failed: {type(e).__name__}: {e}")

    def check(self):
        body, vals = self._body(), self._values()

        def work():
            ok, r = osaibridge.call("session", "render", body, vals)
            if not ok:
                return {"error": r}
            ok2, g = osaibridge.call("session", "check", r.get("final_prompt", ""))
            return g if ok2 else {"error": g}

        def done(g):
            if not isinstance(g, dict) or "error" in g:
                return self.error(f"Guardrail check failed: {g}")
            self.ok(f"Guardrails: {g.get('action')}")
            W.set_text(self.out, g)
        S.run_bg(work, done)

    def send(self):
        body, vals = self._body(), self._values()
        gguf, url = _gguf(self.app), _ollama(self.app)
        self.ok("working...")
        W.set_text(self.out, "")

        def done(res):
            if not isinstance(res, tuple) or not res[0] or not isinstance(res[1], dict):
                return self.error(f"Send failed: {res[1] if isinstance(res, tuple) else res}")
            r = res[1]
            if "error" in r and "result" not in r:
                return self.error(f"Send failed: {r['error']}")
            result = str(r.get("result", ""))
            lines = [f"Result: {result}"]
            if r.get("blocked"):
                reasons = (r.get("guardrail") or {}).get("reasons") or []
                lines.append("Blocked: " + (", ".join(reasons) or result))
            if r.get("answer") is not None:
                lines.append(f"Answer (from {r.get('answered_by')}):\n{r['answer']}")
            lines.append("Prompt:\n" + str(r.get("final_prompt", "")))
            if r.get("blocked"):
                self.error(result)
            else:
                self.ok(result)
            W.set_text(self.out, "\n\n".join(lines))
            self.refresh_history()
        S.run_bg(lambda: osaibridge.call("session", "send", body, vals, "chat", gguf, url), done)

    def refresh_history(self):
        ok, h = osaibridge.call("session", "history", 50)
        if not ok:
            return self.error(f"History {h}")
        if not h:
            W.set_text(self.hist, "(empty)")
            return
        W.set_text(self.hist, "\n".join(f"{x.get('at')}  {x.get('result')}  | {str(x.get('prompt', ''))[:80]!r}" for x in h))

    def clear_history(self):
        ok, r = osaibridge.call("session", "clear_history")
        if ok:
            self.ok(f"History cleared ({r.get('cleared', 0)} entries).")
        else:
            self.error(f"Clear failed: {r}")
        self.refresh_history()


def register(app):
    return [("llm", "JuniorLLM session", LlmScreen(app))]
