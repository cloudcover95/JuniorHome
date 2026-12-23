"""JuniorOSai screen: engine self-check, system status, model slot, vault / Obsidian / ledger.

Protocol: goldend-osai-omega/1. Native GTK4 only. Loaded by main.py as an optional screen module.
Long work runs off the UI thread; errors are shown in the screen.
"""
from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

from jhcore import osaibridge  # noqa: E402

from . import screens as S  # noqa: E402
from . import widgets as W  # noqa: E402


def _gguf(app):
    try:
        from jhcore import inference
        return inference.gguf_path(app.settings) or None
    except Exception:
        return None


class OsaiScreen(S.Screen):
    id, title = "osai", "JuniorOSai"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page("JuniorOSai", "In-house ternary kernels, system status, the local model slot, "
                                  "and the vault / Obsidian / ledger systems. Read-only except building the C kernels "
                                  "into the app data folder. Synthetic weights only in the self-check.")
        box.append(W.row(W.button("Run engine self-check", lambda b: self.engine(), "suggested-action"),
                         W.button("Refresh status", lambda b: self.on_show()),
                         W.button("Model slot: load check", lambda b: self.load_check()),
                         W.button("Model slot: tokens/s", lambda b: self.bench())))
        self.status = W.label("")
        self.status.set_selectable(True)
        box.append(self.status)
        box.append(W.heading("Model slot"))
        self.slot = W.mono()
        box.append(self.slot)
        box.append(W.heading("Engine self-check"))
        self.engine_table = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.append(self.engine_table)
        self.engine_out = W.mono("not run yet")
        box.append(self.engine_out)
        box.append(W.heading("System status"))
        self.sys_out = W.mono()
        box.append(self.sys_out)
        box.append(W.heading("Vault / Obsidian / ledger"))
        self.vault_table = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.append(self.vault_table)
        self.vault_out = W.mono()
        box.append(self.vault_out)

    def error(self, msg):
        self.status.set_text(str(msg))
        self.status.add_css_class("error")

    def ok(self, msg):
        self.status.remove_css_class("error")
        self.status.set_text(str(msg))

    @staticmethod
    def _result(res):
        if isinstance(res, tuple):
            return (res[1], None) if res[0] else (None, str(res[1]))
        return None, str(res)

    def on_show(self):
        osaibridge.module("config")
        gguf = _gguf(self.app)
        self.ok("loading status...")

        def done(pair):
            sysr, err = self._result(pair[0])
            if err:
                self.error(f"System status failed: {err}")
                W.set_text(self.sys_out, err)
            else:
                self.ok("status loaded")
                W.set_text(self.sys_out, sysr)
                v = (sysr or {}).get("vault") or {}
                rows = []
                for l in v.get("ledgers") or []:
                    rows.append({"ledger": l.get("ledger"), "source": l.get("source"),
                                 "exists": l.get("exists"), "entries": l.get("entries"),
                                 "chain ok": l.get("ok", l.get("chain", ""))})
                W.clear(self.vault_table)
                self.vault_table.append(W.table(rows))
                W.set_text(self.vault_out, {"osai_vault": v.get("osai_vault"), "obsidian": v.get("obsidian")})
            slot_res, serr = self._result(pair[1])
            W.set_text(self.slot, slot_res if not serr else f"model slot failed: {serr}")

        def work():
            return (osaibridge.call("system", "status", gguf), osaibridge.call("slot", "status", gguf))
        S.run_bg(work, done)

    def engine(self):
        self.ok("running engine self-check...")

        def done(res):
            r, err = self._result(res)
            if err or not isinstance(r, dict):
                return self.error(f"Engine self-check failed: {err or r}")
            if r.get("error"):
                self.error("Engine self-check: " + str(r["error"]))
            else:
                (self.ok if r.get("ok") else self.error)(
                    "Engine self-check: " + ("all checks passed" if r.get("ok") else "a check failed")
                    + f" ({r.get('label')})")
            ok2, rows = osaibridge.call("engine", "summary_rows", r)
            W.clear(self.engine_table)
            if ok2:
                self.engine_table.append(W.table(rows))
            W.set_text(self.engine_out, {k: r.get(k) for k in ("ok", "label", "checks", "layer_pick", "c_build",
                                                                "conditions", "model_note", "errors", "error")})
        S.run_bg(lambda: osaibridge.call("engine", "self_check"), done)

    def load_check(self):
        gguf = _gguf(self.app)
        self.ok("checking model load...")

        def done(res):
            r, err = self._result(res)
            if err:
                return self.error(f"Load check failed: {err}")
            self.ok("Load check: " + ("loaded" if r.get("loaded") else str(r.get("note") or r.get("state"))))
            W.set_text(self.slot, r)
        S.run_bg(lambda: osaibridge.call("slot", "load_check", gguf), done)

    def bench(self):
        gguf = _gguf(self.app)
        self.ok("measuring tokens per second...")

        def done(res):
            r, err = self._result(res)
            if err:
                return self.error(f"Benchmark failed: {err}")
            tps = r.get("tokens_per_second")
            self.ok(f"Tokens per second: {tps}" if tps is not None else "Tokens per second: not measured (" + str(r.get("note") or r.get("state")) + ")")
            W.set_text(self.slot, r)
        S.run_bg(lambda: osaibridge.call("slot", "bench", gguf), done)


def register(app):
    return [("osai", "JuniorOSai", OsaiScreen(app))]
