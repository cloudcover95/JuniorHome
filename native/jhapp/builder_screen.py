"""Build a module: plain-words request -> local model -> strict parse -> validate -> preview -> user approves -> install.

Protocol: goldend-osai-omega/1. Modules are declarative JSON data, never code.
With no model connected the manual builder (copy an existing fighter/stage and edit) uses the same
validate / preview / install path.
"""
from __future__ import annotations

import json

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

from jhcore import inference, modules
from ports.scene import data as scenedata

from . import screens as S
from . import widgets as W


def _text(tv):
    b = tv.get_buffer()
    return b.get_text(b.get_start_iter(), b.get_end_iter(), True)


class BuilderScreen:
    id, title = "builder", "Build a module"

    def __init__(self, app):
        self.app = app
        self.draft = None
        box, self.widget = W.page("Build a module", "Describe a Scene fighter, stage, palette, skin or match preset in plain words. "
                                                    "The local model proposes a module as data; nothing is installed until you click Install.")
        self.model_state = W.label("", "title-3")
        box.append(self.model_state)
        self.req = Gtk.TextView()
        self.req.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.req.set_size_request(-1, 70)
        fr = Gtk.Frame()
        fr.set_child(self.req)
        box.append(fr)
        self.ai_btn = W.button("Ask local model", lambda b: self.ask(), "suggested-action")
        self.ai_msg = W.label("")
        box.append(W.row(self.ai_btn, self.ai_msg))

        box.append(W.heading("Manual builder (no model needed)"))
        self.kind = W.combo(["fighter", "stage"])
        self.base = W.combo(["vesper"])
        self.kind.connect("notify::selected", lambda *a: self.refresh_bases())
        self.newid = Gtk.Entry()
        self.newid.set_placeholder_text("new id, e.g. nightowl")
        box.append(W.row(W.label("Copy"), self.kind, self.base, W.label("as"), self.newid,
                         W.button("Copy into editor", lambda b: self.copy_base())))
        self.editor = Gtk.TextView()
        self.editor.set_monospace(True)
        self.editor.set_size_request(-1, 240)
        fr2 = Gtk.Frame()
        fr2.set_child(self.editor)
        box.append(fr2)
        box.append(W.row(W.button("Validate and preview", lambda b: self.validate_manual())))

        box.append(W.heading("Preview"))
        self.preview_msg = W.label("Nothing to preview yet.")
        box.append(self.preview_msg)
        self.summary = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        box.append(self.summary)
        self.preview = W.mono()
        box.append(self.preview)
        self.install_btn = W.button("Install this module", lambda b: self.install(), "suggested-action")
        self.install_btn.set_sensitive(False)
        self.discard_btn = W.button("Discard", lambda b: self.discard())
        box.append(W.row(self.install_btn, self.discard_btn))

        box.append(W.heading("Installed modules"))
        self.mods = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        box.append(self.mods)
        self.mod_msg = W.label("")
        box.append(self.mod_msg)

    def refresh_bases(self):
        c = scenedata.Content()
        items = list(c.fighters) if W.combo_text(self.kind) == "fighter" else list(c.stages)
        items = [i for i in items if c.fighters.get(i, {}).get("_source", "shipped") == "shipped" and
                 c.stages.get(i, {}).get("_source", "shipped") == "shipped"]
        W.set_combo_items(self.base, items or ["(none)"])

    def on_show(self):
        st = inference.status(self.app.settings)
        connected = st["status"] == "model connected"
        self.model_state.set_text("Local model: connected" if connected else
                                  "no model connected - the AI path is off; use the manual builder below")
        self.ai_btn.set_sensitive(connected)
        self.refresh_bases()
        self.refresh_mods()

    def copy_base(self):
        t = modules.manual_template(W.combo_text(self.kind), W.combo_text(self.base), self.newid.get_text().strip() or "new_id")
        self.editor.get_buffer().set_text(json.dumps(t, indent=2))

    def show_draft(self, res, source):
        W.clear(self.summary)
        d = res.get("draft")
        self.draft = d if (d is not None and not d.errors) else None
        if d is None:
            self.preview_msg.set_text(f"{source}: {res.get('error')}")
            W.set_text(self.preview, res.get("attempts", ""))
        elif d.errors:
            self.preview_msg.set_text(f"{source}: not valid, cannot install")
            for e in d.errors:
                self.summary.append(W.label("- " + e))
            W.set_text(self.preview, d.files)
        else:
            self.preview_msg.set_text(f"{source}: valid draft '{d.module_id}' ({d.origin}). Review what it adds, then install.")
            for s in d.summary():
                self.summary.append(W.label("- " + s))
            for w in d.warnings:
                self.summary.append(W.label("warning: " + w))
            W.set_text(self.preview, {"id": d.module_id, "name": d.name, **d.files})
        self.install_btn.set_sensitive(self.draft is not None)

    def ask(self):
        req = _text(self.req)
        self.ai_msg.set_text("asking the local model...")
        settings = dict(self.app.settings)

        def done(res):
            self.ai_msg.set_text("")
            self.show_draft(res, "Local model")
        S.run_bg(lambda: modules.draft_from_request(req, settings), done)

    def validate_manual(self):
        self.show_draft(modules.draft_from_manual(_text(self.editor)), "Manual builder")

    def install(self):
        if self.draft is None:
            return
        r = modules.install(self.draft, approved=True)
        self.preview_msg.set_text(r.get("message") or r.get("error"))
        if r.get("ok"):
            self.draft = None
            self.install_btn.set_sensitive(False)
            self.app.scene_changed()
        self.refresh_mods()

    def discard(self):
        self.draft = None
        self.install_btn.set_sensitive(False)
        self.preview_msg.set_text("Discarded. Nothing was installed.")
        W.clear(self.summary)
        W.set_text(self.preview, "")

    def refresh_mods(self):
        W.clear(self.mods)
        mods = modules.list_modules()
        if not mods:
            self.mods.append(W.label("None installed."))
        for m in mods:
            state = "enabled" if m["enabled"] else "disabled"
            toggle = W.button("Disable" if m["enabled"] else "Enable",
                              lambda b, mid=m["id"], en=m["enabled"]: self.toggle(mid, not en))
            delete = W.button("Delete", lambda b, mid=m["id"]: self.confirm_delete(mid), "destructive-action")
            self.mods.append(W.row(W.label(f"{m['id']} - {m['name']} ({state}; {', '.join(m['contents'])}; {m['origin']})"),
                                   toggle, delete))

    def toggle(self, mid, en):
        r = modules.set_enabled(mid, en)
        self.mod_msg.set_text(r.get("message") or r.get("error"))
        self.refresh_mods()
        self.app.scene_changed()

    def confirm_delete(self, mid):
        dlg = Gtk.AlertDialog()
        dlg.set_message(f"Delete module {mid}?")
        dlg.set_detail("This removes its folder from your modules. Shipped content is not affected.")
        dlg.set_buttons(["Cancel", "Delete"])
        dlg.set_cancel_button(0)
        dlg.set_default_button(0)

        def done(d, res):
            try:
                ok = d.choose_finish(res) == 1
            except Exception:
                ok = False
            if ok:
                r = modules.delete(mid, approved=True)
                self.mod_msg.set_text(r.get("message") or r.get("error"))
                self.refresh_mods()
                self.app.scene_changed()
        dlg.choose(self.widget.get_root(), None, done)
