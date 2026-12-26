# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorMCE, Temporal/Activepieces Tri-Pack & Web3Node 5-Viewport native GTK4 screen.

Native GTK4 only (zero JS/HTML/Qt). Long work runs off the UI thread via S.run_bg.
"""
from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

from jhcore import osaibridge  # noqa: E402

from . import screens as S  # noqa: E402
from . import widgets as W  # noqa: E402


class MCEScreen(S.Screen):
    id, title = "mce", "JuniorMCE / Tri-Pack"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page(
            "JuniorMCE x Temporal x Activepieces Tri-Pack",
            "Mesh x Compute x Envelope gate, SQLite WAL durable Temporal workflows with Trit-Pack replay, "
            "Activepieces local trigger-action pieces + MCP Toolkit, and Web3Node 5-Viewport Stellations.",
        )
        box.append(
            W.row(
                W.button("Evaluate JuniorMCE (MxCxE)", lambda b: self._run_call("mce", "evaluate_mce", "JuniorMCE"), "suggested-action"),
                W.button("Run Temporal 4B Durable Workflow", lambda b: self._run_call("mce", "run_temporal_4b", "Temporal 4B")),
                W.button("Run Activepieces Flow + MCP Toolkit", lambda b: self._run_call("mce", "run_activepieces_flow", "Activepieces")),
                W.button("Compute Web3Node 5-Viewport Stellations", lambda b: self._run_call("mce", "web3node_viewports", "5-Viewport")),
            )
        )
        self.status = W.label("")
        self.status.set_selectable(True)
        box.append(self.status)

        box.append(W.heading("Tri-Pack & JuniorMCE Output"))
        self.output = W.mono("not run yet")
        box.append(self.output)

    def _set_ok(self, msg: str) -> None:
        self.status.remove_css_class("error")
        self.status.set_text(str(msg))

    def _set_err(self, msg: str) -> None:
        self.status.set_text(str(msg))
        self.status.add_css_class("error")

    def on_show(self) -> None:
        self._run_call("mce", "overview", "Tri-Pack Overview")

    def _run_call(self, modname: str, func: str, label: str) -> None:
        self._set_ok(f"running {label}...")

        def done(res):
            ok, data = res
            if ok:
                close_id = data.get("close", "") if isinstance(data, dict) else ""
                self._set_ok(f"{label} PASS" + (f" (close={close_id})" if close_id else ""))
                W.set_text(self.output, data)
            else:
                self._set_err(f"{label} failed: {data}")
                W.set_text(self.output, str(data))

        S.run_bg(lambda: osaibridge.call(modname, func), done)
