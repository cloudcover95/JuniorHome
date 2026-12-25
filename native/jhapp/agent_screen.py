# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Agentic Observe-Act, Calc Fast-Path, agy_local & 4B Brain native GTK4 screen.

Loaded by main.py as an optional screen module. Native GTK4 only (zero JS/HTML/Qt).
Long work runs off the UI thread via S.run_bg calling ports.osai.agent and ports.osai.brain.
"""
from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

from jhcore import osaibridge  # noqa: E402

from . import screens as S  # noqa: E402
from . import widgets as W  # noqa: E402


class AgentScreen(S.Screen):
    id, title = "agent", "Agent / Calc / 4B"

    def __init__(self, app):
        super().__init__(app)
        box, self.widget = W.page(
            "Agentic Workflow, Calc Fast-Path & 4B Brain",
            "16 GB M4 local model slots (agy_local / LocalOpenAIAgentConfig.lightweight()), "
            "LibreOffice Calc UNO/OOXML fast path (<100 ms, 0 vision tokens), "
            "serial 45 W cursor fallback (0.3-1.0 Hz), and 4B TQ2_0 + Fetch/MemSys/Obsidian harness.",
        )
        box.append(
            W.row(
                W.button("Refresh Agent & 4B Status", lambda b: self.on_show(), "suggested-action"),
                W.button("Run Calc Fast-Path (<100ms, 0 Vision)", lambda b: self.run_calc()),
                W.button("Dry-Run Serial Cursor Envelope (45W)", lambda b: self.run_cursor_dryrun()),
                W.button("Run 4B Brain + Fetch/MemSys/Vault Test", lambda b: self.run_brain_test()),
            )
        )
        self.status = W.label("")
        self.status.set_selectable(True)
        box.append(self.status)

        box.append(W.heading("16 GB M4 Local Model Slots (qwen:12b rejected -> qwen3.5:9b / gemma4:12b)"))
        self.models_table = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.append(self.models_table)

        box.append(W.heading("Calc Fast-Path vs Serial Cursor Envelope (45 W)"))
        self.agent_out = W.mono("not run yet")
        box.append(self.agent_out)

        box.append(W.heading("4B Ternary Brain Budget & Obsidian Close-Ledger"))
        self.brain_out = W.mono("not run yet")
        box.append(self.brain_out)

    def _set_ok(self, msg: str) -> None:
        self.status.remove_css_class("error")
        self.status.set_text(str(msg))

    def _set_err(self, msg: str) -> None:
        self.status.set_text(str(msg))
        self.status.add_css_class("error")

    def on_show(self) -> None:
        self._set_ok("loading agent & 4B status...")

        def work():
            return (osaibridge.call("agent", "overview"), osaibridge.call("brain", "overview"))

        def done(pair):
            ok_a, ag = pair[0]
            ok_b, br = pair[1]
            if not ok_a:
                self._set_err(f"Agent overview failed: {ag}")
            else:
                self._set_ok("status loaded")
                slots = ((ag or {}).get("model_slots") or {}).get("models") or {}
                rows = [
                    {
                        "tag": tag,
                        "size_gb": info.get("size_gb"),
                        "fit_16gb": info.get("fit_16gb"),
                        "kv_cache": info.get("kv_cache"),
                        "backend": info.get("backend"),
                    }
                    for tag, info in slots.items()
                ]
                W.clear(self.models_table)
                self.models_table.append(W.table(rows))
                W.set_text(self.agent_out, {"envelope": ag.get("envelope"), "calc_backends": ag.get("calc_backends")})
            if ok_b:
                W.set_text(self.brain_out, br)
            else:
                W.set_text(self.brain_out, f"Brain overview failed: {br}")

        S.run_bg(work, done)

    def run_calc(self) -> None:
        self._set_ok("running Calc fast-path selftest...")

        def done(res):
            ok, data = res
            if ok and isinstance(data, dict):
                self._set_ok(f"Calc PASS: {data.get('elapsed_ms')} ms, vision_tokens=0, close={data.get('close')}")
                W.set_text(self.agent_out, data)
            else:
                self._set_err(f"Calc failed: {data}")

        S.run_bg(lambda: osaibridge.call("agent", "calc_selftest"), done)

    def run_cursor_dryrun(self) -> None:
        self._set_ok("running serial 45 W cursor dry-run...")

        def done(res):
            ok, data = res
            if ok and isinstance(data, dict):
                self._set_ok(f"Cursor dry-run PASS: route={(data.get('route') or {}).get('route')}, close={data.get('close')}")
                W.set_text(self.agent_out, data)
            else:
                self._set_err(f"Cursor dry-run failed: {data}")

        S.run_bg(lambda: osaibridge.call("agent", "observe_act_dryrun", "Open Format menu", "gui", 1, False), done)

    def run_brain_test(self) -> None:
        self._set_ok("running 4B brain + Fetch/MemSys/Obsidian pipeline test...")

        def done(res):
            ok, data = res
            if ok and isinstance(data, dict):
                self._set_ok(f"4B Brain {data.get('selftest')}: close={data.get('close')}")
                W.set_text(self.brain_out, data)
            else:
                self._set_err(f"4B Brain failed: {data}")

        S.run_bg(lambda: osaibridge.call("brain", "pipeline_selftest"), done)


def register(app):
    return [("agent", "Agent / Calc / 4B", AgentScreen(app))]
