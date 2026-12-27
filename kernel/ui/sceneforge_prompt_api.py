#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Loopback SceneForge prompt API for the JuniorDrive x SceneForge swarm.

GET  /api/sceneforge/status   read-only status
GET  /api/sceneforge/panel    single-file zero-CDN panel
POST /api/sceneforge/compile  dry-run compile; HTTP always forces apply=False

Stdlib only. Bind 127.0.0.1. Never writes files, never starts a daemon,
never calls the network, never loads a model.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ports import drive_sceneforge_swarm as swarm  # noqa: E402


def sceneforge_status() -> Dict[str, Any]:
    sample = swarm.run_swarm(apply=False)
    return {
        **swarm.standing_metadata(),
        **swarm.security_invariants(),
        "ok": True,
        "read_only": True,
        "route": "/api/sceneforge/status",
        "surface": "JuniorDrive x SceneForge generative swarm",
        "engine": "SceneForge",
        "arena_frameforge_core_modified": False,
        "profiles": sorted(swarm.PROFILE_ENVELOPES),
        "profile_keys_are_hardware_envelope_descriptors_only": True,
        "max_rounds": swarm.MAX_ROUNDS,
        "filter_backend": "kernel.bench.horizon_trit_math",
        "sample_filter_stats": sample["filter_stats"],
        "sample_flagstaff": sample["flagstaff"],
        "sample_close_256": sample["close_256"],
        "sample_close": sample["close"],
        "compile_route": "POST /api/sceneforge/compile",
        "http_compile_forces_apply_false": True,
        "panel_route": "/api/sceneforge/panel",
        "panel_zero_cdn": True,
        "dry_run": True,
        "writes_performed": 0,
        "network_calls": 0,
    }


def handle_sceneforge_compile(body_dict: Any) -> Tuple[int, Dict[str, Any]]:
    """Validate a compile request and run the swarm with apply forced False."""
    if body_dict is None:
        body_dict = {}
    if not isinstance(body_dict, dict):
        return 400, {"ok": False, "error": "invalid_json_object", "apply": False, "writes_performed": 0}

    prompt = body_dict.get("prompt", swarm.DEFAULT_PROMPT)
    if not isinstance(prompt, str) or not prompt.strip():
        return 400, {"ok": False, "error": "prompt must be a non-empty string", "apply": False}
    if len(prompt) > 4000:
        return 400, {"ok": False, "error": "prompt too long", "apply": False}

    profile_key = body_dict.get("profile_key", swarm.DEFAULT_PROFILE)
    if profile_key is not None and not isinstance(profile_key, str):
        return 400, {"ok": False, "error": "profile_key must be a string", "apply": False}

    kwargs: Dict[str, Any] = {}
    for name in ("temp_c", "soc_pct"):
        if name in body_dict and body_dict[name] is not None:
            v = body_dict[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return 400, {"ok": False, "error": f"{name} must be a number", "apply": False}
            kwargs[name] = v
    for name in ("export_dir", "staging_root"):
        if name in body_dict and body_dict[name] is not None:
            if not isinstance(body_dict[name], str):
                return 400, {"ok": False, "error": f"{name} must be a string", "apply": False}
            kwargs[name] = body_dict[name]
    max_rounds = body_dict.get("max_rounds", 3)
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int):
        return 400, {"ok": False, "error": "max_rounds must be an integer", "apply": False}
    candidates = body_dict.get("candidates")
    if candidates is not None and not isinstance(candidates, list):
        return 400, {"ok": False, "error": "candidates must be a list", "apply": False}

    try:
        result = swarm.run_swarm(
            prompt,
            profile_key if isinstance(profile_key, str) else swarm.DEFAULT_PROFILE,
            max_rounds=max_rounds,
            apply=False,
            candidates=candidates,
            **kwargs,
        )
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc), "apply": False, "writes_performed": 0}

    result["apply"] = False
    result["dry_run"] = True
    result["http_apply_forced_false"] = True
    result["writes_performed"] = 0
    result["network_calls"] = 0
    if not result["path_hygiene"].get("ok"):
        result["error"] = "export_path_rejected"
        return 400, result
    if not result.get("ok"):
        result["error"] = "flagstaff_gate_failed"
        return 400, result
    return 200, result


def render_sceneforge_panel_html() -> str:
    """Self-contained single-file panel. No external URLs, no CDN."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>JuniorDrive x SceneForge swarm</title>
<style>
:root {
  --sea-cyan: #4fe3d0;
  --bg: #0b0f14;
  --fg: #e6edf3;
}
body { margin: 0; background: var(--bg); color: var(--fg); font-family: ui-monospace, monospace; }
main { max-width: 860px; margin: 24px auto; padding: 16px; border: 1px solid var(--sea-cyan); }
h1 { color: var(--sea-cyan); font-size: 20px; }
label { display: block; margin-top: 8px; }
input, select, button { background: #111820; color: var(--fg); border: 1px solid var(--sea-cyan); padding: 6px; }
pre { white-space: pre-wrap; border-top: 1px solid var(--sea-cyan); padding-top: 8px; }
.note { color: var(--sea-cyan); }
</style>
</head>
<body>
<main>
<h1>JuniorDrive x SceneForge swarm</h1>
<p class="note">Loopback dry-run only. apply=false. Watts unmeasured. No M4 claims.</p>
<label>Prompt <input id="prompt" value="JuniorDrive shoreline route to SceneForge coast overlook" size="64"></label>
<label>Profile
<select id="profile">
<option>apple_m4_16g</option>
<option>rpi5_16g</option>
<option>jetson_orin_nano_8g</option>
</select></label>
<label>Temp C <input id="temp" value="" size="6"></label>
<p><button id="go" type="button">Compile dry-run</button></p>
<pre id="out">GET /api/sceneforge/status</pre>
</main>
<script>
(function () {
  var out = document.getElementById("out");
  function show(obj) { out.textContent = JSON.stringify(obj, null, 2); }
  fetch("/api/sceneforge/status").then(function (r) { return r.json(); }).then(show).catch(function (e) { out.textContent = String(e); });
  document.getElementById("go").addEventListener("click", function () {
    var body = {
      prompt: document.getElementById("prompt").value,
      profile_key: document.getElementById("profile").value,
      apply: false
    };
    var t = document.getElementById("temp").value;
    if (t !== "") body.temp_c = Number(t);
    fetch("/api/sceneforge/compile", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)
    }).then(function (r) { return r.json(); }).then(show).catch(function (e) { out.textContent = String(e); });
  });
})();
</script>
</body>
</html>
"""
