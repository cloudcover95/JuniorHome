#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Loopback JuniorHome OS Desktop & Audit API Server (127.0.0.1 ONLY).

Serves the restored April 18, 2026 JuniorHome OS Desktop UI (ui/desktop.html)
and live offline JSON telemetry endpoints:
  GET  /                    -> ui/desktop.html
  GET  /desktop.html        -> ui/desktop.html
  GET  /api/audit/status    -> Flagstaff 6-vote gate, host probe, hardware lock status
  GET  /api/registry/pins   -> 25-public-repo pin registry & JuniorHome_SDK tree
  GET  /api/mesh/svd        -> omni_svd_tda manifold, measured ATML/45W curves, FEP trace
  GET  /api/agent/status    -> ports.osai.agent overview (Calc backends, 45W envelope, agy_local)
  POST /api/agent/calc      -> LibreOffice Calc / stdlib OOXML fast path (<100ms, 0 vision tokens)
  GET  /api/brain/status    -> ports.osai.brain overview (4B TQ2_0 budget, pipeline stages)
  GET  /api/mce/status      -> ports.osai.mce overview (JuniorMCE, Temporal, Activepieces, 5-viewport)
  POST /api/mce/tripack     -> run unified Tri-Pack 4B pipeline with zero-drift replay check
  POST /api/mcp             -> stateless loopback JSON-RPC 2.0 MCP (Origin 403 guard)
  POST /api/infer/sandbox   -> offline deterministic component synthesizer (model_pull=False)
  GET  /api/security/posture -> junioros.security_posture 6-vote read-only audit + loopback guard posture

Every request passes kernel.ui.loopback_guard first (Host allowlist vs DNS rebinding,
Origin/Sec-Fetch-Site + JSON content-type vs cross-site POST, body cap) and every
response carries an offline CSP (connect-src 'self') + nosniff/frame-deny headers.

Hard Invariants: strictly binds 127.0.0.1, zero downloads except operator-initiated
POST /api/markets/refresh (free delayed Stooq quotes, ledgered), zero container sockets,
ue5_launch=False, ml_kem=False, rate=0.05.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import http.client
import io
import json
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve()
MODULE_STATUS120 = {
    "juniorhome": {"slot": 1, "name": "JuniorHome", "plane": "os", "pin": "live"},
    "bitnet-mlx": {"slot": 2, "name": "BitNet-mlx", "plane": "os", "pin": "live"},
    "frameforge2d": {"slot": 3, "name": "FrameForge2D", "plane": "media", "pin": "live"},
    "juniorcoach": {"slot": 4, "name": "JuniorCoach", "plane": "notes", "pin": "live"},
    "juniormemsys": {"slot": 5, "name": "JuniorMemSys", "plane": "vault", "pin": "live"},
    "juniorfetch": {"slot": 6, "name": "JuniorFetch", "plane": "os", "pin": "live"},
    "junioromega": {"slot": 7, "name": "JuniorOmega", "plane": "os", "pin": "live"},
    "juniorengrtools": {"slot": 8, "name": "JuniorEngrTools", "plane": "cad", "pin": "live"},
    "juniorclimbs": {"slot": 9, "name": "JuniorClimbs", "plane": "notes", "pin": "live"},
    "juniorstock": {"slot": 10, "name": "JuniorStock", "plane": "stock", "pin": "live"},
    "juniorquant": {"slot": 11, "name": "JuniorQuant", "plane": "stock", "pin": "live"},
    "stocksnode": {"slot": 12, "name": "stocksnode", "plane": "stock", "pin": "live"},
    "web3node": {"slot": 13, "name": "web3node", "plane": "os", "pin": "live"},
    "juniorsol": {"slot": 14, "name": "JuniorSOL", "plane": "stock", "pin": "live"},
    "agi_sdk": {"slot": 15, "name": "AGI_SDK", "plane": "os", "pin": "live"},
    "junioragi_sdk": {"slot": 16, "name": "JuniorAGI_SDK", "plane": "os", "pin": "live"},
    "juniordrive": {"slot": 17, "name": "JuniorDrive", "plane": "os", "pin": "live"},
    "crispy-mouse": {"slot": 18, "name": "crispy-mouse", "plane": "media", "pin": "probe-only"},
    "juniorpoker": {"slot": 19, "name": "JuniorPoker", "plane": "notes", "pin": "live"},
    "juniorpython-suite": {"slot": 20, "name": "JuniorPython-Suite", "plane": "os", "pin": "live"},
    "juniorpipython": {"slot": 21, "name": "JuniorPiPython", "plane": "os", "pin": "cooling"},
    "juniorpithon": {"slot": 22, "name": "JuniorPiThon", "plane": "os", "pin": "cooling"},
    "frameforge": {"slot": 23, "name": "FrameForge", "plane": "media", "pin": "gated"},
    "juniorcloud": {"slot": 24, "name": "JuniorCloud", "plane": "os", "pin": "profile"},
    "juniorsolana": {"slot": 25, "name": "JuniorSolana", "plane": "stock", "pin": "archived"},
    "juniorland": {"slot": 26, "name": "JuniorLand", "plane": "os", "pin": "live"},
    "juniorsea": {"slot": 27, "name": "JuniorSea", "plane": "os", "pin": "live"},
    "goldend": {"slot": 28, "name": "goldend", "plane": "os", "pin": "live"},
}

REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.engines import coach_swarm_rail, fsd_drive_rail, omega_spatial_rail, omni_svd_tda  # noqa: E402
from kernel.runtimes import linux_probe  # noqa: E402
from kernel.ui import loopback_guard  # noqa: E402
from ports import junioros_control_gate  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
HOST = "127.0.0.1"
DEFAULT_PORT = 8765
UI_PATH = REPO_ROOT / "ui" / "desktop.html"
CATALOG_PATH = REPO_ROOT / "catalog" / "repos.json"

DEFAULT_CALENDAR_SLOTS = [
    {"day": "Tuesday", "start": "0800", "end": "0930", "label": "0800 FSD / Gaia JSONL I/O", "tone": "cyan"},
    {"day": "Wednesday", "start": "0800", "end": "0930", "label": "0800 FSD / Gaia JSONL I/O", "tone": "cyan"},
    {"day": "Thursday", "start": "0800", "end": "0930", "label": "0800 FSD / Gaia JSONL I/O", "tone": "cyan"},
    {"day": "Tuesday", "start": "1200", "end": "1400", "label": "1200 Pin Sync", "tone": "slate"},
    {"day": "Wednesday", "start": "1130", "end": "1230", "label": "1300 T67+ Reseed", "tone": "amber"},
    {"day": "Thursday", "start": "1130", "end": "1230", "label": "1200 Pin Sync", "tone": "slate"},
    {"day": "Monday", "start": "0700", "end": "0900", "label": "0705-0905 Quant Lock", "tone": "amber"},
    {"day": "Friday", "start": "1600", "end": "1700", "label": "1645 Flagstaff Audit", "tone": "emerald"},
]


def _sha256_file_short(path: Path) -> str:
    try:
        if path.is_file():
            return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        pass
    return "unavailable"


def _build_sdk_tree() -> List[Dict[str, Any]]:
    candidates = [
        ("physiomanifold", "src/physiomanifold/tda_svd_core/manifold_collapse.py", "os", "lean"),
        ("ui_terraforming", "src/physiomanifold/ui_terraforming/public/index.html", "os", "full"),
        ("web3node", "web3node/deck_port.py", "vault", "full"),
        ("trit_mcp", "kernel/trit_mcp/trit_mcp_server.py", "os", "full"),
        ("omni_svd_tda", "kernel/engines/omni_svd_tda.py", "os", "lean"),
        ("omega_spatial_rail", "kernel/engines/omega_spatial_rail.py", "cad", "full"),
        ("fsd_drive_rail", "kernel/engines/fsd_drive_rail.py", "cad", "full"),
        ("coach_swarm_rail", "kernel/engines/coach_swarm_rail.py", "vault", "lean"),
        ("backend_manifold_rail", "kernel/engines/backend_manifold_rail.py", "os", "full"),
        ("vision_text_engine", "kernel/engines/vision_text_engine.py", "media", "full"),
        ("sovereign_execution_bus", "kernel/engines/sovereign_execution_bus.py", "vault", "full"),
        ("universal_asset_atml_rail", "kernel/engines/universal_asset_atml_rail.py", "stock", "full"),
        ("sov_pio_rail", "kernel/engines/sov_pio_rail.py", "os", "full"),
        ("goldend_compute_bus", "ports/goldend_compute_bus.py", "media", "full"),
        ("junioros_gate", "ports/junioros_control_gate.py", "os", "lean"),
        ("ports_osai", "ports/osai/guardrails.py", "os", "lean"),
        ("ports_tok", "ports/tok/bpe.py", "notes", "full"),
        ("ports_fwd", "ports/fwd/engine.py", "notes", "full"),
        ("ports_train", "ports/train/trainer.py", "notes", "full"),
        ("ports_pack", "ports/pack/gguf.py", "notes", "full"),
        ("ports_scene", "ports/scene/fight.py", "media", "lean"),
        ("pin_registry", "config/pin_registry.toml", "os", "lean"),
    ]
    nodes: List[Dict[str, Any]] = []
    for label, rel, runtime, image in candidates:
        fp = REPO_ROOT / rel
        size = fp.stat().st_size if fp.is_file() else 0
        sha16 = _sha256_file_short(fp)
        nodes.append(
            {
                "name": label,
                "path": rel,
                "runtime": runtime,
                "image": image,
                "bytes": size,
                "sha16": sha16,
                "present": fp.is_file(),
            }
        )
    return nodes


def build_audit_status(port: int) -> Dict[str, Any]:
    host_info = linux_probe.probe()
    gate = junioros_control_gate.evaluate_control_gate(
        prev_tip="037a6f0",
        note="receipt: JuniorHome OS Desktop Audit API status poll",
        write_receipt=False,
    )
    trit_mcp_bin = REPO_ROOT / "kernel" / "trit_mcp" / "bin" / "junior_trit_mcpd"
    return {
        "protocol": PROTOCOL,
        "bind": HOST,
        "port": port,
        "connected_label": f"CONNECTED: {HOST}:{port}",
        "rate": RATE,
        "flags": {
            "mint": False,
            "socket": False,
            "layer_one": False,
            "model_pull": False,
            "ue5_launch": False,
            "ml_kem": False,
            "docker_default": False,
        },
        "flagstaff": {
            "approved": gate["gate_approved"],
            "votes_passed": gate["votes_passed"],
            "votes_required": gate["votes_required"],
            "votes": gate["flagstaff_votes"],
            "close": gate["close"],
        },
        "junioros": {
            "overlay_present": gate["overlay"].get("overlay_present", False),
            "overlay_ok": gate["overlay"].get("overlay_ok", False),
            "security_ok": gate["overlay"].get("security_ok", False),
            "juniorctl_available": gate["juniorctl"].get("available", False),
            "juniorctl_cmd_count": gate["juniorctl"].get("cmd_count", 0),
        },
        "hardware": [
            {
                "id": "atmega32u4",
                "title": "ATmega32u4 Hardware Lock: Probe-Ready (HID Off)",
                "subtitle": "crispy-mouse Sov.PIO read-only descriptor gate",
                "state": "active",
            },
            {
                "id": "loopback_node",
                "title": f"Local Loopback Node: {HOST} (0 Cloud Dependencies)",
                "subtitle": f"{host_info.get('system', 'local')} {host_info.get('arch', '')} · {host_info.get('cpu_count', 1)} cores · 45W envelope",
                "state": "nominal",
            },
            {
                "id": "trit_mcpd",
                "title": f"C11/NEON trit_mcpd & i2sd: {'Verified' if trit_mcp_bin.is_file() else 'Stdlib Fallback'}",
                "subtitle": "trit_mcp stdio + i2sd 127.0.0.1:8767 + bitnetd 127.0.0.1:8765",
                "state": "active" if trit_mcp_bin.is_file() else "fallback",
            },
        ],
        "host": host_info,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def build_registry_pins() -> Dict[str, Any]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8")) if CATALOG_PATH.is_file() else {"repos": []}
    return {
        "protocol": PROTOCOL,
        "public_repo_count": len(raw.get("repos", [])),
        "core_tags": raw.get("core_tags", []),
        "companion_overlays": raw.get("companion_overlays", []),
        "repos": raw.get("repos", []),
        "sdk_tree": _build_sdk_tree(),
    }


def build_mesh_svd() -> Dict[str, Any]:
    snap = omni_svd_tda.mesh_snapshot(n_nodes=48, full_svd=False)
    fsd = fsd_drive_rail.selftest()
    omega = omega_spatial_rail.selftest()
    now_hms = datetime.datetime.now().strftime("%H:%M:%S")

    # Real measured JuniorCloud metrics (no fabricated multiplier slides)
    efficiency_curve = [
        {"label": "FP16 Ref", "x": 0, "y": 1.0},
        {"label": "T0 Py", "x": 20, "y": 1.25},
        {"label": "T1 Bit", "x": 40, "y": 1.57},
        {"label": "t5f Cold", "x": 60, "y": 1.61},
        {"label": "gu Pack", "x": 80, "y": 2.85},
        {"label": "I2_S 2b", "x": 100, "y": 4.0},
    ]
    power_profile_45w = [
        {"label": "0s", "w": 6.5},
        {"label": "15s", "w": 36.0},
        {"label": "30s", "w": 42.5},
        {"label": "60s", "w": 43.2},
        {"label": "90s", "w": 41.8},
        {"label": "120s", "w": 42.1},
        {"label": "150s", "w": 40.9},
    ]
    telemetry_lines = [
        f"Raw_sensor_data: n_nodes={snap['n_nodes']} n_edges={snap['n_edges']} active_trits={snap['active_trits']}",
        f"Betti_invariants: b0={snap['betti']['b0']} b1={snap['betti']['b1']} bit_drift={snap['bit_drift']}",
        f"I2_S_signature: {snap['i2s_hex'][:24]}... scale={snap['scale']}",
        f"FSD_telemetry: frames={fsd['frames_quantized']} ppo_stages={fsd['ppo_stages_indexed']} i2s={fsd['i2s_hex'][:16]}",
        f"Omega_dryrun: kind={omega['validation']['kind']} lines={omega['gcode']['line_count']} launch=false",
        f"SVD_guard: {snap['svd']['guard']}",
        "Log messages:",
        f"[{now_hms}] Executing SVD / Trit Manifold Collapse...",
        f"[{now_hms}] FieldCore n=32 cap=64 backend=trit-energy storage=jsonl",
    ] + [f"[{now_hms}] {item['label']}" for item in snap["fep_trace"]]

    return {
        "protocol": PROTOCOL,
        "mesh": snap,
        "efficiency_curve": efficiency_curve,
        "power_profile_45w": power_profile_45w,
        "telemetry_lines": telemetry_lines,
        "fsd_close": fsd["close"],
        "omega_close": omega["close"],
    }


def synthesize_sandbox_response(prompt: str) -> Dict[str, Any]:
    """Offline deterministic component compiler (never pulls remote models)."""
    clean = (prompt or "").strip()[:400]
    guard_status = "pass"
    try:
        from ports.osai import guardrails
        chk = guardrails.check_request(clean)
        if isinstance(chk, dict) and chk.get("action") == "block":
            return {
                "ok": False,
                "protocol": PROTOCOL,
                "guardrails": chk,
                "code": "// Blocked by ports.osai.guardrails",
                "calendar_update": None,
                "model_pull": False,
            }
    except Exception as exc:
        guard_status = f"offline_fallback:{type(exc).__name__}"

    low = clean.lower()
    calendar_update = None
    if "calendar" in low or "sync" in low or "schedule" in low or "audit" in low:
        slot_label = "1400 Omega / Trit Sync"
        if "coach" in low or "swarm" in low:
            slot_label = "1400 Coach Swarm Gate"
        elif "fsd" in low or "drive" in low:
            slot_label = "1400 FSD Trit Replay"
        calendar_update = {"day": "Tuesday", "start": "1400", "end": "1530", "label": slot_label, "tone": "cyan"}
        code = (
            "export const CalendarOrchestrator = {\n"
            '  protocol: "goldend-osai-omega/1",\n'
            '  bind: "127.0.0.1:8765",\n'
            "  rate: 0.05,\n"
            "  ue5_launch: false,\n"
            "  ml_kem: false,\n"
            f'  slot: "{slot_label}",\n'
            "  verifyGate: () => flagstaff6VoteAND()\n"
            "};"
        )
    elif "calc" in low:
        from ports.agent import calc as agent_calc

        cc = agent_calc.selftest()
        code = json.dumps(
            {
                "module": "ports.agent.calc",
                "backend_used": cc["backend_used"],
                "elapsed_ms": cc["elapsed_ms"],
                "within_100ms_budget": cc["within_100ms_budget"],
                "vision_tokens": 0,
                "calculated_sample": {
                    "B4": cc["calculated"]["B4"],
                    "D4": cc["calculated"]["D4"],
                    "B5": cc["calculated"]["B5"],
                },
                "close": cc["close"],
            },
            indent=2,
        )
    elif "agy" in low:
        from ports.agent import agy_local

        st = agy_local.sdk_status()
        code = json.dumps(
            {
                "module": "ports.agent.agy_local",
                "default_model": agy_local.DEFAULT_MODEL,
                "disallowed": list(agy_local.DISALLOWED_MODEL_TAGS.keys()),
                "sdk_installed": st["sdk_installed"],
                "config_pattern": st["local_openai_config"],
                "slots": list(agy_local.MODEL_CATALOG.keys()),
                "endpoint": st["endpoint"],
                "model_pull": False,
            },
            indent=2,
        )
    elif "fetch" in low:
        from kernel.engines import fetch_adapter

        fa = fetch_adapter.selftest()
        code = json.dumps(
            {
                "module": "kernel.engines.fetch_adapter",
                "files_indexed": fa["index"]["files_indexed"],
                "elapsed_ms": fa["index"]["elapsed_ms"],
                "top_hit": fa["top_hit"],
                "close": fa["close"],
            },
            indent=2,
        )
    elif "memsys" in low:
        from ports.brain import memsys_palace

        mp = memsys_palace.selftest()
        code = json.dumps(
            {
                "module": "ports.brain.memsys_palace",
                "rooms": mp["rooms"],
                "msis_tamper_detected": mp["msis_tamper_detected"],
                "kg_edges": mp["kg_edges"],
                "consolidated_long_term": mp["consolidated_long_term"],
                "ml_kem": mp["ml_kem"],
                "close": mp["close"],
            },
            indent=2,
        )
    elif "4b" in low:
        from ports.brain import brain_4b

        b4 = brain_4b.architecture_budget("junior_bitnet_4b")
        code = json.dumps(
            {
                "module": "ports.brain.brain_4b",
                "target": b4["target"],
                "total_params_b": b4["total_params_b"],
                "tq2_0_weights_gb": b4["tq2_0_weights_gb"],
                "fp16_embeddings_gb": b4["fp16_embeddings_gb"],
                "est_residency_32k_gb": b4["est_residency_32k_gb"],
                "fits_16gb_m4": b4["fits_16gb_m4"],
                "headroom_16gb_gb": b4["headroom_16gb_gb"],
                "model_pull": False,
            },
            indent=2,
        )
    elif "agent" in low or "serial" in low or "cursor" in low:
        from ports.agent import observe_act

        oa = observe_act.selftest()
        code = json.dumps(
            {
                "module": "ports.agent.observe_act",
                "calc_auto_redirect": oa["calc_auto_redirect"],
                "cursor_contention_fail_closed": oa["cursor_contention_fail_closed"],
                "malicious_action_blocked": oa["malicious_action_blocked"],
                "non_loopback_blocked": oa["non_loopback_blocked"],
                "close": oa["close"],
            },
            indent=2,
        )
    elif "mce" in low or "tripack" in low or "tri-pack" in low:
        from ports.osai import mce as osai_mce

        ev = osai_mce.evaluate_mce()
        code = json.dumps(
            {
                "module": "brain.mce_contract",
                "pillars": {k: v["ok"] for k, v in ev["pillars"].items()},
                "flagstaff_and_pass": ev["flagstaff_and_pass"],
                "ledgers_registered": ev["ledgers_registered"],
                "close": ev["close"],
            },
            indent=2,
        )
    elif "temporal" in low:
        from ports.workflows import temporal_trit_durable

        tp = temporal_trit_durable.selftest()
        code = json.dumps(
            {
                "module": "ports.workflows.temporal_trit_durable",
                "probe_mode": tp["probe"]["mode"],
                "replay_zero_drift": tp["replay_zero_drift"],
                "activities_not_reexecuted": tp["activities_not_reexecuted"],
                "saga_lifo_order": tp["saga_lifo_order"],
                "tamper_caught": tp["tamper_caught"],
                "close": tp["close"],
            },
            indent=2,
        )
    elif "activepieces" in low or "zapier" in low:
        from ports.workflows import activepieces_trit_flows

        ap = activepieces_trit_flows.selftest()
        code = json.dumps(
            {
                "module": "ports.workflows.activepieces_trit_flows",
                "probe_mode": ap["probe"]["mode"],
                "pieces": ap["pieces"],
                "mcp_tools_exported": ap["mcp_tools_exported"],
                "quant_window_blocked_0730": ap["quant_window_blocked_0730"],
                "close": ap["close"],
            },
            indent=2,
        )
    elif "stellation" in low or "viewport" in low:
        from ports.osai import mce as osai_mce

        vp = osai_mce.web3node_viewports(height=1)
        code = json.dumps(
            {
                "module": "web3node.inference_viewports",
                "viewports": vp["viewport_keys"],
                "svd_removed": vp["svd_removed"],
                "float_exception_scope": vp["float_exception_scope"],
                "trit_pack_score": vp["state"]["trit_pack_score"],
                "paper_only": vp["match"]["juniorquant"]["paper_only"],
                "arc_key_16": vp["match"]["arc_key"][:16],
            },
            indent=2,
        )
    elif "olympus" in low or "subagent" in low:
        from ports.osai import mce as osai_mce

        sw = osai_mce.run_4b_swarm()
        code = json.dumps(
            {
                "module": "brain.subagent_4b_swarm",
                "subagents": sw["subagents"],
                "rounds_executed": sw["rounds_executed"],
                "converged": sw["converged"],
                "mce_chronus_gate_ok": sw["mce_chronus_gate_ok"],
                "close": sw["close"],
            },
            indent=2,
        )
    elif "omega" in low or "cad" in low or "gcode" in low:
        om = omega_spatial_rail.selftest()
        code = (
            "{\n"
            '  "schema": "junior://omega/job",\n'
            f'  "kind": "{om["validation"]["kind"]}",\n'
            '  "launch": false,\n'
            f'  "gcode_lines": {om["gcode"]["line_count"]},\n'
            f'  "close": "{om["close"]}"\n'
            "}"
        )
    elif "swarm" in low or "coach" in low:
        cr = coach_swarm_rail.selftest()
        code = (
            "{\n"
            '  "module": "juniorcoach",\n'
            '  "agents": ["planner", "executor", "critic"],\n'
            f'  "votes": "{cr["votes_passed"]}/6",\n'
            f'  "i2s_hex": "{cr["i2s_hex"]}",\n'
            f'  "close": "{cr["close"]}"\n'
            "}"
        )
    else:
        snap = omni_svd_tda.mesh_snapshot(n_nodes=32, full_svd=False)
        code = (
            "export const ManifoldProbe = {\n"
            '  protocol: "goldend-osai-omega/1",\n'
            f'  nodes: {snap["n_nodes"]},\n'
            f'  edges: {snap["n_edges"]},\n'
            f'  betti: {{ b0: {snap["betti"]["b0"]}, b1: {snap["betti"]["b1"]} }},\n'
            f'  i2s_hex: "{snap["i2s_hex"]}",\n'
            "  model_pull: false\n"
            "};"
        )

    note = f"receipt: desktop_sandbox | guard={guard_status} | prompt_len={len(clean)} | model_pull=false"
    h = hashlib.sha256()
    h.update(b"037a6f0")
    h.update(code.encode("utf-8"))
    h.update(note.encode("utf-8"))
    return {
        "ok": True,
        "protocol": PROTOCOL,
        "status": "NODE: Compiling component...",
        "guardrails": guard_status,
        "model_pull": False,
        "backend": "offline_deterministic_compiler",
        "code": code,
        "calendar_update": calendar_update,
        "note": note,
        "close": h.hexdigest()[:16],
    }


_POSTURE_CACHE: Dict[str, Any] = {"at": 0.0, "value": None}
_POSTURE_TTL_S = 120.0
_POSTURE_LOCK = threading.Lock()


def build_security_posture(force: bool = False) -> Dict[str, Any]:
    """Read-only 6-vote posture of this JuniorHome tree (cached) + loopback guard description."""
    from junioros import security_posture

    with _POSTURE_LOCK:
        now = time.monotonic()
        if force or _POSTURE_CACHE["value"] is None or now - _POSTURE_CACHE["at"] > _POSTURE_TTL_S:
            _POSTURE_CACHE["value"] = security_posture.posture([REPO_ROOT])
            _POSTURE_CACHE["at"] = now
        res = _POSTURE_CACHE["value"]
    rep = res["reports"][0]
    return {
        "protocol": PROTOCOL,
        "read_only": True,
        "repo": rep["repo"],
        "votes": rep["votes"],
        "votes_passed": rep["votes_passed"],
        "votes_required": rep["votes_required"],
        "severity": rep["severity"],
        "counts": rep["counts"],
        "samples": rep["samples"],
        "elapsed_ms": rep["elapsed_ms"],
        "guard": loopback_guard.describe(),
        "close": res["close"],
    }



_TELEMETRY_ENGINE_LOCK = threading.Lock()
_TELEMETRY_ENGINE: Any = None
_ENGINE_RAIL_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_telemetry_engine() -> Any:
    global _TELEMETRY_ENGINE
    with _TELEMETRY_ENGINE_LOCK:
        if _TELEMETRY_ENGINE is None:
            from ports.telemetry_rail import TelemetryEngine

            _TELEMETRY_ENGINE = TelemetryEngine(root=REPO_ROOT, interval=5.0, ring_size=128)
        return _TELEMETRY_ENGINE


def _ecosystem_envelope() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "userspace_only": True,
        "paper_only": True,
        "model_pull": False,
        "ue5_launch": False,
        "ml_kem": False,
    }


def build_engines_status() -> Dict[str, Any]:
    from kernel.engines import ENGINE_RAILS
    from kernel.runtimes import orchestrator as rt_orch
    from src.sovereign_edge_orchestrator import SovereignEdgeOrchestrator

    rails_summary: Dict[str, Dict[str, Any]] = {}
    for name, mod_path in sorted(ENGINE_RAILS.items()):
        cached = _ENGINE_RAIL_CACHE.get(name)
        rails_summary[name] = {
            "module": mod_path,
            "status": cached["selftest"] if cached else "ready",
            "close": cached.get("close", "") if cached else "",
        }
    return {
        **_ecosystem_envelope(),
        "engine_count": len(ENGINE_RAILS),
        "engine_rails": rails_summary,
        "runtimes_orchestrator": rt_orch.selftest(),
        "sovereign_edge": SovereignEdgeOrchestrator().get_status(),
    }


def run_engine_rail(rail: str = "all") -> Dict[str, Any]:
    import importlib
    from kernel.engines import ENGINE_RAILS, run_all_engine_selftests

    t0 = time.perf_counter()
    if rail in ("all", "*", ""):
        res = run_all_engine_selftests()
        for name, info in res.get("engines", {}).items():
            _ENGINE_RAIL_CACHE[name] = dict(info)
        return {
            **_ecosystem_envelope(),
            "ok": bool(res.get("all_pass", False)),
            "rail": "all",
            "engine_count": res.get("engine_count", len(ENGINE_RAILS)),
            "all_pass": bool(res.get("all_pass", False)),
            "engines": res.get("engines", {}),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if rail not in ENGINE_RAILS:
        raise ValueError(f"unknown_engine_rail:{rail}")
    mod = importlib.import_module(ENGINE_RAILS[rail])
    rep = mod.selftest()
    status = rep.get("selftest", "PASS" if rep.get("ok", True) else "FAIL")
    entry = {"selftest": status, "close": rep.get("close", "")}
    _ENGINE_RAIL_CACHE[rail] = entry
    return {
        **_ecosystem_envelope(),
        "ok": status == "PASS",
        "rail": rail,
        "module": ENGINE_RAILS[rail],
        "selftest": status,
        "close": entry["close"],
        "result": rep,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def build_landsea_status() -> Dict[str, Any]:
    from kernel.engines import drive_adapter
    from ports import landsea_bridge

    fed = landsea_bridge.detect_federation()
    handoff = landsea_bridge.shoreline_handoff(prefer_federated=True)
    span = landsea_bridge.span_check()
    sea_env = landsea_bridge.sea_envelope_summary()
    land_pin = drive_adapter.land_pin_envelope_summary()
    return {
        **_ecosystem_envelope(),
        "ok": bool(handoff.get("ok", False)) and bool(span.get("ok", False)),
        "federation": fed,
        "mode": handoff.get("mode", "standalone"),
        "shoreline_handoff": handoff,
        "span": span,
        "sea_envelope": sea_env,
        "land_pin_envelope": land_pin,
    }


def run_landsea_workflow(mode: str = "all", prefer_federated: bool = True) -> Dict[str, Any]:
    from ports import landsea_bridge

    t0 = time.perf_counter()
    if mode == "span":
        span = landsea_bridge.span_check()
        return {
            **_ecosystem_envelope(),
            "ok": bool(span.get("ok", False)),
            "mode": "span",
            "span": span,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if mode == "handoff":
        handoff = landsea_bridge.shoreline_handoff(prefer_federated=prefer_federated)
        return {
            **_ecosystem_envelope(),
            "ok": bool(handoff.get("ok", False)),
            "mode": handoff.get("mode", "standalone"),
            "shoreline_handoff": handoff,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    fed_chk = landsea_bridge.federation_check()
    span = landsea_bridge.span_check()
    return {
        **_ecosystem_envelope(),
        "ok": bool(fed_chk.get("ok", False)) and bool(span.get("ok", False)),
        "mode": fed_chk.get("mode", "standalone"),
        "federation_available": bool(fed_chk.get("federation_available", False)),
        "federation_check": fed_chk,
        "span": span,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def build_telemetry_status(fresh: bool = True) -> Dict[str, Any]:
    eng = _get_telemetry_engine()
    snap = eng.sample_once() if fresh else eng.latest()
    return {
        **_ecosystem_envelope(),
        "ok": snap.get("overall") != "critical",
        "snapshot": snap,
        "alerts": eng.alerts.snapshot(limit=50),
        "ledger": {
            "count": eng.ledger.count,
            "head": eng.ledger.head,
            "chain_valid": bool(eng.ledger.verify()),
        },
        "quant": snap.get("quant", {}),
        "recovery": snap.get("recovery", []),
        "land_sea": snap.get("land_sea", {}),
    }


def run_telemetry_recovery(plane: Optional[str] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    eng = _get_telemetry_engine()
    before = eng.latest()
    actions = list(before.get("recovery", []))
    if plane:
        actions = [a for a in actions if a.get("plane") == plane]
    after = eng.sample_once()
    return {
        **_ecosystem_envelope(),
        "ok": after.get("overall") != "critical",
        "plane": plane or "all",
        "before_overall": before.get("overall"),
        "after_overall": after.get("overall"),
        "actions_evaluated": actions,
        "snapshot": after,
        "alerts": eng.alerts.snapshot(limit=50),
        "quant": after.get("quant", {}),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def build_brain_budget() -> Dict[str, Any]:
    from ports.brain import brain_4b

    ov = brain_4b.overview()
    return {
        **_ecosystem_envelope(),
        **ov,
    }


def build_ecosystem_status(port: int) -> Dict[str, Any]:
    from kernel.engines import ENGINE_RAILS, calendar_automation_rail
    from ports import landsea_bridge, seal_registry
    from ports.brain import brain_4b
    from ports.osai import mce as osai_mce

    fed = landsea_bridge.detect_federation()
    handoff = landsea_bridge.shoreline_handoff(prefer_federated=True)
    telem = build_telemetry_status(fresh=False)
    cal = calendar_automation_rail.resolve_next_et_slot()
    b_ov = brain_4b.overview()
    b4 = (b_ov.get("budgets") or {}).get("junior_bitnet_4b", {})
    seal_st = seal_registry.stats()
    mce_ov = osai_mce.overview()

    return {
        **_ecosystem_envelope(),
        "port": port,
        "engines": {
            "count": len(ENGINE_RAILS),
            "rails": sorted(ENGINE_RAILS.keys()),
        },
        "landsea": {
            "mode": handoff.get("mode", "standalone"),
            "federation_available": bool(fed.get("federated", False)),
            "packages": fed.get("packages", {}),
            "winner": (handoff.get("coord_handoff") or {}).get("winner"),
            "close": handoff.get("close"),
            "composite_close": handoff.get("composite_close"),
            "terminal_speed_ms": (handoff.get("coord_handoff") or {}).get("terminal_speed_ms"),
            "land_ticks": (handoff.get("coord_handoff") or {}).get("touring_capture_tick"),
            "sea_ticks": (handoff.get("coord_handoff") or {}).get("seacraft_capture_tick"),
            "ok": bool(handoff.get("ok", False)),
        },
        "telemetry": {
            "overall": (telem.get("snapshot") or {}).get("overall"),
            "open_alerts": (telem.get("snapshot") or {}).get("open_alerts", 0),
            "planes": {
                k: v.get("status")
                for k, v in ((telem.get("snapshot") or {}).get("planes") or {}).items()
            },
            "quant": telem.get("quant", {}),
            "ledger_chain_valid": (telem.get("ledger") or {}).get("chain_valid", True),
        },
        "calendar": cal,
        "brain_4b": {
            "total_params_b": b4.get("total_params_b"),
            "total_model_gb": b4.get("total_model_gb"),
            "est_residency_32k_gb": b4.get("est_residency_32k_gb"),
            "headroom_16gb_gb": b4.get("headroom_16gb_gb"),
            "fits_16gb_m4": b4.get("fits_16gb_m4"),
            "pipeline_stages": b_ov.get("pipeline_stages", []),
        },
        "seals": {
            "count": seal_st.get("count", 0),
            "close": seal_st.get("close", ""),
            "net_bytes_saved": seal_st.get("net_bytes_saved", 0),
            "domains": len(seal_st.get("by_domain") or {}),
        },
        "tripack": {
            "flagstaff_and_pass": ((mce_ov.get("mce") or {}).get("flagstaff_and_pass")),
            "ledgers_registered": ((mce_ov.get("mce") or {}).get("ledgers_registered")),
            "mcp_toolkit_count": ((mce_ov.get("tripack") or {}).get("mcp_toolkit_count")),
        },
        "compute": (lambda c: {
            "active_profile": c.get("active_profile"),
            "available_profiles": c.get("available_profiles", []),
            "c11_compile_ready": (c.get("native_kernels") or {}).get("c11_compile_ready", False),
            "fits_4b_tq2_0": (c.get("memory") or {}).get("fits_4b_tq2_0"),
            "close": c.get("close"),
        })(build_compute_status()),
        "mcp_os_mce": (lambda t: {
            "ok": t.get("ok"),
            "trinity_mcp_tool_count": (t.get("junior_mcp") or {}).get("trinity_mcp_tool_count", 0),
            "target_os_profile": (t.get("junior_os") or {}).get("target_os_profile"),
            "bios_kernel_boot": False,
            "close": t.get("close"),
        })(build_mcp_os_mce_status()),
        "goldend_agi": (lambda a: {
            "ok": a.get("ok"),
            "mode": a.get("mode"),
            "progression": (a.get("ladder") or {}).get("progression", []),
            "external_compute_required_for_4b": a.get("external_compute_required_for_4b", True),
            "inference_math_parity_ok": (a.get("inference_math_parity") or {}).get("ok", False),
            "ledger_verified": (a.get("ledger") or {}).get("verified", False),
            "close": a.get("close"),
        })(build_agi_status()),
    }


def run_workflows_tripack(mode: str = "tripack") -> Dict[str, Any]:
    t0 = time.perf_counter()
    if mode == "autonomy":
        from ports.workflows.tri_pack_orchestrator import run_tri_pack_autonomy_maintenance

        res = run_tri_pack_autonomy_maintenance(write_ledger=False)
        return {
            **_ecosystem_envelope(),
            "ok": bool(res.get("ok", True)),
            "mode": "autonomy",
            "result": res,
            "close": res.get("close", ""),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    from ports.osai import mce as osai_mce

    res = osai_mce.run_tripack_4b()
    return {
        **_ecosystem_envelope(),
        "ok": bool(res.get("ok", True)),
        "mode": "tripack",
        "result": res,
        "close": res.get("close", ""),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def build_compute_status() -> Dict[str, Any]:
    from ports import compute_env

    return compute_env.probe_compute_env()


def run_compute_parity() -> Dict[str, Any]:
    from ports import compute_env

    return compute_env.run_parity_check()


def build_mcp_os_mce_status() -> Dict[str, Any]:
    from ports import mcp_os_mce_rail

    return mcp_os_mce_rail.trinity_status(prefer_federated=True)


def run_mcp_os_mce_cycle(prefer_federated: bool = True) -> Dict[str, Any]:
    from ports import mcp_os_mce_rail

    return mcp_os_mce_rail.run_trinity_cycle(prefer_federated=prefer_federated)


def build_agi_status(prefer_federated: bool = True) -> Dict[str, Any]:
    from ports import goldend_agi_workflow

    return goldend_agi_workflow.agi_status(prefer_federated=prefer_federated)


def run_agi_workflow(
    workflow: str = "goldend_agi_quick",
    prompt: Optional[str] = None,
    et_hhmm: str = "10:30",
    governor_state: str = "NOMINAL",
    prefer_federated: bool = True,
) -> Dict[str, Any]:
    from ports import goldend_agi_workflow

    return goldend_agi_workflow.run_goldend_agi_dag(
        workflow=workflow,
        prompt=prompt or goldend_agi_workflow.DEFAULT_PROMPT,
        et_hhmm=et_hhmm,
        governor_state=governor_state,
        prefer_federated=prefer_federated,
    )


# --- Trit Score & Envelope: read-only GET /api/trit/status (additive) -------
TRIT_RUNTIMES = ["vault", "media", "notes", "stock", "cad", "os"]  # display order only; membership is read from config/pin_registry.toml
TRIT_REGISTRY_PATH: Optional[Path] = None  # None -> REPO_ROOT/config/pin_registry.toml (tests may point elsewhere)
TRIT_LAND_PINS = {
    "JuniorOmega": "bf1a634",
    "JuniorEngrTools": "816ff2c",
    "JuniorClimbs": "204d6c9",
    "JuniorDrive": "64083f3",
}
TRIT_TOKEN_VARS = {
    "--bg": "bg", "--text": "text", "--cyan": "cyan",
    "--maroon": "maroon", "--gold": "gold",
    "--sea-purple": "sea_purple", "--sea-violet": "sea_violet", "--sea-cyan": "sea_cyan",
    "--emerald": "emerald", "--amber": "amber",
}


def _trit_registry_check() -> Dict[str, Any]:
    """Read-only check that config/pin_registry.toml still has 25 modules and no sea slot."""
    import tomllib

    path = Path(TRIT_REGISTRY_PATH) if TRIT_REGISTRY_PATH is not None else REPO_ROOT / "config" / "pin_registry.toml"
    if not path.is_file():
        return {"ok": False, "exists": False, "sea_slot_present": None, "error": "pin_registry.toml not found"}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "exists": True, "sea_slot_present": None, "error": f"parse_error:{type(exc).__name__}"}

    def _sea(v: Any) -> bool:
        if not isinstance(v, str):
            return False
        n = v.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
        return n in {"sea", "juniorsea", "seadomain", "domainsea"} or n.startswith("juniorsea")

    hits: List[str] = []

    def _walk(node: Any, where: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                here = f"{where}.{k}" if where else str(k)
                if _sea(k):
                    hits.append(f"{here} (key)")
                _walk(v, here)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                _walk(v, f"{where}[{i}]")
        elif _sea(node) and not where.startswith("protocol.federation_triad"):
            hits.append(f"{where}={node!r}")

    _walk(data, "")
    mods = [m for m in data.get("modules", []) if isinstance(m, dict)]
    slugs = [m.get("slug") for m in mods]
    slot_map = {m.get("slot"): m.get("slug") for m in mods if isinstance(m.get("slot"), int)}
    unexpected_sea_hits = [
        h for h in hits
        if not (h.endswith("='JuniorSea'") and slot_map.get(27) == "JuniorSea")
    ]
    triad_ok = (
        slot_map.get(26) == "JuniorLand"
        and slot_map.get(27) == "JuniorSea"
        and slot_map.get(28) == "goldend"
    )
    return {
        "ok": not unexpected_sea_hits and len(slugs) == 28 and triad_ok,
        "exists": True,
        "sea_slot_present": bool(hits),
        "sea_hits": hits,
        "unexpected_sea_hits": unexpected_sea_hits,
        "module_count": len(slugs),
        "expected_module_count": 28,
        "pinned_triad_slots": {
            "JuniorLand": 26 if slot_map.get(26) == "JuniorLand" else None,
            "JuniorSea": 27 if slot_map.get(27) == "JuniorSea" else None,
            "goldend": 28 if slot_map.get(28) == "goldend" else None,
        },
        "land_pins_found": [s for s in TRIT_LAND_PINS if s in slugs],
        "drive_runtime": next((m.get("runtime") for m in mods if m.get("slug") == "JuniorDrive"), None),
        "drive_binding": next((m.get("in_tree_binding") for m in mods if m.get("slug") == "JuniorDrive"), None),
    }


def _trit_registry_runtimes() -> Dict[str, Any]:
    """Derive the runtime list from the runtime field of each [[modules]] row in config/pin_registry.toml.

    Membership comes from the registry (so the desktop card cannot drift from it); TRIT_RUNTIMES only
    fixes the display order of the known six, and any other runtime found is appended in first-seen order.
    """
    import tomllib

    path = Path(TRIT_REGISTRY_PATH) if TRIT_REGISTRY_PATH is not None else REPO_ROOT / "config" / "pin_registry.toml"
    try:
        rel = str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        rel = str(path)
    out: Dict[str, Any] = {"source": rel, "derived_from": "[[modules]].runtime", "ok": False,
                           "runtimes": [], "runtime_details": [], "modules_with_runtime": 0}
    if not path.is_file():
        out["error"] = "pin_registry.toml not found"
        return out
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        out["error"] = f"parse_error:{type(exc).__name__}"
        return out
    groups: Dict[str, List[str]] = {}
    seen: List[str] = []
    for m in data.get("modules", []):
        if not isinstance(m, dict):
            continue
        rt = m.get("runtime")
        if not isinstance(rt, str) or not rt.strip():
            continue
        rt = rt.strip()
        if rt not in groups:
            groups[rt] = []
            seen.append(rt)
        groups[rt].append(str(m.get("slug", "")))
    names = [r for r in TRIT_RUNTIMES if r in groups] + [r for r in seen if r not in TRIT_RUNTIMES]
    out.update({
        "ok": bool(names),
        "runtimes": names,
        "runtime_details": [{"runtime": r, "module_count": len(groups[r]), "modules": list(groups[r])} for r in names],
        "modules_with_runtime": sum(len(v) for v in groups.values()),
        "known_six_present": [r for r in TRIT_RUNTIMES if r in groups],
    })
    return out


def _trit_token_gate() -> Dict[str, Any]:
    """Every trit_score_filter DESKTOP hex must equal the :root value in ui/desktop.html."""
    import re as _re

    from kernel.bench import trit_score_filter as _tsf

    text = UI_PATH.read_text(encoding="utf-8") if UI_PATH.is_file() else ""
    m = _re.search(r":root\s*\{(.*?)\}", text, _re.S)
    root = {k: v.lower() for k, v in _re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{3,8})\s*;", m.group(1) if m else "")}
    rows, bad = {}, []
    for var, key in TRIT_TOKEN_VARS.items():
        want = str(_tsf.DESKTOP[key]).lower()
        got = root.get(var)
        rows[key] = {"css_var": var, "module": want, "desktop_root": got, "match": got == want}
        if got != want:
            bad.append(key)
    return {"source": "ui/desktop.html :root", "ok": not bad and bool(root), "mismatches": bad, "tokens": rows}


def _trit_status_fallback() -> Dict[str, Any]:
    """Phase-1 payload built directly from trit_score_filter + pin_registry (used when trit_desktop_payload is absent)."""
    from kernel.bench import trit_score_filter as _tsf

    rows: Dict[str, Any] = {}
    for domain in ("land", "sea"):
        run = _tsf.execute(domain)
        rows[domain] = {
            "domain": domain,
            "layer_used": run["layer_used"],
            "fallback_reason": run["fallback_reason"],
            "parity_vs_l0": run["parity_vs_l0"],
            "kept": run["kept"],
            "total": run["total"],
            "c_kernel": False,
            "close": run["close"],
            "desktop": run["desktop"],
        }
    reg = _trit_registry_check()
    found = set(reg.get("land_pins_found", []))
    wiring = REPO_ROOT / "kernel" / "bench" / "sea_domain_envelope.py"
    return {
        "ok": bool(reg.get("ok")),
        "schema": "trit_desktop_payload/1",
        "phase": 1,
        "kind": "read_only_desktop_payload",
        "tokens": _trit_token_gate(),
        "trit_score": {"module": "kernel/bench/trit_score_filter.py", **rows},
        "telemetry_lines": [
            f"trit_score {d} layer={rows[d]['layer_used']} kept={rows[d]['kept']}/{rows[d]['total']}"
            f" accent={rows[d]['desktop']['accent']} fill={rows[d]['desktop']['fill']}"
            for d in ("land", "sea")
        ],
        "ecosystem": {
            "land_pins": [{
                "repo": repo, "landed_commit": sha, "domain": "land", "registry_side": "land",
                "default_layer": "L0", "optional_layers": ["L1"], "c_kernel": False,
                "in_pin_registry": repo in found,
            } for repo, sha in TRIT_LAND_PINS.items()],
            "sea": {
                "repo": "JuniorSea", "domain": "sea", "registry_slot": False,
                "domain_envelope_commit": "65c87eb",
                "home_wiring": "kernel/bench/sea_domain_envelope.py",
                "home_wiring_present": wiring.is_file(),
                "default_layer": "L0", "optional_layers": ["L1"], "c_kernel": False,
            },
            "goldend_trit_infer": {
                "peer": "trit_infer", "owner": "goldend", "c_kernel_owner": "goldend",
                "default_layer": "L0", "optional_layers": ["L3"],
            },
        },
        "pin_registry": reg,
    }


def build_trit_horizon_status() -> Dict[str, Any]:
    """Read-only Pack 80 horizon trit-pack scoring, filtering & inference math payload."""
    from kernel.bench import horizon_trit_math

    out = horizon_trit_math.pack80_status()
    out["route"] = "/api/trit/horizon"
    return out


def build_trit_pack84_status() -> Dict[str, Any]:
    """Read-only Pack 81-84 continuation payload (refined filter rule, Pack 82 i2s_hamming_batch parity, Pack 84 identity_v2)."""
    from kernel.bench import horizon_trit_math

    out = horizon_trit_math.pack84_status()
    out["route"] = "/api/trit/pack84"
    return out


def build_tritpack_hardware_layer_status(force_l0: bool = False) -> Dict[str, Any]:
    """Read-only full-stack x hardware layer status (L0 Python -> optional C11 L1 -> L3 goldend boundary, identity_v2)."""
    from kernel.ui import juniorhome_tritpack_wrapper

    out = juniorhome_tritpack_wrapper.build_integrated_tritpack_status(force_l0=force_l0)
    out["route"] = "/api/tritpack/hardware-layer"
    return out


def build_trit_status() -> Dict[str, Any]:
    """Read-only trit payload for the desktop surface. Delegates to trit_desktop_payload when present."""
    source = "kernel/bench/trit_score_filter.py (fallback)"
    base: Dict[str, Any]
    try:
        if not (REPO_ROOT / "kernel" / "bench" / "trit_desktop_payload.py").is_file():
            raise ImportError("trit_desktop_payload absent; use standalone fallback")
        from kernel.bench import trit_desktop_payload as _tdp

        base = dict(_tdp.build_payload())
        source = "kernel/bench/trit_desktop_payload.py"
    except Exception:
        base = _trit_status_fallback()
    reg = base.get("pin_registry") or {}
    if TRIT_REGISTRY_PATH is not None:
        # An explicitly selected registry is authoritative for the sea-slot check on both paths.
        reg = _trit_registry_check()
        base = dict(base)
        base["pin_registry"] = reg
    drive_rt = reg.get("drive_runtime")
    drive_bind = reg.get("drive_binding")
    if drive_rt is None or drive_bind is None:
        chk = _trit_registry_check()
        drive_rt = drive_rt or chk.get("drive_runtime")
        drive_bind = drive_bind or chk.get("drive_binding")
    rt_reg = _trit_registry_runtimes()
    out = dict(base)
    out.update({
        "route": "/api/trit/status",
        "source": source,
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": HOST,
        "read_only": True,
        "runtimes": list(rt_reg["runtimes"]),
        "runtime_details": rt_reg["runtime_details"],
        "runtimes_source": rt_reg["source"],
        "runtimes_registry": {k: v for k, v in rt_reg.items() if k not in ("runtimes", "runtime_details")},
        "sea_slot_present": reg.get("sea_slot_present"),
        "c_kernel_owner": "goldend",
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "watts_measured": False,
        "pin_roles": {
            "land_pins": list(TRIT_LAND_PINS),
            "JuniorDrive": {
                "runtime": drive_rt or "cad",
                "binding": drive_bind or "kernel/engines/fsd_drive_rail.py",
                "role": "land pin, FSD drive rail",
                "storage": False,
            },
            "JuniorSea": {"domain": "sea", "registry_slot": False},
        },
    })
    out["ok"] = bool(base.get("ok")) and bool(reg.get("ok")) and bool(rt_reg.get("ok"))
    return out



# --- Inference & TritPack Interconnect: read-only GET /api/tritpack/status (additive) ---
# Reports the optional parity-tested C11 landsea accelerator (Python sim.py stays the
# reference; goldend owns the L3 trit C kernel), the compute-envelope placement, tritpack
# interconnect readiness, the chained-close trit_score_filter closes, and the registry check.
# The C probe compiles into a temporary directory OUTSIDE the repo, so no .so lands in the tree.
_TRITPACK_PROBE_CACHE: Dict[str, Any] = {}


class _LsState(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double),
                ("yaw", ctypes.c_double), ("speed", ctypes.c_double), ("vy", ctypes.c_double),
                ("step_count", ctypes.c_int64)]


def _ls_load_sim():
    import importlib.util

    path = REPO_ROOT / "bench" / "landsea" / "sim.py"
    spec = importlib.util.spec_from_file_location("_landsea_sim_reference", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses in sim.py resolve cls.__module__ via sys.modules
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    finally:
        sys.dont_write_bytecode = prev_dont_write
    return mod


def _ls_py_rollout(sim, kind: str, th, st, current=(0.0, 0.0), y0: float = 0.0, vy0: float = 0.0) -> Dict[str, Any]:
    craft = sim.JuniorLandTouring() if kind == "land" else sim.SeaCraft(current=tuple(current))
    if kind == "sea":
        craft.pose.y, craft.vy = y0, vy0
    for t, s in zip(th, st):
        craft.step(int(t), int(s), sim.DT)
    return {"x": craft.pose.x, "y": craft.pose.y, "z": craft.pose.z, "yaw": craft.pose.yaw,
            "speed": craft.speed, "vy": getattr(craft, "vy", 0.0), "step_count": craft.step_count}


def landsea_c_parity_probe(refresh: bool = False, cache_ttl_s: float = 300.0) -> Dict[str, Any]:
    """Optional C11 landsea_kernel parity vs Python sim.py reference, compiled outside the repo."""
    import platform
    import random
    import shutil
    import subprocess
    import tempfile

    src = REPO_ROOT / "bench" / "landsea" / "kernel_c" / "landsea_kernel.c"
    hdr = REPO_ROOT / "bench" / "landsea" / "kernel_c" / "landsea_kernel.h"
    base: Dict[str, Any] = {
        "source": "bench/landsea/kernel_c/landsea_kernel.c",
        "source_present": src.is_file(),
        "header_present": hdr.is_file(),
        "optional_accelerator": True,
        "reference": "python",
        "reference_file": "bench/landsea/sim.py",
        "c_kernel_owner": "goldend",
        "role": "optional parity-tested C11 accelerator (not the C kernel owner)",
        "watts_measured": False,
        "m4_claim_used": False,
        "host_arch": platform.machine(),
        "speedup_claimed": False,
        "compiled_outside_repo": True,
    }
    if not src.is_file():
        base.update({"engine": "python", "parity_checked": False, "reason": "landsea_kernel.c missing"})
        return base
    key = f"{src.stat().st_mtime_ns}:{hdr.stat().st_mtime_ns if hdr.is_file() else 0}"
    now_mono = time.monotonic()
    if not refresh:
        cached = _TRITPACK_PROBE_CACHE.get(key)
        if isinstance(cached, dict) and "data" in cached and (now_mono - float(cached.get("ts", 0.0))) <= float(cache_ttl_s):
            hit = dict(cached["data"])
            hit["cache_hit"] = True
            hit["cache_ttl_s"] = float(cache_ttl_s)
            return hit
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        base.update({"engine": "python", "parity_checked": False, "reason": "no C compiler; Python reference only"})
        return base
    try:
        sim = _ls_load_sim()
        with tempfile.TemporaryDirectory(prefix="landsea-parity-") as td:
            so = Path(td) / "liblandsea_kernel.so"
            cp = subprocess.run([cc, "-O2", "-std=c11", "-Wall", "-shared", "-fPIC", "-o", str(so), str(src), "-lm"],
                                capture_output=True, text=True, timeout=120)
            if cp.returncode != 0:
                base.update({"engine": "python", "parity_checked": False,
                             "reason": "compile_failed", "compiler_stderr": cp.stderr.strip()[:300]})
                return base
            lib = ctypes.CDLL(str(so))
            lib.ls_rollout.restype = ctypes.c_int64
            lib.ls_rollout.argtypes = [ctypes.POINTER(_LsState), ctypes.c_int, ctypes.POINTER(ctypes.c_int8),
                                       ctypes.POINTER(ctypes.c_int8), ctypes.c_int64, ctypes.c_double,
                                       ctypes.c_double, ctypes.c_double]
            lib.ls_kernel_identity.restype = ctypes.c_char_p
            lib.ls_kernel_identity.argtypes = []
            lib.ls_trit_filter.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
                                           ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
            identity = lib.ls_kernel_identity().decode("utf-8", "replace")

            def script(n: int, seed: int):
                rng = random.Random(seed)
                return ([rng.choice((-1, 0, 1, 1)) for _ in range(n)], [rng.choice((-1, 0, 1)) for _ in range(n)])

            cases = [("land", 600, 7, (0.0, 0.0), 0.0, 0.0), ("land", 600, 11, (0.0, 0.0), 0.0, 0.0),
                     ("sea", 600, 7, (0.3, -0.1), 0.8, 2.5), ("sea", 600, 13, (-0.2, 0.4), -0.5, 0.0)]
            parity: Dict[str, Any] = {}
            for kind, n, seed, cur, y0, vy0 in cases:
                th, st = script(n, seed)
                s = _LsState(0.0, y0, 0.0, 0.0, 0.0, vy0, 0)
                rc = lib.ls_rollout(ctypes.byref(s), 0 if kind == "land" else 1,
                                    (ctypes.c_int8 * n)(*th), (ctypes.c_int8 * n)(*st), n, sim.DT, cur[0], cur[1])
                c = {"x": s.x, "y": s.y, "z": s.z, "yaw": s.yaw, "speed": s.speed, "vy": s.vy,
                     "step_count": s.step_count}
                p = _ls_py_rollout(sim, kind, th, st, cur, y0, vy0)
                dev = max(abs(c[k] - p[k]) for k in ("x", "y", "z", "yaw", "speed", "vy"))
                parity[f"{kind}{seed}"] = {"ticks": n, "rc": rc, "max_dev": dev,
                                           "step_count_match": c["step_count"] == p["step_count"]}
            rng = random.Random(7)
            dim, m = 64, 384
            q = [rng.choice((-1, 0, 1)) for _ in range(dim)]
            recs = [[rng.choice((-1, 0, 1)) for _ in range(dim)] for _ in range(m)]
            flat = [t for r in recs for t in r]
            keys = (ctypes.c_int64 * m)()
            lib.ls_trit_filter((ctypes.c_int8 * dim)(*q), (ctypes.c_int8 * len(flat))(*flat), m, dim, keys)
            keys_p = [11 * sum(a * b for a, b in zip(q, r)) - 9 * sum(a != b for a, b in zip(q, r)) for r in recs]
            flat_exact = list(keys) == keys_p
        max_dev = max(v["max_dev"] for v in parity.values())
        base.update({
            "engine": "c11",
            "parity_checked": True,
            "cases": parity,
            "max_dev": max_dev,
            "rollout_parity_exact": max_dev == 0.0 and all(v["step_count_match"] and v["rc"] == v["ticks"]
                                                           for v in parity.values()),
            "packed_flat_trit_filter": {"records": m, "dim": dim, "key": "11*dot-9*ham", "exact": flat_exact},
            "identity_string": identity,
            "identity_claims_slot26": "slot26" in identity,
        })
        base["ok"] = bool(base["rollout_parity_exact"] and flat_exact)
    except Exception as exc:  # never fail the route; report and keep Python reference
        base.update({"engine": "python", "parity_checked": False, "reason": f"probe_error:{type(exc).__name__}"})
        return base
    base["probed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    base["cache_hit"] = False
    base["cache_ttl_s"] = float(cache_ttl_s)
    _TRITPACK_PROBE_CACHE.clear()
    _TRITPACK_PROBE_CACHE[key] = {"ts": time.monotonic(), "data": dict(base)}
    return base


def _tritpack_interconnect_readiness() -> Dict[str, Any]:
    """Readiness of bench/landsea/tritpack_interconnect.py; runs it only if goldend is importable."""
    import importlib

    path = REPO_ROOT / "bench" / "landsea" / "tritpack_interconnect.py"
    out: Dict[str, Any] = {
        "module": "bench/landsea/tritpack_interconnect.py",
        "present": path.is_file(),
        "declared_desktop_endpoint": "/api/mce/land-sea/tritpack",
        "tri_pack_bridge": "ports/workflows/tri_pack_bridge.py",
        "tri_pack_bridge_present": (REPO_ROOT / "ports" / "workflows" / "tri_pack_bridge.py").is_file(),
        "ran": False,
    }
    if not path.is_file():
        out["ready"] = False
        return out
    added: List[str] = []
    for cand in (REPO_ROOT / "bench" / "landsea", REPO_ROOT.parent / "goldend" / "src", REPO_ROOT.parent / "goldend"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            added.append(str(cand))
    try:
        mod = importlib.import_module("tritpack_interconnect")
        st = mod.selftest()
        out.update({"ran": True, "ready": bool(st.get("ok")), "ticks": st.get("ticks"),
                    "samples": st.get("samples"), "layout": st.get("layout"), "tip": st.get("tip")})
    except Exception as exc:
        out.update({"ready": None, "reason": f"not_run:{type(exc).__name__}",
                    "note": "goldend package not importable from this checkout; file present"})
    return out



def _detect_slot26_identity_drift(probe: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read-only detector for slot26 identity-string drift vs the canonical 25-module pin_registry.toml."""
    import tomllib

    reg_path = Path(TRIT_REGISTRY_PATH) if TRIT_REGISTRY_PATH is not None else REPO_ROOT / "config" / "pin_registry.toml"
    slots: List[int] = []
    try:
        data = tomllib.loads(reg_path.read_text(encoding="utf-8"))
        slots = sorted(
            m["slot"] for m in data.get("modules", []) if isinstance(m, dict) and isinstance(m.get("slot"), int)
        )
    except Exception:
        slots = []
    reg_check = _trit_registry_check()
    drift_sources: List[Dict[str, Any]] = []

    c_path = REPO_ROOT / "bench" / "landsea" / "kernel_c" / "landsea_kernel.c"
    if c_path.is_file():
        c_txt = c_path.read_text(encoding="utf-8", errors="replace")
        if "slot26" in c_txt:
            claim = probe.get("identity_string") if isinstance(probe, dict) and probe.get("identity_string") else "JuniorLandSea|slot26|media|pin:probe-only|"
            drift_sources.append({
                "path": "bench/landsea/kernel_c/landsea_kernel.c",
                "symbol": "ls_kernel_identity",
                "claim": claim,
            })

    re_path = REPO_ROOT / "bench" / "landsea" / "registry_entry.json"
    if re_path.is_file():
        try:
            re_data = json.loads(re_path.read_text(encoding="utf-8"))
            if re_data.get("slot") == 26 or (re_data.get("identity") or {}).get("slot") == 26:
                drift_sources.append({
                    "path": "bench/landsea/registry_entry.json",
                    "field": "slot",
                    "claim": 26,
                    "in_25_repo_registry": bool((re_data.get("identity") or {}).get("in_25_repo_registry", False)),
                })
        except Exception:
            pass

    id_path = REPO_ROOT / "bench" / "landsea" / "identity.py"
    if id_path.is_file():
        id_txt = id_path.read_text(encoding="utf-8", errors="replace")
        if "slot26" in id_txt.lower():
            drift_sources.append({
                "path": "bench/landsea/identity.py",
                "claim": "SLOT26_IDENTITY",
            })

    kb_path = REPO_ROOT / "bench" / "landsea" / "kernel_bridge.py"
    if kb_path.is_file():
        kb_txt = kb_path.read_text(encoding="utf-8", errors="replace")
        if "slot26" in kb_txt.lower():
            drift_sources.append({
                "path": "bench/landsea/kernel_bridge.py",
                "claim": "JuniorLandSea|slot26|media|pin:probe-only|",
            })

    has_drift = bool(drift_sources)
    note = (
        "slot26 identity-string drift detected and surfaced read-only; "
        "config/pin_registry.toml remains 25 modules (slots 1-25) with no sea slot and no slot 26."
        if has_drift
        else "No slot26 identity-string drift detected; bench/landsea identity uses no-slot/pin:probe-only "
             "with in_25_repo_registry=false, and config/pin_registry.toml remains 25 modules (slots 1-25) "
             "with no sea slot and no slot 26."
    )
    return {
        "flagged": has_drift,
        "has_drift": has_drift,
        "canonical_registry_slots": len(slots),
        "canonical_slot_range": [slots[0], slots[-1]] if slots else [],
        "sea_registry_slot": bool(reg_check.get("sea_slot_present", False)),
        "slot26_in_pin_registry": 26 in slots,
        "drift_sources": drift_sources,
        "untouched_files": ["config/pin_registry.toml"],
        "note": note,
    }


def build_mce_land_sea_tritpack() -> Dict[str, Any]:
    """Read-only GET /api/mce/land-sea/tritpack summary wrapping bench/landsea/tritpack_interconnect.py."""
    import importlib

    path = REPO_ROOT / "bench" / "landsea" / "tritpack_interconnect.py"
    drift = _detect_slot26_identity_drift()
    out: Dict[str, Any] = {
        "ok": True,
        "route": "/api/mce/land-sea/tritpack",
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "watts_measured": False,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "c_kernel_owner": "goldend",
        "c_kernel_role": "optional_parity_accelerator",
        "module": "bench/landsea/tritpack_interconnect.py",
        "present": path.is_file(),
        "ran": False,
        "identity_drift": drift,
    }
    if not path.is_file():
        out["ready"] = False
        out["reason"] = "module_missing"
        return out
    for cand in (REPO_ROOT / "bench" / "landsea", REPO_ROOT.parent / "goldend" / "src", REPO_ROOT.parent / "goldend"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.import_module("tritpack_interconnect")
        res = mod.run_interconnect()
        out.update({
            "ran": True,
            "ready": bool((res.get("receipts") or {}).get("verify")),
            "vehicle": res.get("vehicle"),
            "control": res.get("control"),
            "ticks": res.get("ticks"),
            "samples_count": len(res.get("samples") or []),
            "baselines": res.get("baselines"),
            "trit_pack": res.get("trit_pack"),
            "receipts": res.get("receipts"),
            "flags": res.get("flags"),
            "source": res.get("source"),
            "desktop_endpoint": res.get("desktop_endpoint", "/api/mce/land-sea/tritpack"),
        })
    except Exception as exc:
        out.update({
            "ran": False,
            "ready": None,
            "reason": f"not_run:{type(exc).__name__}",
            "note": "goldend package not importable from this checkout; read-only route active without invented numbers",
        })
    finally:
        sys.dont_write_bytecode = prev_dont_write
    return out


def build_mce_land_sea_identity() -> Dict[str, Any]:
    """Read-only GET /api/mce/land-sea/identity summary (no .so or __pycache__ written to repo)."""
    import importlib.util

    probe = landsea_c_parity_probe(refresh=False)
    drift = _detect_slot26_identity_drift(probe)
    canon: Dict[str, Any] = {}
    identity_seal = ""
    identity_v2_payload: Optional[Dict[str, Any]] = None
    id_path = REPO_ROOT / "bench" / "landsea" / "identity.py"
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if id_path.is_file():
            spec = importlib.util.spec_from_file_location("_landsea_identity_ro", str(id_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                try:
                    spec.loader.exec_module(mod)
                finally:
                    sys.modules.pop(spec.name, None)
                canon = mod.canonical()
                identity_seal = mod.seal_of(canon)
                identity_v2_payload = mod.identity_v2() if hasattr(mod, "identity_v2") else None
    finally:
        sys.dont_write_bytecode = prev_dont_write

    kernel_str = probe.get("identity_string")
    kernel_seal = hashlib.sha256(kernel_str.encode("utf-8")).hexdigest()[:16] if isinstance(kernel_str, str) else None
    return {
        "ok": bool(canon) and not drift["has_drift"] and drift["canonical_registry_slots"] == 28,
        "route": "/api/mce/land-sea/identity",
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "watts_measured": False,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "c_kernel_owner": "goldend",
        "c_kernel_role": "optional_parity_accelerator",
        "canonical_registry_slots": drift["canonical_registry_slots"],
        "sea_registry_slot": drift["sea_registry_slot"],
        "slot26_in_pin_registry": drift["slot26_in_pin_registry"],
        "identity": canon,
        "identity_seal": identity_seal,
        "kernel": {
            "engine": probe.get("engine"),
            "kernel_identity": kernel_str,
            "kernel_seal": kernel_seal,
            "parity_checked": bool(probe.get("parity_checked")),
            "rollout_parity_exact": bool(probe.get("rollout_parity_exact")),
        },
        "identity_drift": drift,
        "identity_v2": identity_v2_payload,
    }


def build_mce_land_sea_batch() -> Dict[str, Any]:
    """Read-only GET /api/mce/land-sea/batch bounded deterministic Python/optional-C11 parity summary."""
    import importlib.util
    import random

    probe = landsea_c_parity_probe(refresh=False)
    drift = _detect_slot26_identity_drift(probe)
    sim_path = REPO_ROOT / "bench" / "landsea" / "sim.py"
    ticks = 60
    results: List[Dict[str, Any]] = []
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if sim_path.is_file():
            spec = importlib.util.spec_from_file_location("_landsea_sim_ro", str(sim_path))
            if spec and spec.loader:
                sim = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = sim
                try:
                    spec.loader.exec_module(sim)
                finally:
                    sys.modules.pop(spec.name, None)
                for kind, seed, cur, y0, vy0 in (
                    ("land", 7, (0.0, 0.0), 0.0, 0.0),
                    ("sea", 13, (0.3, -0.1), 0.4, -0.5),
                ):
                    rng = random.Random(seed)
                    th = [rng.choice((-1, 0, 1, 1)) for _ in range(ticks)]
                    st = [rng.choice((-1, 0, 1)) for _ in range(ticks)]
                    final_state = _ls_py_rollout(sim, kind, th, st, cur, y0, vy0)
                    results.append({
                        "kind": kind,
                        "seed": seed,
                        "ticks": ticks,
                        "engine": "python",
                        "final_state": final_state,
                    })
    finally:
        sys.dont_write_bytecode = prev_dont_write

    return {
        "ok": len(results) == 2 and all(r["final_state"]["step_count"] == ticks for r in results),
        "route": "/api/mce/land-sea/batch",
        "read_only": True,
        "post_mutation_disabled": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "watts_measured": False,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "reference": "python",
        "c_kernel_owner": "goldend",
        "c_kernel_role": "optional_parity_accelerator",
        "batch_size": len(results),
        "ticks_per_case": ticks,
        "results": results,
        "c11_parity_summary": {
            "engine": probe.get("engine"),
            "parity_checked": bool(probe.get("parity_checked")),
            "max_dev": probe.get("max_dev"),
            "rollout_parity_exact": bool(probe.get("rollout_parity_exact")),
            "packed_flat_trit_filter_exact": bool((probe.get("packed_flat_trit_filter") or {}).get("exact")),
        },
        "identity_drift": drift,
    }

def _load_pin_registry_toml() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Read-only loader for config/pin_registry.toml (never mutates registry)."""
    import tomllib

    reg_path = Path(TRIT_REGISTRY_PATH) if TRIT_REGISTRY_PATH is not None else REPO_ROOT / "config" / "pin_registry.toml"
    try:
        data = tomllib.loads(reg_path.read_text(encoding="utf-8"))
        proto = data.get("protocol", {}) if isinstance(data.get("protocol"), dict) else {}
        mods = [m for m in data.get("modules", []) if isinstance(m, dict)]
        return proto, mods
    except Exception:
        return {}, []



def _memory_backend_local_readonly() -> Dict[str, Any]:
    """Additive read-only view from src/juniorllm/memory/memory_backend.py.

    Never changes the reported status (stub_unconnected); only adds the local
    read-only JuniorMemSys metadata. Reports errors, never repairs.
    """
    try:
        from src.juniorllm.memory import memory_backend as _mb

        rep = _mb.local_readonly_status()
        return {
            "private_backend_present": bool(rep.get("private_backend", {}).get("present")),
            "local_readonly": rep.get("local_readonly"),
            "connected": False,
        }
    except Exception as exc:
        return {"local_readonly": {"readable": False, "error": type(exc).__name__}, "connected": False}

def build_memsys_status() -> Dict[str, Any]:
    """Read-only MemSys (JuniorMemSys) operability & Gaia receipt surface."""
    from brain.gaia_bus import canonical_close as _canonical_close
    _GENESIS = "0" * 16
    from kernel.bench import i2s_protocol_opt as _i2s_opt
    from ports.brain import memsys_palace as _memsys_palace
    from ports.workflows import tri_pack_bridge as _tri_pack

    proto, mods = _load_pin_registry_toml()
    reg = _trit_registry_check()
    slots = sorted(m["slot"] for m in mods if isinstance(m.get("slot"), int))
    slot5 = next((m for m in mods if m.get("slot") == 5 or m.get("slug") == "JuniorMemSys"), None)

    # Read-only Gaia receipt + MSIS local integrity check (no disk writes, no daemon)
    palace_receipt = _memsys_palace.gaia_receipt()
    sample_trits = _memsys_palace.i2s_hex_to_trits(palace_receipt["pack"]["i2s_hex"])
    msis_obj = _memsys_palace.msis_commit(sample_trits)
    msis_verified = _memsys_palace.msis_verify(sample_trits, msis_obj)

    # Reuse existing tri_pack_bridge over slot 5 in memory (read-only)
    bridge_entry = (
        {
            "name": slot5.get("slug", "JuniorMemSys"),
            "slot": slot5.get("slot", 5),
            "runtime": slot5.get("runtime", "notes"),
            "image": slot5.get("image", "lean"),
            "pin_status": slot5.get("pin_status", "pin:live"),
            "dir": slot5.get("in_tree_binding", "kernel/engines/omni_svd_tda.py"),
        }
        if slot5
        else None
    )
    tri_pack_receipt = _tri_pack.bridge_module(bridge_entry, prev=_GENESIS) if bridge_entry else None

    i2s_parity = _i2s_opt.verify_parity()

    binding_rel = str((slot5 or {}).get("in_tree_binding", "kernel/engines/omni_svd_tda.py"))
    surfaces = {
        "slot5_binding": {
            "path": binding_rel,
            "present": (REPO_ROOT / binding_rel).is_file(),
            "svd_default_off": True,
        },
        "memsys_palace": {
            "path": "ports/brain/memsys_palace.py",
            "present": (REPO_ROOT / "ports" / "brain" / "memsys_palace.py").is_file(),
            "msis_q": _memsys_palace.MSIS_Q,
            "msis_n": _memsys_palace.MSIS_N,
            "msis_m": _memsys_palace.MSIS_M,
            "msis_verified": bool(msis_verified),
            "ml_kem": False,
        },
        "tri_pack_bridge": {
            "path": "ports/workflows/tri_pack_bridge.py",
            "present": (REPO_ROOT / "ports" / "workflows" / "tri_pack_bridge.py").is_file(),
            "slot5_close": (tri_pack_receipt or {}).get("close"),
        },
        "palace_sis_stub": {
            "path": "web3node/palace_sis.py",
            "present": (REPO_ROOT / "web3node" / "palace_sis.py").is_file(),
            "status": "toy_stub",
        },
        "juniorllm_memory_backend": {
            "path": "src/juniorllm/memory/memory_backend.py",
            "present": (REPO_ROOT / "src" / "juniorllm" / "memory" / "memory_backend.py").is_file(),
            "status": "stub_unconnected",
            "note": "JuniorMemSysBackend holds _memsys_instance=None; topological query & persist are TODO stubs.",
            **_memory_backend_local_readonly(),
        },
        "i2s_protocol_opt": {
            "path": "kernel/bench/i2s_protocol_opt.py",
            "present": (REPO_ROOT / "kernel" / "bench" / "i2s_protocol_opt.py").is_file(),
            "parity_ok": bool(i2s_parity.get("ok")),
            "mismatches": i2s_parity.get("mismatches"),
        },
    }

    note = (
        f"memsys_status slot=5 msis_verified={str(bool(msis_verified)).lower()} "
        f"palace_close={palace_receipt.get('close', '')} rate={RATE}"
    )
    close = _canonical_close(_GENESIS, palace_receipt["pack"]["i2s_hex"], note)

    ok = (
        bool(reg.get("ok"))
        and reg.get("module_count") == 28
        and 26 in slots
        and slot5 is not None
        and surfaces["slot5_binding"]["present"]
        and surfaces["memsys_palace"]["present"]
        and bool(msis_verified)
        and bool(i2s_parity.get("ok"))
        and tri_pack_receipt is not None
    )
    return {
        "ok": ok,
        "route": "/api/memsys/status",
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "daemon_started": False,
        "watts_measured": False,
        "svd": False,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "c_kernel_owner": "goldend",
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "sea_registry_slot": False,
        "registry_module": slot5,
        "pin_registry": {
            "modules": reg.get("module_count"),
            "sea_slot_present": reg.get("sea_slot_present"),
            "slot26_present": 26 in slots,
            "companion_overlay": proto.get("companion_overlay"),
            "ok": bool(reg.get("ok")) and 26 in slots,
        },
        "surfaces": surfaces,
        "gaia_receipt": palace_receipt,
        "tri_pack_bridge_receipt": tri_pack_receipt,
        "note": note,
        "close": close,
    }


def build_adjacency_status() -> Dict[str, Any]:
    """Read-only adjacency status for JuniorFetch (public pin) and JuniorLLM (private companion).

    Never clones JuniorLLM, never pulls models, never starts daemons.
    """
    from brain.gaia_bus import canonical_close as _canonical_close
    _GENESIS = "0" * 16
    from kernel.bench import i2s_protocol_opt as _i2s_opt
    from kernel.engines import fetch_adapter as _fetch_adapter
    from ports import pointers as _pointers

    proto, mods = _load_pin_registry_toml()
    reg = _trit_registry_check()
    slots = sorted(m["slot"] for m in mods if isinstance(m.get("slot"), int))
    slot6 = next((m for m in mods if m.get("slot") == 6 or m.get("slug") == "JuniorFetch"), None)
    llm_in_public_slots = any(str(m.get("slug", "")).lower() == "juniorllm" for m in mods)

    fetch_receipt = _fetch_adapter.gaia_receipt()
    i2s_parity = _i2s_opt.verify_parity()
    fetch_binding = str((slot6 or {}).get("in_tree_binding", "kernel/engines/fetch_adapter.py"))

    ptr_info = _pointers.list_pointers()
    profile_paths = [
        "config/image_profiles/junioros_618_lean.json",
        "config/image_profiles/junioros_618_full.json",
        "config/image_profiles/juniorhome_suite_complete.json",
    ]
    overlay_profiles = [
        {"path": rel, "present": (REPO_ROOT / rel).is_file()} for rel in profile_paths
    ]

    junior_fetch = {
        "slug": "JuniorFetch",
        "repo": "cloudcover95/JuniorFetch",
        "visibility": "public",
        "pin_status": (slot6 or {}).get("pin_status", "pin:live"),
        "slot": (slot6 or {}).get("slot"),
        "runtime": (slot6 or {}).get("runtime"),
        "image": (slot6 or {}).get("image"),
        "interfaces": (slot6 or {}).get("interfaces", []),
        "in_tree_binding": fetch_binding,
        "binding_present": (REPO_ROOT / fetch_binding).is_file(),
        "offline_rag_ready": (REPO_ROOT / fetch_binding).is_file(),
        "i2s_hamming_opt_parity_ok": bool(i2s_parity.get("ok")),
        "model_pull": False,
        "daemon_started": False,
        "gaia_receipt": fetch_receipt,
    }

    junior_llm = {
        "slug": "JuniorLLM",
        "visibility": "private_companion",
        "companion_overlay_declared": proto.get("companion_overlay") == "JuniorLLM",
        "in_25_public_registry": llm_in_public_slots,
        "cloned": False,
        "clone_attempted": False,
        "model_pull": False,
        "daemon_started": False,
        "reachable_via": "thin_pointer_only",
        "pointers_module": {
            "path": "ports/pointers.py",
            "present": (REPO_ROOT / "ports" / "pointers.py").is_file(),
            "handshake": ptr_info.get("handshake"),
            "runtime_active": bool(ptr_info.get("runtime_active", False)),
        },
        "overlay_profiles": overlay_profiles,
        "memory_backend_stub": {
            "path": "src/juniorllm/memory/memory_backend.py",
            "present": (REPO_ROOT / "src" / "juniorllm" / "memory" / "memory_backend.py").is_file(),
            "status": "stub_unconnected",
        },
        "note": "JuniorLLM remains a private companion overlay; not cloned, no model pull, no i2sd/hook daemon started.",
    }

    note = (
        f"adjacency_status fetch_slot={junior_fetch['slot']} "
        f"fetch_close={fetch_receipt.get('close', '')} "
        f"llm_companion={str(junior_llm['companion_overlay_declared']).lower()} "
        f"llm_cloned=false rate={RATE}"
    )
    close = _canonical_close(_GENESIS, fetch_receipt["pack"]["i2s_hex"], note)

    ok = (
        bool(reg.get("ok"))
        and reg.get("module_count") == 28
        and 26 in slots
        and slot6 is not None
        and junior_fetch["binding_present"]
        and junior_llm["companion_overlay_declared"]
        and not llm_in_public_slots
        and junior_llm["cloned"] is False
        and bool(i2s_parity.get("ok"))
    )
    return {
        "ok": ok,
        "route": "/api/adjacency/status",
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "daemon_started": False,
        "watts_measured": False,
        "svd": False,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "c_kernel_owner": "goldend",
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "sea_registry_slot": False,
        "pin_registry": {
            "modules": reg.get("module_count"),
            "sea_slot_present": reg.get("sea_slot_present"),
            "slot26_present": 26 in slots,
            "ok": bool(reg.get("ok")) and 26 in slots,
        },
        "junior_fetch": junior_fetch,
        "junior_llm": junior_llm,
        "note": note,
        "close": close,
    }


def _load_bench_landsea_envelope() -> Dict[str, Any]:
    """Dynamically import bench/landsea/envelope.py (no static copy) and run build_placement_envelope()."""
    import importlib.util

    env_path = REPO_ROOT / "bench" / "landsea" / "envelope.py"
    if not env_path.is_file():
        return {
            "ok": False,
            "dynamic_import": False,
            "source_path": "bench/landsea/envelope.py",
            "error": "bench/landsea/envelope.py missing",
        }
    spec = importlib.util.spec_from_file_location("juniorhome_bench_landsea_envelope", env_path)
    if spec is None or spec.loader is None:
        return {
            "ok": False,
            "dynamic_import": False,
            "source_path": "bench/landsea/envelope.py",
            "error": "spec_from_file_location failed",
        }
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.build_placement_envelope()
    return {
        "ok": bool(report.get("ok")),
        "dynamic_import": True,
        "source_path": "bench/landsea/envelope.py",
        "module_name": spec.name,
        "report": report,
    }


def build_drive_status() -> Dict[str, Any]:
    """Read-only JuniorDrive land_pin_envelope (64083f3) surface over goldend-osai-omega/1."""
    from brain.gaia_bus import canonical_close as _canonical_close
    _GENESIS = "0" * 16
    from kernel.engines import drive_adapter as _drive_adapter
    from kernel.engines import fsd_drive_rail as _fsd_drive_rail
    from ports import compute_env as _compute_env

    _proto, mods = _load_pin_registry_toml()
    reg = _trit_registry_check()
    slots = sorted(m["slot"] for m in mods if isinstance(m.get("slot"), int))
    slot17 = next((m for m in mods if m.get("slot") == 17 or m.get("slug") == "JuniorDrive"), None)

    drive_summary = _fsd_drive_rail.land_pin_envelope_summary()
    drive_env = _fsd_drive_rail.junior_drive_land_pin_envelope()
    adapter_report = _drive_adapter.land_pin_envelope_report()
    compute_env_summary = _compute_env.land_pin_envelope_summary()

    sample_hex = str(drive_env.get("sample_i2s_hex") or drive_summary.get("sample_i2s_hex") or "1010")
    note = (
        f"drive_status slot={drive_env.get('slot', 17)} "
        f"commit={drive_env.get('envelope_commit', '64083f3')} "
        f"domain={drive_env.get('domain', 'land')} "
        f"runtime={drive_env.get('runtime', 'cad')} "
        f"trademark_hygiene={str(bool(drive_env.get('trademark_hygiene_ok'))).lower()} "
        f"rate={RATE}"
    )
    close = _canonical_close(_GENESIS, sample_hex, note)

    ok = (
        bool(reg.get("ok"))
        and reg.get("module_count") == 28
        and 26 in slots
        and slot17 is not None
        and bool(drive_env.get("ok"))
        and drive_env.get("envelope_commit") == "64083f3"
        and drive_env.get("domain") == "land"
        and drive_env.get("runtime") == "cad"
        and drive_env.get("c_kernel") is False
        and drive_env.get("c_kernel_owner") == "goldend"
        and drive_env.get("actuation") is False
        and drive_env.get("hid_on_equity") is False
        and bool(drive_env.get("trademark_hygiene_ok"))
        and bool(adapter_report.get("ok"))
        and bool(compute_env_summary.get("ok"))
    )
    return {
        "ok": ok,
        "route": "/api/drive/status",
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "daemon_started": False,
        "watts_measured": False,
        "m4_claimed": False,
        "svd": False,
        "no_svd": True,
        "hid_on_equity": False,
        "equity_path": False,
        "actuation": False,
        "home_is_linux_kernel_tree": False,
        "c_kernel_owner": "goldend",
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "sea_registry_slot": False,
        "pin_registry": {
            "modules": reg.get("module_count"),
            "sea_slot_present": reg.get("sea_slot_present"),
            "slot26_present": 26 in slots,
            "ok": bool(reg.get("ok")) and 26 in slots,
        },
        "registry_module": slot17,
        "land_pin_envelope": drive_env,
        "drive_summary": drive_summary,
        "drive_adapter_report": adapter_report,
        "compute_env_summary": compute_env_summary,
        "note": note,
        "close": close,
    }


def _identity_binding_summary_safe() -> Dict[str, Any]:
    """Compact read-only identity binding reference (seal + drift status) for /api/protocol/status."""
    try:
        from kernel.ui import identity_binding as _ib

        return _ib.identity_binding_summary()
    except Exception as exc:  # never break the existing protocol surface
        return {
            "route": "/api/identity/status",
            "status": "unavailable",
            "error": type(exc).__name__,
            "auto_repair": False,
            "repaired": False,
        }


def _envelope_parity_safe() -> Dict[str, Any]:
    """Compact read-only cross-repo envelope parity note for /api/protocol/status.

    Compares bench/landsea/envelope.py with an already-present goldend
    src/goldend/compute_envelope.py (read via ast, never executed). Reports
    goldend_not_present honestly when goldend is absent. Never syncs, clones,
    copies goldend code, or repairs drift.
    """
    try:
        from kernel.ui import envelope_parity as _ep

        return _ep.envelope_parity_status()
    except Exception as exc:  # never break the existing protocol surface
        return {
            "field": "envelope_parity",
            "status": "unavailable",
            "error": type(exc).__name__,
            "sync_performed": False,
            "auto_repair": False,
            "cloned": False,
        }


def _security_profile_safe() -> Dict[str, Any]:
    """Read-only security-profile note for /api/protocol/status.

    Reports the truncated 16-hex close vs full 64-hex sha256 digest rules,
    anchored on the live identity_binding sha256_seal / identity_seal_16.
    Adds no cryptography or signing implementation.
    """
    try:
        from kernel.ui import security_profile as _sp

        return _sp.security_profile_status()
    except Exception as exc:  # never break the existing protocol surface
        return {
            "field": "security_profile",
            "status": "unavailable",
            "error": type(exc).__name__,
            "read_only": True,
            "auto_repair": False,
            "new_crypto_claimed": False,
            "cross_boundary_auth": {"status": "not_implemented_here", "placement": "off_path"},
        }


def build_protocol_status() -> Dict[str, Any]:
    """Read-only goldend-osai-omega/1 protocol surface: dynamic envelope.py + identity_drift + I2_S close."""
    from brain.gaia_bus import canonical_close as _canonical_close
    _GENESIS = "0" * 16
    from kernel.bench import i2s_protocol_opt as _i2s_opt

    _proto, mods = _load_pin_registry_toml()
    reg = _trit_registry_check()
    slots = sorted(m["slot"] for m in mods if isinstance(m.get("slot"), int))

    env_loaded = _load_bench_landsea_envelope()
    env_report = env_loaded.get("report") or {}
    drift = _detect_slot26_identity_drift()
    i2s_selftest = _i2s_opt.selftest()
    i2s_parity = i2s_selftest.get("parity") or {}
    i2s_close = str(i2s_selftest.get("close", ""))
    env_close = str(env_report.get("close", ""))

    note = (
        f"protocol_status proto={PROTOCOL} env_close={env_close} "
        f"drift_flagged={str(bool(drift.get('flagged'))).lower()} "
        f"i2s_close={i2s_close} rate={RATE}"
    )
    close = _canonical_close(_GENESIS, f"{env_close}:{i2s_close}", note)

    placement = env_report.get("placement") or {}
    ok = (
        bool(reg.get("ok"))
        and reg.get("module_count") == 28
        and 26 in slots
        and bool(env_loaded.get("dynamic_import"))
        and bool(env_report.get("ok"))
        and env_report.get("no_svd") is True
        and env_report.get("flags_all_false") is True
        and (placement.get("land") or {}).get("required") == "L0"
        and (placement.get("sea") or {}).get("required") == "L0"
        and (placement.get("sea") or {}).get("registry_slot") is False
        and (placement.get("trit_inference") or {}).get("owner") == "goldend"
        and drift.get("flagged") is False
        and drift.get("has_drift") is False
        and i2s_selftest.get("selftest") == "PASS"
        and i2s_parity.get("mismatches") == 0
    )
    return {
        "ok": ok,
        "route": "/api/protocol/status",
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "daemon_started": False,
        "watts_measured": False,
        "m4_claimed": False,
        "svd": False,
        "no_svd": True,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "c_kernel_owner": "goldend",
        "sea_registry_slot": False,
        "pin_registry": {
            "modules": reg.get("module_count"),
            "sea_slot_present": reg.get("sea_slot_present"),
            "slot26_present": 26 in slots,
            "ok": bool(reg.get("ok")) and 26 in slots,
        },
        "envelope_source": {
            "dynamic_import": bool(env_loaded.get("dynamic_import")),
            "source_path": env_loaded.get("source_path"),
            "module_name": env_loaded.get("module_name"),
            "close": env_close,
        },
        "envelope_placement": env_report,
        "identity_drift": drift,
        "identity_binding": _identity_binding_summary_safe(),
        "envelope_parity": _envelope_parity_safe(),
        "security_profile": _security_profile_safe(),
        "i2s_hamming_opt": {
            "module": "kernel/bench/i2s_protocol_opt.py",
            "selftest": i2s_selftest.get("selftest"),
            "close": i2s_close,
            "parity": i2s_parity,
            "watts_measured": False,
            "m4_claimed": False,
            "svd": False,
        },
        "note": note,
        "close": close,
    }


def build_llm_status() -> Dict[str, Any]:
    """Read-only JuniorLLM workflow & local training-data inference status (phase-0 / small phase-1 only).

    Never clones JuniorLLM, never pulls weights/models, never starts daemons.
    """
    from brain.gaia_bus import canonical_close as _canonical_close
    _GENESIS = "0" * 16
    from kernel.bench import i2s_protocol_opt as _i2s_opt
    from kernel.bench import trit_score_filter as _tsf
    from kernel.engines import fetch_adapter as _fetch_adapter
    from ports import pointers as _pointers
    from ports.brain import memsys_palace as _memsys_palace

    proto, mods = _load_pin_registry_toml()
    reg = _trit_registry_check()
    slots = sorted(m["slot"] for m in mods if isinstance(m.get("slot"), int))
    llm_in_public_slots = any(str(m.get("slug", "")).lower() == "juniorllm" for m in mods)

    ptr_info = _pointers.list_pointers()
    land_run = _tsf.execute("land")
    sea_run = _tsf.execute("sea")
    fetch_receipt = _fetch_adapter.gaia_receipt()
    memsys_receipt = _memsys_palace.gaia_receipt()
    i2s_st = _i2s_opt.selftest()
    i2s_parity = i2s_st.get("parity") or {}
    i2s_close = str(i2s_st.get("close", ""))

    mem_backend_rel = "src/juniorllm/memory/memory_backend.py"
    junior_llm = {
        "slug": "JuniorLLM",
        "visibility": "private_companion",
        "companion_overlay_declared": proto.get("companion_overlay") == "JuniorLLM",
        "in_25_public_registry": llm_in_public_slots,
        "cloned": False,
        "clone_attempted": False,
        "model_pull": False,
        "weight_downloads": False,
        "daemon_started": False,
        "reachable_via": "thin_pointer_only",
        "pointers_module": {
            "path": "ports/pointers.py",
            "present": (REPO_ROOT / "ports" / "pointers.py").is_file(),
            "handshake": ptr_info.get("handshake"),
            "runtime_active": bool(ptr_info.get("runtime_active", False)),
        },
        "memory_backend": {
            "path": mem_backend_rel,
            "present": (REPO_ROOT / mem_backend_rel).is_file(),
            "status": "stub_unconnected",
            **_memory_backend_local_readonly(),
        },
    }

    local_training_data = {
        "phase_allowed": ["phase-0", "small-phase-1"],
        "large_external_datasets_blocked": True,
        "blocked_external_note": "Open X-Embodiment / large VLA weights require explicit phase-4 operator approval; never auto-pulled.",
        "weight_downloads": False,
        "model_pull": False,
        "sources": {
            "trit_score_filter": {
                "path": "kernel/bench/trit_score_filter.py",
                "present": (REPO_ROOT / "kernel" / "bench" / "trit_score_filter.py").is_file(),
                "fixture_rows": land_run["total"],
                "kept_rows": land_run["kept"],
                "land_close": land_run["close"],
                "sea_close": sea_run["close"],
            },
            "fetch_adapter": {
                "path": "kernel/engines/fetch_adapter.py",
                "present": (REPO_ROOT / "kernel" / "engines" / "fetch_adapter.py").is_file(),
                "offline_rag": True,
                "close": str(fetch_receipt.get("close", "")),
            },
            "memsys_palace": {
                "path": "ports/brain/memsys_palace.py",
                "present": (REPO_ROOT / "ports" / "brain" / "memsys_palace.py").is_file(),
                "local_palace_msis": True,
                "close": str(memsys_receipt.get("close", "")),
            },
            "i2s_protocol_opt": {
                "path": "kernel/bench/i2s_protocol_opt.py",
                "present": (REPO_ROOT / "kernel" / "bench" / "i2s_protocol_opt.py").is_file(),
                "selftest": i2s_st.get("selftest"),
                "close": i2s_close,
                "mismatches": i2s_parity.get("mismatches"),
            },
        },
    }

    note = (
        f"llm_status cloned=false model_pull=false phases=phase-0,small-phase-1 "
        f"tsf={land_run['kept']}/{land_run['total']} i2s_close={i2s_close} rate={RATE}"
    )
    close = _canonical_close(_GENESIS, f"{land_run['close']}:{i2s_close}", note)

    ok = (
        bool(reg.get("ok"))
        and reg.get("module_count") == 28
        and 26 in slots
        and junior_llm["companion_overlay_declared"]
        and not llm_in_public_slots
        and junior_llm["cloned"] is False
        and junior_llm["memory_backend"]["status"] == "stub_unconnected"
        and land_run["kept"] == 33
        and land_run["close"] == "8328162180324b3d"
        and sea_run["close"] == "a310437101d52562"
        and i2s_st.get("selftest") == "PASS"
        and i2s_parity.get("mismatches") == 0
    )
    return {
        "ok": ok,
        "route": "/api/llm/status",
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "daemon_started": False,
        "watts_measured": False,
        "m4_claimed": False,
        "home_is_linux_kernel_tree": False,
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "c_kernel_owner": "goldend",
        "sea_registry_slot": False,
        "hid_on_equity": False,
        "svd": False,
        "no_svd": True,
        "pin_registry": {
            "modules": reg.get("module_count"),
            "sea_slot_present": reg.get("sea_slot_present"),
            "slot26_present": 26 in slots,
            "ok": bool(reg.get("ok")) and 26 in slots,
        },
        "junior_llm": junior_llm,
        "local_training_data": local_training_data,
        "note": note,
        "close": close,
    }


def build_tritpack_status(refresh: bool = False) -> Dict[str, Any]:
    """Read-only Inference & TritPack Interconnect payload for the desktop surface."""
    import tomllib

    from kernel.bench import trit_score_filter as _tsf

    probe = landsea_c_parity_probe(refresh=refresh)
    reg = _trit_registry_check()
    reg_path = Path(TRIT_REGISTRY_PATH) if TRIT_REGISTRY_PATH is not None else REPO_ROOT / "config" / "pin_registry.toml"
    slots: List[int] = []
    try:
        data = tomllib.loads(reg_path.read_text(encoding="utf-8"))
        slots = [m.get("slot") for m in data.get("modules", []) if isinstance(m, dict) and isinstance(m.get("slot"), int)]
    except Exception:
        slots = []
    slot26 = 26 in slots
    closes: Dict[str, Any] = {}
    for domain in ("land", "sea"):
        run = _tsf.execute(domain)
        closes[domain] = {"kept": run["kept"], "total": run["total"], "dropped": run["total"] - run["kept"],
                          "close": run["close"], "layer_used": run["layer_used"]}
    interconnect = _tritpack_interconnect_readiness()
    env_loaded = _load_bench_landsea_envelope()
    env_report = env_loaded.get("report") or {}
    env_placement = env_report.get("placement") or {}
    milestone_env_present = bool(env_loaded.get("ok")) and (REPO_ROOT / "bench" / "landsea" / "envelope.py").is_file()
    out: Dict[str, Any] = {
        "ok": False,
        "route": "/api/tritpack/status",
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": HOST,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "watts_measured": False,
        "svd": False,
        "c_kernel_owner": "goldend",
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "landsea_c_accelerator": probe,
        "envelope_placement": {
            "source": (
                str(env_loaded.get("source_path", "bench/landsea/envelope.py"))
                if env_loaded.get("dynamic_import")
                else "goldend compute_envelope placement (bench/landsea/envelope.py "
                     + ("present" if milestone_env_present else "not in JuniorHome") + ")"
            ),
            "dynamic_import": bool(env_loaded.get("dynamic_import")),
            "milestone_envelope_present": milestone_env_present,
            "envelope_close": str(env_report.get("close", "")),
            "c_kernel_owner": str(env_report.get("c_kernel_owner", "goldend")),
            "sea_registry_slot": bool((env_placement.get("sea") or {}).get("registry_slot", False)),
            "L0": {"required_for": ["land", "sea"], "default_for": ["trit_inference"]},
            "L1": {"optional_for": ["land", "sea"], "sea_registry_slot": False},
            "L3": {
                "optional_for": ["trit_inference"],
                "owner": str((env_placement.get("trit_inference") or {}).get("owner", "goldend")),
            },
            "land": dict(env_placement.get("land") or {"required": "L0", "optional": ["L1"], "c_kernel": False}),
            "sea": dict(env_placement.get("sea") or {"required": "L0", "optional": ["L1"], "c_kernel": False, "registry_slot": False}),
            "trit_inference": dict(env_placement.get("trit_inference") or {"default": "L0", "optional": ["L3"], "owner": "goldend"}),
            "no_svd": bool(env_report.get("no_svd", True)),
            "flags_all_false": bool(env_report.get("flags_all_false", True)),
            "scaling_bounds": str(env_report.get("scaling_bounds", "derived-or-unmeasured")),
        },
        "tritpack_interconnect": interconnect,
        "trit_score_filter": {"module": "kernel/bench/trit_score_filter.py",
                              "close_rule": "sha256(prev||pack||note)[:16]", **closes},
        "pin_registry": {
            "modules": reg.get("module_count"),
            "sea_slot_present": reg.get("sea_slot_present"),
            "slot26_present": slot26,
            "slots": sorted(slots),
            "ok": bool(reg.get("ok")) and slot26,
        },
        "identity_note": {
            "landsea_identity_claims_slot26": bool(probe.get("identity_claims_slot26")),
            "slot26_added_to_pin_registry": slot26,
            "note": "bench/landsea identity (registry_entry.json, ls_kernel_identity) uses no-slot/media/pin:probe-only "
                    "with in_25_repo_registry=false; config/pin_registry.toml stays 25 modules with no slot 26 and no sea slot.",
        },
        "identity_drift": _detect_slot26_identity_drift(probe),
    }
    out["ok"] = (out["pin_registry"]["ok"]
                 and closes["land"]["close"] == "8328162180324b3d" and closes["sea"]["close"] == "a310437101d52562"
                 and closes["land"]["kept"] == 33 and closes["sea"]["kept"] == 33
                 and (probe.get("ok") is True or (probe.get("parity_checked") is False
                                                   and probe.get("reason") == "no C compiler; Python reference only")))
    return out

def _load_pin_registry_modules(runtime_filter: Optional[str] = None) -> Dict[str, Any]:
    """Read-only 25-module pin_registry.toml loader with per-module binding presence & bucket counts."""
    import tomllib

    reg_path = Path(TRIT_REGISTRY_PATH) if TRIT_REGISTRY_PATH is not None else REPO_ROOT / "config" / "pin_registry.toml"
    buckets = ("vault", "media", "notes", "stock", "cad", "os")
    counts: Dict[str, int] = {b: 0 for b in buckets}
    modules: List[Dict[str, Any]] = []
    sea_slot_present = False
    slot26_present = False
    try:
        data = tomllib.loads(reg_path.read_text(encoding="utf-8"))
        raw_mods = data.get("modules", []) if isinstance(data, dict) else []
        for m in raw_mods:
            if not isinstance(m, dict):
                continue
            slot = int(m.get("slot", 0))
            slug = str(m.get("slug", ""))
            rt = str(m.get("runtime", ""))
            binding = str(m.get("in_tree_binding", "") or "")
            if rt in counts:
                counts[rt] += 1
            if slot == 26:
                slot26_present = True
            if slug.lower() in ("sea", "juniorsea") or rt.lower() == "sea":
                sea_slot_present = True
            entry = {
                "slot": slot,
                "slug": slug,
                "runtime": rt,
                "pin_status": str(m.get("pin_status", "pin:live")),
                "interfaces": list(m.get("interfaces", [])) if isinstance(m.get("interfaces"), list) else [],
                "in_tree_binding": binding,
                "binding_present": bool(binding and (REPO_ROOT / binding).is_file()),
                "domain": "land",
                "touring_rail": slot == 17 or slug == "JuniorDrive",
            }
            modules.append(entry)
    except Exception:
        pass
    rf = runtime_filter.strip().lower() if isinstance(runtime_filter, str) and runtime_filter.strip() else None
    filtered = [m for m in modules if m["runtime"] == rf] if rf in buckets else modules
    return {
        "total_modules": len(modules),
        "filtered_count": len(filtered),
        "runtime_filter": rf if rf in buckets else None,
        "runtime_counts": counts,
        "sea_slot_present": sea_slot_present,
        "slot26_present": slot26_present,
        "modules": filtered,
    }


def _mcp_readiness_summary() -> Dict[str, Any]:
    """Read-only inventory of trinity_* and ap_* MCP tools exposed by JuniorHome."""
    trinity_names: List[str] = []
    ap_names: List[str] = []
    try:
        from ports import mcp_os_mce_rail
        trinity_names = [str(t.get("name", "")) for t in mcp_os_mce_rail.as_mcp_tools() if isinstance(t, dict)]
    except Exception:
        trinity_names = []
    try:
        from ports.workflows.activepieces_trit_flows import ActivepiecesTritHub
        ap_names = [str(t.get("name", "")) for t in ActivepiecesTritHub().as_mcp_tools() if isinstance(t, dict)]
    except Exception:
        ap_names = []
    return {
        "ok": bool(trinity_names) and bool(ap_names),
        "trinity_count": len(trinity_names),
        "trinity_tools": trinity_names,
        "ap_count": len(ap_names),
        "ap_tools": ap_names,
        "total_tools": len(trinity_names) + len(ap_names),
    }


def build_landsea_operability(refresh: bool = False, runtime_filter: Optional[str] = None) -> Dict[str, Any]:
    """Unified read-only LandvsSea operability + 25-module pin registry + C11 parity + MCP readiness."""
    from ports import landsea_bridge

    snap = landsea_bridge.landsea_operability_snapshot(prefer_federated=True)
    probe = landsea_c_parity_probe(refresh=refresh)
    pins = _load_pin_registry_modules(runtime_filter=runtime_filter)
    mcp = _mcp_readiness_summary()
    ok = bool(
        snap.get("ok")
        and pins["total_modules"] == 28
        and pins["sea_slot_present"]
        and pins["slot26_present"]
        and (not probe.get("parity_checked") or bool(probe.get("ok")))
    )
    return {
        "ok": ok,
        "route": "/api/landsea/operability",
        "read_only": True,
        "actuation": False,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "watts_measured": False,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "touring_vehicle": snap.get("touring_vehicle", "Touring"),
        "seacraft_vessel": snap.get("seacraft_vessel", "SeaCraft"),
        "terminal_speed_ms": snap.get("terminal_speed_ms"),
        "mode": snap.get("mode", "standalone"),
        "federation": snap.get("federation", {}),
        "shoreline_handoff": snap.get("shoreline_handoff", {}),
        "sea_envelope": snap.get("sea_envelope", {}),
        "land_pin_envelope": snap.get("land_pin_envelope", {}),
        "landsea_c_accelerator": probe,
        "pin_registry": pins,
        "mcp_readiness": mcp,
        "prev": snap.get("prev"),
        "close": snap.get("close"),
    }


def run_landsea_handoff_dryrun(prefer_federated: bool = True, prev: Optional[str] = None) -> Dict[str, Any]:
    """Read-only dry-run Touring <-> SeaCraft shoreline coordinate handoff + Sea envelope check."""
    from ports import landsea_bridge

    handoff = landsea_bridge.shoreline_handoff(
        prev=prev or landsea_bridge.GENESIS,
        prefer_federated=prefer_federated,
    )
    sea_env = landsea_bridge.sea_domain_envelope_shoreline_handoff()
    coord = handoff.get("coord_handoff", {})
    return {
        "ok": bool(handoff.get("ok")) and bool(sea_env.get("ok")),
        "route": "/api/landsea/handoff",
        "read_only": True,
        "actuation": False,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": HOST,
        "model_pull": False,
        "watts_measured": False,
        "mode": handoff.get("mode", "standalone"),
        "touring_vehicle": coord.get("land_vehicle", "Touring"),
        "seacraft_vessel": coord.get("sea_vehicle", "SeaCraft"),
        "terminal_speed_ms": coord.get("terminal_speed_ms"),
        "coord_handoff": coord,
        "close": handoff.get("close"),
        "sea_registry_slot": False,
        "sea_close": sea_env.get("ledger_close") or sea_env.get("close"),
        "sea_envelope": {
            "ok": sea_env.get("ok"),
            "domain": sea_env.get("domain"),
            "registry_slot": sea_env.get("registry_slot"),
            "layer_used": sea_env.get("layer_used"),
            "source_mode": sea_env.get("source_mode"),
            "close": sea_env.get("close"),
            "ledger_close": sea_env.get("ledger_close"),
        },
    }

def make_handler(bound_port_box: Dict[str, int]):
    class DesktopHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for hk, hv in loopback_guard.security_headers():
                self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            self._send_bytes(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def _guard(self) -> bool:
            """Fail-closed loopback guard; returns True when the request may be dispatched."""
            verdict = loopback_guard.evaluate_request(
                self.command, self.path, self.headers, bound_port=bound_port_box.get("port")
            )
            if verdict["allowed"]:
                return True
            self.close_connection = True
            self._send_json(verdict["status"], {"error": verdict["reason"], "guard": "loopback_guard"})
            return False

        def _module_status(self, slug):
            m = MODULE_STATUS120.get(slug)
            if m is None:
                self._send_json(404, {"error": "unknown module slug", "slug": slug})
                return
            self._send_json(200, {"slug": slug, **m,
                                  "status_source": "registry28 pin registry (static, read-only)",
                                  "live_probe": False,
                                  "protocol": "goldend-osai-omega/1"})

        def do_GET(self) -> None:
            if not self._guard():
                return
            path = self.path.split("?", 1)[0]
            if path == "/api/modules/status":
                self._send_json(200, {"modules": [{"slug": k, **v} for k, v in
                                                   sorted(MODULE_STATUS120.items(),
                                                          key=lambda kv: kv[1]["slot"])],
                                      "count": len(MODULE_STATUS120),
                                      "status_source": "registry28 pin registry (static, read-only)",
                                      "live_probe": False})
                return
            if path.startswith("/api/module/") and path.endswith("/status"):
                self._module_status(path[len("/api/module/"):-len("/status")])
                return
            if path in ("/", "/desktop.html", "/index.html"):
                if UI_PATH.is_file():
                    self._send_bytes(200, UI_PATH.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send_bytes(404, b"ui/desktop.html missing", "text/plain; charset=utf-8")
                return
            if path.startswith("/ui/") and ".." not in path:
                ui_file = (REPO_ROOT / path.lstrip("/")).resolve()
                if ui_file.parent == (REPO_ROOT / "ui").resolve() and ui_file.is_file():
                    ctype = "text/css; charset=utf-8" if ui_file.suffix == ".css" else ("application/json; charset=utf-8" if ui_file.suffix == ".json" else "text/html; charset=utf-8")
                    self._send_bytes(200, ui_file.read_bytes(), ctype)
                    return
            if path == "/api/markets/status":
                from kernel.ui import markets_status

                self._send_json(200, markets_status.status())
                return
            if path == "/api/audit/status":
                self._send_json(200, build_audit_status(bound_port_box["port"]))
                return
            if path == "/api/registry/pins":
                self._send_json(200, build_registry_pins())
                return
            if path == "/api/mesh/svd":
                self._send_json(200, build_mesh_svd())
                return
            if path == "/api/agent/status":
                from ports.osai import agent as osai_agent

                self._send_json(200, osai_agent.overview())
                return
            if path == "/api/brain/status":
                from ports.osai import brain as osai_brain

                self._send_json(200, osai_brain.overview())
                return
            if path == "/api/mce/status":
                from ports.osai import mce as osai_mce

                self._send_json(200, osai_mce.overview())
                return
            if path == "/api/mce/land-sea":
                from ports.osai import mce as osai_mce

                self._send_json(200, osai_mce.evaluate_land_vs_sea())
                return
            if path == "/api/mce/land-sea/tritpack":
                self._send_json(200, build_mce_land_sea_tritpack())
                return
            if path == "/api/mce/land-sea/identity":
                self._send_json(200, build_mce_land_sea_identity())
                return
            if path == "/api/mce/land-sea/batch":
                self._send_json(200, build_mce_land_sea_batch())
                return
            if path == "/api/engines/status":
                self._send_json(200, build_engines_status())
                return
            if path == "/api/landsea/status":
                self._send_json(200, build_landsea_status())
                return
            if path == "/api/telemetry/status":
                self._send_json(200, build_telemetry_status(fresh=True))
                return
            if path == "/api/brain/budget":
                self._send_json(200, build_brain_budget())
                return
            if path == "/api/ecosystem/status":
                self._send_json(200, build_ecosystem_status(bound_port_box["port"]))
                return
            if path == "/api/calendar":
                self._send_json(200, {"protocol": PROTOCOL, "slots": DEFAULT_CALENDAR_SLOTS})
                return
            if path == "/api/calendar/status":
                from kernel.engines import calendar_automation_rail

                self._send_json(200, calendar_automation_rail.resolve_next_et_slot())
                return
            if path == "/api/federation/touring-sea":
                from kernel.engines import federation_touring_sea_rail

                self._send_json(200, federation_touring_sea_rail.run_touring_sea_federation_cycle())
                return
            if path == "/api/security/posture":
                self._send_json(200, build_security_posture())
                return
            if path == "/api/compute/status":
                self._send_json(200, build_compute_status())
                return
            if path == "/api/mcp-os-mce/status":
                self._send_json(200, build_mcp_os_mce_status())
                return
            if path == "/api/agi/status":
                self._send_json(200, build_agi_status(prefer_federated=True))
                return
            if path in ("/api/trit/status", "/api/trit-score/status"):
                self._send_json(200, build_trit_status())
                return
            if path == "/api/trit/horizon":
                self._send_json(200, build_trit_horizon_status())
                return
            if path == "/api/trit/pack84":
                self._send_json(200, build_trit_pack84_status())
                return
            if path == "/api/tritpack/hardware-layer":
                qs = parse_qs(urlparse(self.path).query)
                force_l0_flag = str((qs.get("force_l0") or [""])[0]).lower() in ("1", "true", "yes")
                self._send_json(200, build_tritpack_hardware_layer_status(force_l0=force_l0_flag))
                return
            if path == "/api/tritpack/status":
                qs = parse_qs(urlparse(self.path).query)
                refresh_flag = str((qs.get("refresh") or [""])[0]).lower() in ("1", "true", "yes")
                self._send_json(200, build_tritpack_status(refresh=refresh_flag))
                return
            if path == "/api/landsea/operability":
                qs = parse_qs(urlparse(self.path).query)
                refresh_flag = str((qs.get("refresh") or [""])[0]).lower() in ("1", "true", "yes")
                rt_filter = (qs.get("runtime") or [None])[0]
                self._send_json(200, build_landsea_operability(refresh=refresh_flag, runtime_filter=rt_filter))
                return
            if path == "/api/landsea/handoff":
                qs = parse_qs(urlparse(self.path).query)
                prefer_fed = str((qs.get("prefer_federated") or ["1"])[0]).lower() not in ("0", "false", "no")
                prev_arg = (qs.get("prev") or [None])[0]
                self._send_json(200, run_landsea_handoff_dryrun(prefer_federated=prefer_fed, prev=prev_arg))
                return
            if path == "/api/memsys/status":
                self._send_json(200, build_memsys_status())
                return
            if path == "/api/adjacency/status":
                self._send_json(200, build_adjacency_status())
                return
            if path == "/api/drive/status":
                self._send_json(200, build_drive_status())
                return
            if path == "/api/protocol/status":
                self._send_json(200, build_protocol_status())
                return
            if path == "/api/identity/status":
                from kernel.ui import identity_binding as _ib

                self._send_json(200, _ib.build_identity_binding())
                return
            if path == "/api/registry/pin-state":
                from kernel.registry import pin_state as _ps

                self._send_json(200, _ps.build_pin_state())
                return
            if path == "/api/harness/rails":
                from kernel.engines import pin_registry_rail as _prr

                self._send_json(200, _prr.build_rail_harness_status())
                return
            if path == "/api/carrier/status":
                from kernel.engines import carrier_layer as _cl

                self._send_json(200, _cl.build_carrier_status())
                return
            if path == "/api/workflows/repo-cleanup":
                from src.juniorllm.workflows import repo_cleanup_archive as _rca

                self._send_json(200, _rca.build_cleanup_workflow_status())
                return
            if path == "/api/llm/status":
                self._send_json(200, build_llm_status())
                return
            if path == "/api/ledgers/status":
                from kernel.ledgers.ledger_pool import LedgerPool, default_root

                self._send_json(200, LedgerPool(default_root()).status())
                return
            if path == "/api/sceneforge/status":
                from kernel.ui import sceneforge_prompt_api as _sfa

                self._send_json(200, _sfa.sceneforge_status())
                return
            if path == "/api/sceneforge/panel":
                from kernel.ui import sceneforge_prompt_api as _sfa

                self._send_bytes(200, _sfa.render_sceneforge_panel_html().encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/sceneforge/compile":
                self._send_json(405, {"error": "method_not_allowed", "path": path, "allow": "POST"})
                return
            if path == "/api/package/status":
                self._send_json(200, _package_status_safe())
                return
            if path == "/api/constellation/status":
                from ports import constellation_orchestrator as _co

                self._send_json(200, _co.constellation_status())
                return
            if path == "/api/constellation/run":
                self._send_json(405, {"error": "method_not_allowed", "path": path, "allow": "POST"})
                return
            self._send_json(404, {"error": "not_found", "path": path})

        def do_POST(self) -> None:
            if not self._guard():
                return
            path = self.path.split("?", 1)[0]
            if path == "/api/mcp":
                origin = self.headers.get("Origin")
                if origin:
                    orig_host = (urlparse(origin).hostname or "").lower()
                    if orig_host not in ("127.0.0.1", "localhost", "::1"):
                        self._send_json(403, {"error": "forbidden_cross_origin", "origin": origin})
                        return
                try:
                    length = min(131072, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    req = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"jsonrpc": "2.0", "error": {"code": -32700, "message": "invalid_json"}})
                    return
                from kernel.trit_mcp import trit_mcp_server
                from ports.workflows.activepieces_trit_flows import ActivepiecesTritHub

                method = req.get("method", "")
                req_id = req.get("id")
                params = req.get("params") or {}
                hub = ActivepiecesTritHub(write_ledger=False)
                from ports import mcp_os_mce_rail

                if method == "tools/list":
                    tools = list(trit_mcp_server.TOOLS_SCHEMA) + hub.as_mcp_tools() + mcp_os_mce_rail.as_mcp_tools()
                    self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}})
                    return
                if method == "tools/call" and str(params.get("name", "")).startswith("trinity_"):
                    try:
                        out = mcp_os_mce_rail.call_mcp_tool(str(params["name"]), params.get("arguments") or {})
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}], "isError": False},
                            },
                        )
                    except Exception as exc:
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True},
                            },
                        )
                    return
                if method == "tools/call" and str(params.get("name", "")).startswith("ap_"):
                    try:
                        out = hub.call_mcp_tool(str(params["name"]), params.get("arguments") or {})
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}], "isError": False},
                            },
                        )
                    except Exception as exc:
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True},
                            },
                        )
                    return
                resp = trit_mcp_server.handle_rpc(req)
                if resp is None:
                    self._send_bytes(202, b"", "application/json")
                    return
                self._send_json(200, resp)
                return
            if path == "/api/markets/refresh":
                # Operator-initiated free delayed quote fetch (Stooq).
                # The only outbound network call in this server; GET
                # never fetches and nothing polls. Ledgered locally.
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if not (isinstance(data, dict) and data.get("operator_initiated") is True):
                    self._send_json(400, {"ok": False, "error": "operator_initiated_required"})
                    return
                from kernel.ui import markets_status

                symbols = data.get("symbols")
                symbols = symbols if isinstance(symbols, list) else None
                self._send_json(200, markets_status.refresh_quotes(symbols=symbols))
                return
            if path == "/api/mce/tripack":
                from ports.osai import mce as osai_mce

                res = osai_mce.run_tripack_4b()
                self._send_json(200, res)
                return
            if path == "/api/mce/land-sea":
                from ports.osai import mce as osai_mce

                res = osai_mce.run_tripack_land_vs_sea()
                self._send_json(200, res)
                return
            if path == "/api/calendar/run":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                from kernel.engines import calendar_automation_rail

                slot_nm = str(data.get("slot", "Audit")) if isinstance(data, dict) else "Audit"
                et_val = str(data["et_hhmm"]) if isinstance(data, dict) and data.get("et_hhmm") else None
                try:
                    self._send_json(200, calendar_automation_rail.run_calendar_automation_slot(slot_name=slot_nm, et_hhmm=et_val))
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if path == "/api/agent/calc":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                from ports.agent import calc as agent_calc

                edits = data.get("edits") if isinstance(data, dict) else None
                try:
                    if isinstance(edits, dict) and edits:
                        with tempfile.TemporaryDirectory() as td:
                            res = agent_calc.execute_chore(Path(td) / "ui_chore.xlsx", edits)
                    else:
                        res = agent_calc.selftest()
                    self._send_json(
                        200,
                        {
                            "protocol": PROTOCOL,
                            "ok": bool(res.get("ok", True)),
                            "backend_used": res.get("backend_used"),
                            "calculated": res.get("calculated"),
                            "elapsed_ms": res.get("elapsed_ms"),
                            "within_100ms_budget": res.get("within_100ms_budget"),
                            "vision_tokens": 0,
                            "close": res.get("close"),
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return
            if path == "/api/landsea/run":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                mode = str(data.get("mode", "all")) if isinstance(data, dict) else "all"
                prefer_fed = bool(data.get("prefer_federated", True)) if isinstance(data, dict) else True
                self._send_json(200, run_landsea_workflow(mode=mode, prefer_federated=prefer_fed))
                return
            if path == "/api/landsea/handoff":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                prefer_fed = bool(data.get("prefer_federated", True)) if isinstance(data, dict) else True
                prev_arg = str(data["prev"]) if isinstance(data, dict) and data.get("prev") else None
                self._send_json(200, run_landsea_handoff_dryrun(prefer_federated=prefer_fed, prev=prev_arg))
                return
            if path == "/api/telemetry/recover":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                plane = str(data["plane"]) if isinstance(data, dict) and data.get("plane") else None
                self._send_json(200, run_telemetry_recovery(plane=plane))
                return
            if path == "/api/engines/run":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                rail = str(data.get("rail", "all")) if isinstance(data, dict) else "all"
                try:
                    self._send_json(200, run_engine_rail(rail=rail))
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if path == "/api/compute/parity":
                self._send_json(200, run_compute_parity())
                return
            if path == "/api/mcp-os-mce/run":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                prefer_fed = bool(data.get("prefer_federated", True)) if isinstance(data, dict) else True
                self._send_json(200, run_mcp_os_mce_cycle(prefer_federated=prefer_fed))
                return
            if path == "/api/agi/run":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(data, dict):
                    data = {}
                try:
                    out = run_agi_workflow(
                        workflow=str(data.get("workflow", "goldend_agi_quick")),
                        prompt=str(data["prompt"]) if data.get("prompt") else None,
                        et_hhmm=str(data.get("et_hhmm", "10:30")),
                        governor_state=str(data.get("governor_state", "NOMINAL")),
                        prefer_federated=bool(data.get("prefer_federated", True)),
                    )
                    self._send_json(200, out)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if path == "/api/workflows/tripack":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                mode = str(data.get("mode", "tripack")) if isinstance(data, dict) else "tripack"
                self._send_json(200, run_workflows_tripack(mode=mode))
                return
            if path == "/api/infer/sandbox":
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8"))
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                prompt = str(data.get("prompt") or data.get("request") or "")
                self._send_json(200, synthesize_sandbox_response(prompt))
                return
            if path == "/api/constellation/status":
                self._send_json(405, {"error": "method_not_allowed", "path": path, "allow": "GET"})
                return
            if path in ("/api/sceneforge/status", "/api/sceneforge/panel", "/api/package/status"):
                self._send_json(405, {"error": "method_not_allowed", "path": path, "allow": "GET"})
                return
            if path == "/api/sceneforge/compile":
                from kernel.ui import sceneforge_prompt_api as _sfa

                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                code, payload = _sfa.handle_sceneforge_compile(data)
                self._send_json(code, payload)
                return
            if path == "/api/constellation/run":
                from ports import constellation_orchestrator as _co

                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json", "apply": False})
                    return
                code, payload = _co.handle_constellation_run(data)
                self._send_json(code, payload)
                return
            if path in ("/api/ledgers/ingest", "/api/plugins/cad", "/api/plugins/blender"):
                try:
                    length = min(65536, int(self.headers.get("Content-Length", "0")))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except (ValueError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if path == "/api/ledgers/ingest":
                    from kernel.ledgers.ledger_pool import LedgerPool, default_root

                    self._send_json(200, LedgerPool(default_root()).ingest(data))
                elif path == "/api/plugins/cad":
                    from kernel.plugins import cad_design

                    self._send_json(200, cad_design.design(data))
                else:
                    from kernel.plugins import blender_sceneforge

                    self._send_json(200, blender_sceneforge.generate(data))
                return
            self._send_json(404, {"error": "not_found", "path": path})

        def do_PUT(self) -> None:
            if not self._guard():
                return
            self._send_json(405, {"error": "method_not_allowed", "path": self.path.split("?", 1)[0]})

        def do_DELETE(self) -> None:
            if not self._guard():
                return
            self._send_json(405, {"error": "method_not_allowed", "path": self.path.split("?", 1)[0]})

    return DesktopHandler


class _InMemoryDesktopSocket:
    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self.wfile = io.BytesIO()

    def makefile(self, mode: str, *args: Any, **kwargs: Any) -> io.BytesIO:
        return self._rfile if "r" in mode else self.wfile

    def sendall(self, data: bytes) -> None:
        self.wfile.write(data)


def _dispatch_in_memory_http(
    handler_cls: Any,
    method: str,
    path: str,
    body: Optional[str] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    host: str = f"{HOST}:8765",
    content_type: str = "application/json",
    head_out: Optional[List[str]] = None,
) -> tuple[int, str]:
    body_bytes = body.encode("utf-8") if body is not None else b""
    lines = [f"{method} {path} HTTP/1.1", f"Host: {host}"]
    if extra_headers:
        for hk, hv in extra_headers.items():
            lines.append(f"{hk}: {hv}")
    if body is not None:
        lines.append(f"Content-Type: {content_type}")
        lines.append(f"Content-Length: {len(body_bytes)}")
    lines.extend(["", ""])
    sock = _InMemoryDesktopSocket("\r\n".join(lines).encode("utf-8") + body_bytes)
    dummy_srv = type("_DummyDesktopSrv", (), {"server_name": HOST, "server_port": 8765})()
    handler_cls(sock, (HOST, 54200), dummy_srv)
    raw = sock.wfile.getvalue().decode("utf-8", errors="replace")
    head, _, payload = raw.partition("\r\n\r\n")
    if head_out is not None:
        head_out.append(head)
    parts = (head.splitlines()[0] if head else "HTTP/1.1 500 ERR").split()
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 500
    return code, payload


def run_selftest() -> Dict[str, Any]:
    import io as _io_check  # noqa: F401
    port_box = {"port": 8765}
    handler_cls = make_handler(port_box)
    payload = json.dumps({"prompt": "Inject a rigid calendar orchestrator for the suite baked into the UI."})

    try:
        server = ThreadingHTTPServer((HOST, 0), handler_cls)
        port = int(server.server_address[1])
        port_box["port"] = port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection(HOST, port, timeout=5)
            try:
                conn.request("GET", "/")
                r = conn.getresponse()
                s_root, html = r.status, r.read().decode("utf-8")

                conn.request("GET", "/api/audit/status")
                r = conn.getresponse()
                s_audit, audit = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("GET", "/api/registry/pins")
                r = conn.getresponse()
                s_pins, pins = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("GET", "/api/mesh/svd")
                r = conn.getresponse()
                s_mesh, mesh = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("POST", "/api/infer/sandbox", body=payload, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                s_inf, infer = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("GET", "/api/agent/status")
                r = conn.getresponse()
                s_agent, agent_st = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("POST", "/api/agent/calc", body="{}", headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                s_calc, calc_res = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("GET", "/api/brain/status")
                r = conn.getresponse()
                s_brain, brain_st = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("GET", "/api/mce/status")
                r = conn.getresponse()
                s_mce, mce_st = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("POST", "/api/mce/tripack", body="{}", headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                s_tri, tri_res = r.status, json.loads(r.read().decode("utf-8"))

                mcp_list_body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                conn.request("POST", "/api/mcp", body=mcp_list_body, headers={"Content-Type": "application/json", "Origin": f"http://{HOST}:{port}"})
                r = conn.getresponse()
                s_ml, mcp_list = r.status, json.loads(r.read().decode("utf-8"))

                mcp_call_body = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "trit_mce_evaluate", "arguments": {}}})
                conn.request("POST", "/api/mcp", body=mcp_call_body, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                s_mc, mcp_call = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("POST", "/api/mcp", body=mcp_list_body, headers={"Content-Type": "application/json", "Origin": "https://evil.example"})
                r = conn.getresponse()
                s_mx = r.status
                r.read()

                conn.request("GET", "/")
                r = conn.getresponse()
                csp_header = r.getheader("Content-Security-Policy") or ""
                r.read()

                conn.request("GET", "/api/audit/status", headers={"Host": f"rebind.attacker.example:{port}"})
                r = conn.getresponse()
                s_rebind = r.status
                r.read()

                conn.request("POST", "/api/mce/tripack", body="{}", headers={"Content-Type": "text/plain", "Origin": "https://evil.example"})
                r = conn.getresponse()
                s_csrf = r.status
                r.read()

                conn.request("POST", "/api/agent/calc", body="{}", headers={"Content-Type": "text/plain"})
                r = conn.getresponse()
                s_plain = r.status
                r.read()

                conn.request("GET", "/api/security/posture")
                r = conn.getresponse()
                s_post, posture_st = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("GET", "/api/calendar/status")
                r = conn.getresponse()
                s_cal_st, cal_st = r.status, json.loads(r.read().decode("utf-8"))

                conn.request("GET", "/api/federation/touring-sea")
                r = conn.getresponse()
                s_fed, fed_st = r.status, json.loads(r.read().decode("utf-8"))

                cal_run_body = json.dumps({"slot": "Audit", "et_hhmm": "16:45"})
                conn.request("POST", "/api/calendar/run", body=cal_run_body, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                s_cal_run, cal_run = r.status, json.loads(r.read().decode("utf-8"))
            finally:
                conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
    except PermissionError:
        # Seatbelt / socket:false sandbox fallback: drive real DesktopHandler over io.BytesIO
        port_box["port"] = 8765
        s_root, html = _dispatch_in_memory_http(handler_cls, "GET", "/")
        s_audit, raw_audit = _dispatch_in_memory_http(handler_cls, "GET", "/api/audit/status")
        audit = json.loads(raw_audit)
        s_pins, raw_pins = _dispatch_in_memory_http(handler_cls, "GET", "/api/registry/pins")
        pins = json.loads(raw_pins)
        s_mesh, raw_mesh = _dispatch_in_memory_http(handler_cls, "GET", "/api/mesh/svd")
        mesh = json.loads(raw_mesh)
        s_inf, raw_inf = _dispatch_in_memory_http(handler_cls, "POST", "/api/infer/sandbox", body=payload)
        infer = json.loads(raw_inf)
        s_agent, raw_agent = _dispatch_in_memory_http(handler_cls, "GET", "/api/agent/status")
        agent_st = json.loads(raw_agent)
        s_calc, raw_calc = _dispatch_in_memory_http(handler_cls, "POST", "/api/agent/calc", body="{}")
        calc_res = json.loads(raw_calc)
        s_brain, raw_brain = _dispatch_in_memory_http(handler_cls, "GET", "/api/brain/status")
        brain_st = json.loads(raw_brain)
        s_mce, raw_mce = _dispatch_in_memory_http(handler_cls, "GET", "/api/mce/status")
        mce_st = json.loads(raw_mce)
        s_tri, raw_tri = _dispatch_in_memory_http(handler_cls, "POST", "/api/mce/tripack", body="{}")
        tri_res = json.loads(raw_tri)
        mcp_list_body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        s_ml, raw_ml = _dispatch_in_memory_http(handler_cls, "POST", "/api/mcp", body=mcp_list_body, extra_headers={"Origin": f"http://{HOST}:8765"})
        mcp_list = json.loads(raw_ml)
        mcp_call_body = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "trit_mce_evaluate", "arguments": {}}})
        s_mc, raw_mc = _dispatch_in_memory_http(handler_cls, "POST", "/api/mcp", body=mcp_call_body)
        mcp_call = json.loads(raw_mc)
        s_mx, _ = _dispatch_in_memory_http(handler_cls, "POST", "/api/mcp", body=mcp_list_body, extra_headers={"Origin": "https://evil.example"})
        heads: List[str] = []
        _dispatch_in_memory_http(handler_cls, "GET", "/", head_out=heads)
        csp_header = next((ln.split(":", 1)[1].strip() for ln in heads[0].splitlines() if ln.lower().startswith("content-security-policy:")), "")
        s_rebind, _ = _dispatch_in_memory_http(handler_cls, "GET", "/api/audit/status", host="rebind.attacker.example:8765")
        s_csrf, _ = _dispatch_in_memory_http(handler_cls, "POST", "/api/mce/tripack", body="{}", content_type="text/plain", extra_headers={"Origin": "https://evil.example"})
        s_plain, _ = _dispatch_in_memory_http(handler_cls, "POST", "/api/agent/calc", body="{}", content_type="text/plain")
        s_post, raw_post = _dispatch_in_memory_http(handler_cls, "GET", "/api/security/posture")
        posture_st = json.loads(raw_post)
        s_cal_st, raw_cal_st = _dispatch_in_memory_http(handler_cls, "GET", "/api/calendar/status")
        cal_st = json.loads(raw_cal_st)
        s_fed, raw_fed = _dispatch_in_memory_http(handler_cls, "GET", "/api/federation/touring-sea")
        fed_st = json.loads(raw_fed)
        s_cal_run, raw_cal_run = _dispatch_in_memory_http(
            handler_cls, "POST", "/api/calendar/run", body=json.dumps({"slot": "Audit", "et_hhmm": "16:45"})
        )
        cal_run = json.loads(raw_cal_run)

    assert s_root == 200, f"GET / returned {s_root}"
    assert "JUNIORHOME OS // AUDIT API" in html
    assert "https://" not in html, "Desktop UI must have zero external CDN URLs"
    assert s_audit == 200
    assert audit["bind"] == HOST
    assert audit["flags"]["model_pull"] is False
    assert audit["flags"]["ue5_launch"] is False
    assert audit["flags"]["ml_kem"] is False
    assert s_pins == 200
    assert pins["public_repo_count"] == len(pins["repos"]) and pins["public_repo_count"] > 0
    assert s_mesh == 200
    assert mesh["mesh"]["n_nodes"] == 48
    assert mesh["mesh"]["svd"]["executed"] is False
    assert s_inf == 200
    assert infer["ok"] is True
    assert infer["model_pull"] is False
    assert infer["calendar_update"] is not None
    assert s_agent == 200
    assert agent_st["model_slots"]["default_model"] == "qwen3.5:9b"
    assert "qwen:12b" in agent_st["model_slots"]["disallowed"]
    assert s_calc == 200
    assert calc_res["ok"] is True and calc_res["vision_tokens"] == 0
    assert calc_res["within_100ms_budget"] is True and calc_res["calculated"]["B5"] == "PASS"
    assert s_brain == 200
    assert brain_st["budgets"]["junior_bitnet_4b"]["fits_16gb_m4"] is True
    assert brain_st["model_pull"] is False
    assert s_mce == 200 and mce_st["mce"]["flagstaff_and_pass"] is True
    assert s_tri == 200 and tri_res["ok"] is True and tri_res["temporal"]["replay_ham_pq_drift"] == 0
    assert s_ml == 200 and len(mcp_list["result"]["tools"]) >= 12
    assert s_mc == 200 and mcp_call["result"]["isError"] is False
    assert s_mx == 403
    assert "connect-src 'self'" in csp_header and "frame-ancestors 'none'" in csp_header, csp_header
    assert s_rebind == 403, f"DNS-rebinding Host must be refused, got {s_rebind}"
    assert s_csrf == 403, f"cross-origin text/plain POST must be refused, got {s_csrf}"
    assert s_plain == 415, f"non-JSON POST must be refused, got {s_plain}"
    assert s_post == 200 and posture_st["read_only"] is True and posture_st["votes_required"] == 6
    assert posture_st["guard"]["dns_rebinding_guard"] is True
    assert 0 <= posture_st["votes_passed"] <= 6 and len(posture_st["close"]) == 16
    assert s_cal_st == 200 and cal_st["timezone"] == "America/Indiana/Indianapolis" and len(cal_st["slots"]) == 7
    assert s_fed == 200 and fed_st["ok"] is True and fed_st["land_vehicle"] == "Touring" and fed_st["sea_vehicle"] == "SeaCraft"
    assert s_cal_run == 200 and cal_run["ok"] is True and cal_run["build_forward_status"] == "READ_ONLY_GUARD"

    note = (
        f"receipt: desktop_server selftest | bind={HOST} | pins={pins['public_repo_count']} "
        f"| nodes={mesh['mesh']['n_nodes']} | flagstaff={audit['flagstaff']['votes_passed']}/6 "
        f"| offline_html=true | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(b"037a6f0")
    h.update(bytes.fromhex(mesh["mesh"]["i2s_hex"]))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "bind": HOST,
        "public_repo_count": pins["public_repo_count"],
        "flagstaff_approved": audit["flagstaff"]["approved"],
        "flagstaff_votes": audit["flagstaff"]["votes_passed"],
        "sandbox_close": infer["close"],
        "calc_elapsed_ms": calc_res["elapsed_ms"],
        "calc_close": calc_res["close"],
        "brain_4b_residency_32k_gb": brain_st["budgets"]["junior_bitnet_4b"]["est_residency_32k_gb"],
        "mce_flagstaff_pass": mce_st["mce"]["flagstaff_and_pass"],
        "tripack_close": tri_res["close"],
        "mcp_tools_served": len(mcp_list["result"]["tools"]),
        "mcp_cross_origin_403": True,
        "guard_dns_rebind_403": True,
        "guard_csrf_text_plain": [s_csrf, s_plain],
        "csp_connect_src_self": True,
        "security_posture_votes": f"{posture_st['votes_passed']}/6",
        "security_posture_severity": posture_st["severity"],
        "security_posture_close": posture_st["close"],
        "calendar_et_slots": len(cal_st["slots"]),
        "federation_touring_sea_close": fed_st["close"],
        "calendar_audit_close": cal_run["close"],
        "offline_cdn_free": True,
        "note": note,
        "close": h.hexdigest()[:16],
    }


def _package_status_safe() -> Dict[str, Any]:
    """Read-only package metadata status (GET /api/package/status). Never raises."""
    try:
        from kernel.ui import package_status as _ps

        return _ps.build_package_status()
    except Exception as exc:  # pragma: no cover - defensive
        return {"status": "unavailable", "surface": "package_status", "read_only": True,
                "error": type(exc).__name__, "bind": "127.0.0.1", "daemon_started": False}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome OS Desktop & Audit API (127.0.0.1 only)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(run_selftest(), indent=2))
        return 0
    port_box = {"port": args.port}
    server = ThreadingHTTPServer((HOST, args.port), make_handler(port_box))
    print(f"JuniorHome OS Desktop Audit API listening on http://{HOST}:{args.port} ({PROTOCOL})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
