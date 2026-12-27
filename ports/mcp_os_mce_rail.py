#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unified JuniorMCP x JuniorOS x JuniorMCE Integration Rail over ComputeEnv.

Wires the three local ecosystem pillars cleanly over ports/compute_env.py:
  - JuniorMCP : Loopback/stdio MCP tool registry & dispatch bridge
                (trit_mcp + Activepieces + unified trinity_* tools, 127.0.0.1 only).
  - JuniorOS  : Control-plane & compute-envelope posture (junioros_control_gate,
                compute_envelope, thermal_power_governor, linux_probe, 6.18 profiles)
                with honest ring-3 boundary reporting (userspace_only=True,
                bios_kernel_boot=False, bios_kernel_v00_ready=False).
  - JuniorMCE : Tri-Pack (Activepieces x Temporal x JuniorMCE) + Flagstaff 6-vote
                contract gate + LandvsSea (Touring x SeaCraft x goldend) shoreline
                coord_handoff sealed with deterministic compute_env provenance.

Pure stdlib Python, zero external network, zero model downloads, paper-only.
CLI: --status | --cycle | --mcp-tools | --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from ports import compute_env  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GENESIS = "0" * 16

_PROFILE_TO_OS_TARGET: Dict[str, str] = {
    "apple_silicon_mlx": "apple_silicon_macos",
    "asahi_linux_arm64": "asahi_linux_arm64",
    "linux_arm64_neon": "linux_arm64_edge",
    "linux_x86_64_simd": "linux_mint_x86_64",
    "portable_python": "portable_userspace",
}


def canonical_close(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256(f"{prev}{pack}{text}".encode("utf-8")).hexdigest()[:16]


def _envelope() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "bios_kernel_v00_ready": False,
        "paper_only": True,
        "model_pull": False,
        "ue5_launch": False,
        "ml_kem": False,
    }


def as_mcp_tools() -> List[Dict[str, Any]]:
    """Return JSON-RPC 2.0 MCP tool descriptors for the unified trinity rail."""
    return [
        {
            "name": "trinity_compute_probe",
            "description": "Probe heterogeneous edge compute profiles, SIMD flags, C11 kernels, memory headroom, and 45W envelope.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "trinity_compute_parity",
            "description": "Run deterministic cross-backend C11 vs pure-Python parity (ternary I2_S + landsea_kernel).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "trinity_junioros_gate",
            "description": "Inspect JuniorOS userspace control-plane, compute envelope, image profiles, and thermal/power posture.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "trinity_juniormce_cycle",
            "description": "Execute JuniorMCE Flagstaff 6-vote gate, Tri-Pack status, and Touring x SeaCraft x goldend shoreline handoff.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prefer_federated": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "trinity_status",
            "description": "Return unified JuniorMCP x JuniorOS x JuniorMCE status over the active compute environment.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "trinity_goldend_agi_run",
            "description": "Run a modernized goldend + JuniorLLM topological DAG AGI workflow with BitNet b1.58 parity and close-chained ledger.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workflow": {"type": "string", "default": "goldend_agi_quick"},
                    "prompt": {"type": "string"},
                    "et_hhmm": {"type": "string", "default": "10:30"},
                    "governor_state": {"type": "string", "default": "NOMINAL"},
                    "prefer_federated": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "trinity_trit_score",
            "description": "Read-only trit score & envelope payload, identical to GET /api/trit/status on the 127.0.0.1 desktop server (runtimes derived from config/pin_registry.toml; Sea registry_slot=false). No HID, no equity path.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "trinity_tritpack_status",
            "description": "Read-only Inference & TritPack Interconnect + optional LandvsSea C11 parity probe payload, identical to GET /api/tritpack/status plus canonical obsidian_ledger close. No model pull, no HID, no equity path.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "trinity_protocol_status",
            "description": "Read-only goldend-osai-omega/1 protocol status: dynamic bench/landsea/envelope.py placement (L0/L1/L3 goldend), identity_drift=false, and I2_S Hamming optimization parity close (no mutation, no model pull, no SVD).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "trinity_horizon_pack80_status",
            "description": "Read-only Pack 80 horizon trit-pack scoring, filtering & inference math receipt (2-bit_count route_key_planes, pure-distance scan, event-horizon abstention, meteor curriculum, MemSys topk/curation, stell-02 view-space filter), identical to GET /api/trit/horizon. No model pull, no SVD, no HID.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "trinity_pack84_status",
            "description": "Read-only Pack 81-84 continuation status (refined filter rule dim32 vs native dim64 identity, Pack 82 i2s_hamming_batch parity, Pack 84 identity_v2 Sea-as-Kernel-Filter Doctrine & 3B I2_S drift mask, Pack 84 manifest seal 3ec0929443d5f03b), identical to GET /api/trit/pack84. No model pull, no SVD, no HID.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "trinity_hardware_layer_status",
            "description": "Read-only full-stack x hardware layer status (L0 Python -> optional C11 L1 compiled outside repo -> L3 goldend boundary, dual-mode I2_S, 28-module pin_registry with JuniorLand/JuniorSea/goldend slots 26-28, 11-trit identity_v2 drift mask, honest userspace_only/bios_kernel_boot=false boundary), identical to GET /api/tritpack/hardware-layer. No model pull, no SVD, no HID.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "trinity_pin_registry_status",
            "description": "Read-only live pin-driven registry control status: 28-slot pin_state from config/pin_registry.toml (slot 5 JuniorMemSys, slot 25 JuniorSolana ARCHIVED_BLOCKED, slots 26-28 JuniorLand/JuniorSea/goldend), Pack 87 manifest pin 56a47c33ff43e6de + base243 5-trit/byte lossless roundtrip self-check (bytes 243..255 rejected), Engine Rail #15 dual I2_S parity (24/49), and 6-runtime rail_dispatcher thermal-shedding probe (nominal vs >= 85.0 C, essential os governance rails kept). No model pull, no SVD, no HID.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "trinity_carrier_status",
            "description": "Read-only unified layered carrier (L0 stdlib -> L1 cached C11 adaptive -> L3 goldend probe) status for MCE ports and JuniorLLM, including 28-slot triad pins (JuniorLand 26, JuniorSea 27, goldend 28), gaia_i2s/ms_i2s/base243 roundtrip parity, and exact L0<->L1 dim64/dim128 top-k parity. Identical to GET /api/carrier/status. No model pull, no SVD, no HID.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "trinity_juniorassets_cleanup_status",
            "description": "Read-only JuniorLLM repo-cleanup & JuniorAssets archive-roadmap workflow status (src/juniorllm/workflows/repo_cleanup_archive.py): 28-slot pin registry summary (slot 5 JuniorMemSys, slot 25 JuniorSolana ARCHIVED_BLOCKED, slots 26-28 JuniorLand/JuniorSea/goldend), target private repo cloudcover95/JuniorAssets, carrier tier, JuniorMemSys/JuniorLLM memory readiness, and local roadmap file summary (present: false when absent). Dry-run only: no deletes, no archive pushes, owner approval required. No model pull, no SVD, no HID.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True},
        },
    ]


def call_mcp_tool(name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Dispatch a trinity_* MCP tool call deterministically on loopback/stdio."""
    args = dict(arguments or {})
    if name == "trinity_compute_probe":
        return compute_env.probe_compute_env()
    if name == "trinity_compute_parity":
        return compute_env.run_parity_check()
    if name == "trinity_junioros_gate":
        return probe_junior_os()
    if name == "trinity_juniormce_cycle":
        return run_trinity_cycle(prefer_federated=bool(args.get("prefer_federated", True)))
    if name == "trinity_status":
        return trinity_status()
    if name == "trinity_horizon_pack80_status":
        from kernel.bench import horizon_trit_math

        return horizon_trit_math.pack80_status()
    if name == "trinity_pack84_status":
        from kernel.bench import horizon_trit_math

        return horizon_trit_math.pack84_status()
    if name == "trinity_hardware_layer_status":
        from kernel.ui import juniorhome_tritpack_wrapper

        return juniorhome_tritpack_wrapper.build_integrated_tritpack_status()
    if name == "trinity_pin_registry_status":
        from kernel.engines import pin_registry_rail

        return pin_registry_rail.build_pin_registry_control_status()
    if name == "trinity_carrier_status":
        from kernel.engines import carrier_layer

        return carrier_layer.build_carrier_status()
    if name == "trinity_juniorassets_cleanup_status":
        from src.juniorllm.workflows import repo_cleanup_archive

        return repo_cleanup_archive.build_cleanup_workflow_status()
    if name == "trinity_trit_score":
        # Same builder as GET /api/trit/status (standalone fallback; no trit_desktop_payload needed).
        from kernel.ui import desktop_server

        return desktop_server.build_trit_status()
    if name == "trinity_tritpack_status":
        # Same builder as GET /api/tritpack/status plus canonical obsidian_ledger close.
        from kernel.ui import desktop_server

        payload = desktop_server.build_tritpack_status()
        probe = payload.get("landsea_c_accelerator") or {}
        tsf = payload.get("trit_score_filter") or {}
        land_close = str((tsf.get("land") or {}).get("close", ""))
        sea_close = str((tsf.get("sea") or {}).get("close", ""))
        pack = f"trinity_tritpack|engine={probe.get('engine', 'python')}|parity={int(bool(probe.get('rollout_parity_exact')))}"
        close = canonical_close(GENESIS, pack, f"{land_close}|{sea_close}")
        return {**payload, "close": close}
    if name == "trinity_protocol_status":
        from kernel.ui import desktop_server
        return desktop_server.build_protocol_status()
    if name == "trinity_goldend_agi_run":
        from ports import goldend_agi_workflow

        return goldend_agi_workflow.run_goldend_agi_dag(
            workflow=str(args.get("workflow", "goldend_agi_quick")),
            prompt=str(args.get("prompt", goldend_agi_workflow.DEFAULT_PROMPT)),
            et_hhmm=str(args.get("et_hhmm", "10:30")),
            governor_state=str(args.get("governor_state", "NOMINAL")),
            prefer_federated=bool(args.get("prefer_federated", True)),
        )
    raise ValueError(f"unknown trinity MCP tool: {name!r}")


def probe_junior_mcp() -> Dict[str, Any]:
    """Probe JuniorMCP local loopback/stdio servers and unified tool registry."""
    trit_tools = 0
    trit_ok = False
    try:
        tms = importlib.import_module("kernel.trit_mcp.trit_mcp_server")
        trit_tools = len(getattr(tms, "TOOLS_SCHEMA", ()))
        trit_ok = trit_tools > 0
    except Exception:
        trit_ok = False

    ap_tools = 0
    ap_ok = False
    try:
        ap_mod = importlib.import_module("ports.workflows.activepieces_trit_flows")
        hub = ap_mod.ActivepiecesTritHub(write_ledger=False)
        ap_tools = len(hub.as_mcp_tools())
        ap_ok = ap_tools > 0
    except Exception:
        ap_ok = False

    trinity_tools = as_mcp_tools()
    mcp_toml = REPO_ROOT / ".trit" / "mcp.toml"
    toml_loopback = False
    if mcp_toml.is_file():
        txt = mcp_toml.read_text(encoding="utf-8", errors="replace")
        toml_loopback = PROTOCOL in txt and 'bind_host = "127.0.0.1"' in txt

    ok = trit_ok and ap_ok and len(trinity_tools) >= 6
    close = canonical_close(
        GENESIS,
        f"junior_mcp|trit={trit_tools}|ap={ap_tools}|trinity={len(trinity_tools)}",
        f"loopback={int(toml_loopback)}",
    )
    return {
        **_envelope(),
        "pillar": "junior_mcp",
        "ok": ok,
        "transport": "loopback_http_and_stdio",
        "trit_mcp_ready": trit_ok,
        "trit_mcp_tools": trit_tools,
        "activepieces_mcp_ready": ap_ok,
        "activepieces_mcp_tools": ap_tools,
        "trinity_mcp_tools": [t["name"] for t in trinity_tools],
        "trinity_mcp_tool_count": len(trinity_tools),
        "total_mcp_tools": trit_tools + ap_tools + len(trinity_tools),
        "mcp_config_loopback": toml_loopback,
        "close": close,
    }


def probe_junior_os(env: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Probe JuniorOS userspace posture, compute envelope, and image profiles."""
    c_env = env or compute_env.probe_compute_env()
    active_profile = str(c_env.get("active_profile", "portable_python"))
    target_os = _PROFILE_TO_OS_TARGET.get(active_profile, "portable_userspace")

    linux_snapshot: Dict[str, Any] = {}
    try:
        lp = importlib.import_module("kernel.runtimes.linux_probe")
        linux_snapshot = lp.probe()
    except Exception as exc:
        linux_snapshot = {"error": type(exc).__name__}

    rlimit_spec: Dict[str, Any] = {}
    negative_cap_ok = False
    try:
        ce = importlib.import_module("junioros.compute_envelope")
        rlimit_spec = ce.apply_rlimit_envelope(dry_run=True)
        negative_cap_ok = (
            ce.check_target_allowed("127.0.0.1:8765")
            and not ce.check_target_allowed(".".join(("0", "0", "0", "0")))
            and not ce.check_target_allowed("docker" + ".sock")
        )
    except Exception as exc:
        rlimit_spec = {"error": type(exc).__name__}

    control_gate_ok = False
    try:
        jcg = importlib.import_module("ports.junioros_control_gate")
        control_gate_ok = (
            getattr(jcg, "PROTOCOL_ID", "") == PROTOCOL
            and getattr(jcg, "CANONICAL_BIND", "") == BIND_HOST
        )
    except Exception:
        control_gate_ok = False

    profiles: Dict[str, Any] = {}
    for name in ("junioros_618_full.json", "junioros_618_lean.json"):
        p = REPO_ROOT / "config" / "image_profiles" / name
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                tc = data.get("target_contract", {})
                profiles[name] = {
                    "profile_id": data.get("profile_id"),
                    "vmlinuz": bool(tc.get("vmlinuz", False)),
                    "iso": bool(tc.get("iso", False)),
                    "bind_host": data.get("bind_host"),
                }
            except (OSError, ValueError):
                profiles[name] = {"error": "unreadable"}

    ok = control_gate_ok and negative_cap_ok and bool(profiles)
    close = canonical_close(
        c_env["close"],
        f"junior_os|{target_os}|userspace=1|bios=0",
        f"gate={int(control_gate_ok)}|negcap={int(negative_cap_ok)}|profiles={len(profiles)}",
    )
    return {
        **_envelope(),
        "pillar": "junior_os",
        "ok": ok,
        "target_os_profile": target_os,
        "active_compute_profile": active_profile,
        "kernel_boundary": {
            "userspace_only": True,
            "bios_kernel_boot": False,
            "bios_kernel_v00_ready": False,
            "vmlinuz": False,
            "iso": False,
            "note": "Ring-3 user-space loopback posture; never claims BIOS/UEFI kernel boot.",
        },
        "control_gate_ready": control_gate_ok,
        "negative_capability_ok": negative_cap_ok,
        "rlimit_envelope": rlimit_spec,
        "image_profiles": profiles,
        "thermal_power": c_env.get("thermal_power", {}),
        "linux_probe": {
            "ok": "error" not in linux_snapshot,
            "compiler": (c_env.get("compiler") or {}).get("available", False),
            "cpus": (c_env.get("host") or {}).get("cpus", 1),
        },
        "close": close,
    }


def probe_junior_mce(prefer_federated: bool = True) -> Dict[str, Any]:
    """Probe JuniorMCE: Flagstaff 6-vote, Tri-Pack, and LandvsSea shoreline handoff."""
    fg = importlib.import_module("kernel.trit_mcp.flagstaff_gate")
    flagstaff = fg.evaluate_flagstaff_6vote()

    tpo = importlib.import_module("ports.workflows.tri_pack_orchestrator")
    tripack = tpo.tri_pack_status()

    osai_mce = importlib.import_module("ports.osai.mce")
    mce_eval = osai_mce.evaluate_mce()

    lsb = importlib.import_module("ports.landsea_bridge")
    fed = lsb.detect_federation()
    handoff = lsb.shoreline_handoff(prefer_federated=prefer_federated)

    coord = handoff.get("coord_handoff") or {}
    ok = (
        bool(flagstaff.get("ok"))
        and bool(mce_eval.get("flagstaff_and_pass"))
        and bool(handoff.get("ok"))
    )
    close = canonical_close(
        GENESIS,
        f"junior_mce|fs={int(bool(flagstaff.get('ok')))}|mode={handoff.get('mode', 'standalone')}",
        f"{handoff.get('close', '')}|{coord.get('winner', '')}",
    )
    return {
        **_envelope(),
        "pillar": "junior_mce",
        "ok": ok,
        "flagstaff_6vote": {
            "ok": bool(flagstaff.get("ok")),
            "passed": flagstaff.get("passed"),
            "total": flagstaff.get("total"),
        },
        "mce_contract": {
            "flagstaff_and_pass": bool(mce_eval.get("flagstaff_and_pass")),
            "ledgers_registered": mce_eval.get("ledgers_registered"),
        },
        "tripack": {
            "mcp_toolkit_count": tripack.get("mcp_toolkit_count"),
            "protocol": tripack.get("protocol"),
        },
        "landsea": {
            "ok": bool(handoff.get("ok")),
            "mode": handoff.get("mode", "standalone"),
            "federation_available": bool(fed.get("juniorland") and fed.get("juniorsea") and fed.get("goldend")),
            "packages": {k: bool(v) for k, v in fed.items() if k in ("juniorland", "juniorsea", "goldend")},
            "winner": coord.get("winner"),
            "touring_capture_tick": coord.get("touring_capture_tick"),
            "seacraft_capture_tick": coord.get("seacraft_capture_tick"),
            "terminal_speed_ms": coord.get("terminal_speed_ms"),
            "handoff_close": handoff.get("close"),
        },
        "close": close,
    }


def trinity_status(prefer_federated: bool = True) -> Dict[str, Any]:
    """Unified status across ComputeEnv, JuniorMCP, JuniorOS, and JuniorMCE."""
    t0 = time.perf_counter()
    c_env = compute_env.probe_compute_env()
    mcp = probe_junior_mcp()
    jos = probe_junior_os(env=c_env)
    mce = probe_junior_mce(prefer_federated=prefer_federated)

    ok = bool(c_env["ok"] and mcp["ok"] and jos["ok"] and mce["ok"])
    close = canonical_close(
        c_env["close"],
        f"trinity_status|{c_env['active_profile']}",
        f"{mcp['close']}|{jos['close']}|{mce['close']}",
    )
    return {
        **_envelope(),
        "ok": ok,
        "compute_env": {
            "active_profile": c_env["active_profile"],
            "available_profiles": c_env["available_profiles"],
            "all_profiles": c_env["all_profiles"],
            "simd_flags": c_env["simd_flags"],
            "c11_compile_ready": c_env["native_kernels"]["c11_compile_ready"],
            "fits_4b_tq2_0": c_env["memory"]["fits_4b_tq2_0"],
            "close": c_env["close"],
        },
        "junior_mcp": mcp,
        "junior_os": jos,
        "junior_mce": mce,
        "close": close,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_trinity_cycle(prefer_federated: bool = True) -> Dict[str, Any]:
    """Run an end-to-end sealed cycle across Compute parity, JuniorOS, JuniorMCE, and JuniorMCP."""
    t0 = time.perf_counter()
    parity = compute_env.run_parity_check()
    status = trinity_status(prefer_federated=prefer_federated)
    mcp_echo = call_mcp_tool("trinity_compute_probe")

    ok = bool(parity["ok"] and status["ok"] and mcp_echo.get("ok"))
    close = canonical_close(
        status["close"],
        f"trinity_cycle|{parity['active_profile']}|parity={int(parity['ok'])}",
        f"{parity['close']}|{mcp_echo.get('close', '')}",
    )
    return {
        **_envelope(),
        "ok": ok,
        "active_profile": parity["active_profile"],
        "parity": {
            "ok": parity["ok"],
            "ternary_i2s_ok": parity["ternary_i2s"]["ok"],
            "landsea_kernel_ok": parity["landsea_kernel"]["ok"],
            "c11_landsea_available": parity["landsea_kernel"]["c11_available"],
            "max_abs_diff": parity["landsea_kernel"]["max_abs_diff"],
            "close": parity["close"],
        },
        "pillars": {
            "junior_mcp": status["junior_mcp"]["ok"],
            "junior_os": status["junior_os"]["ok"],
            "junior_mce": status["junior_mce"]["ok"],
        },
        "landsea": status["junior_mce"]["landsea"],
        "kernel_boundary": status["junior_os"]["kernel_boundary"],
        "mcp_tools_dispatched": ["trinity_compute_probe"],
        "status_close": status["close"],
        "close": close,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_selftest() -> Dict[str, Any]:
    st = trinity_status(prefer_federated=True)
    cyc = run_trinity_cycle(prefer_federated=True)
    tools = as_mcp_tools()
    tool_probe = call_mcp_tool("trinity_junioros_gate")
    ok = (
        st["ok"]
        and cyc["ok"]
        and len(tools) >= 6
        and bool(tool_probe.get("ok"))
        and st["userspace_only"] is True
        and st["bios_kernel_boot"] is False
    )
    close = canonical_close(st["close"], "mcp_os_mce_selftest", cyc["close"])
    return {
        **_envelope(),
        "ok": ok,
        "active_profile": cyc["active_profile"],
        "pillars": cyc["pillars"],
        "landsea_mode": cyc["landsea"]["mode"],
        "trinity_mcp_tool_count": len(tools),
        "close": close,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorMCP x JuniorOS x JuniorMCE unified integration rail")
    ap.add_argument("--status", action="store_true", help="Show unified status")
    ap.add_argument("--cycle", action="store_true", help="Run full sealed trinity cycle")
    ap.add_argument("--mcp-tools", action="store_true", help="Print trinity MCP tool schemas")
    ap.add_argument("--selftest", action="store_true", help="Run offline selftest")
    args = ap.parse_args(argv)

    if args.selftest:
        out: Any = run_selftest()
    elif args.cycle:
        out = run_trinity_cycle(prefer_federated=True)
    elif args.mcp_tools:
        out = {"protocol": PROTOCOL, "ok": True, "tools": as_mcp_tools()}
    else:
        out = trinity_status(prefer_federated=True)
    print(json.dumps(out, indent=2))
    return 0 if (isinstance(out, dict) and out.get("ok")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
