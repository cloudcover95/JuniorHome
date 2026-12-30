# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Activepieces (MIT) Zapier-Style Trigger-Action Automation & MCP Toolkit Hub.

8 Local Pieces (zero cloud SaaS keys, 127.0.0.1 only):
  piece:junior-mce             (evaluate_mce, governor_check, web3node_mce_step)
  piece:trit-pack              (winsor_pack, pack_4b_manifest, ham_pq_drift)
  piece:temporal-durable       (start_workflow, signal_workflow, query_workflow)
  piece:subagent-swarm         (run_4b_swarm, run_olympus_swarm)
  piece:calc-fastpath          (calc_chore)
  piece:obsidian-vault         (write_close_note, fetch_search, memsys_store)
  piece:goldend-bus            (filter_land_sea_frame, goldend_sim_step, t67_kinship_hdr, evaluate_land_vs_sea_mce)
  piece:touring-sea-federation (touring_sea_cycle, calendar_et_slot, envelope_worker_check, doctor_readiness)

4 Trigger Types: webhook_loopback | schedule_et | ledger_event | mcp_tool_call
Enforces America/Indiana/Indianapolis 07:05-09:05 ET quant-window non-interference lock.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    DEFAULT_MESH,
    DEFAULT_VAULT,
    N_DIM,
    PROTOCOL,
    RATE,
    append_jsonl,
    canonical_close,
    ham_pq,
    junior_absmean,
    seal_hashlib,
    text_to_fieldcore_vec,
)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
ACTIVEPIECES_PORT = 8080
TRIGGER_TYPES = ("webhook_loopback", "schedule_et", "ledger_event", "mcp_tool_call")

QUANT_WINDOW_START_MIN = 7 * 60 + 5   # 07:05 ET
QUANT_WINDOW_END_MIN = 9 * 60 + 5     # 09:05 ET


def probe_activepieces_loopback(host: str = BIND_HOST, port: int = ACTIVEPIECES_PORT) -> Dict[str, Any]:
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"chronus_veto: Activepieces probe must use loopback host, got {host}")
    reachable = False
    try:
        with socket.create_connection((host, port), timeout=0.25):
            reachable = True
    except OSError:
        reachable = False
    return {
        "protocol": PROTOCOL,
        "service": "activepieces_mit",
        "license": "MIT",
        "host": host,
        "port": port,
        "reachable": reachable,
        "mode": "external_activepieces_server" if reachable else "embedded_local_pieces_trit",
    }


def is_in_quant_window_et(hhmm: Optional[str] = None) -> bool:
    """Return True if supplied (or current ET) HH:MM falls inside 07:05-09:05 ET quant lock."""
    if hhmm is not None:
        parts = hhmm.strip().split(":")
        if len(parts) != 2 or not all(p.isdigit() and len(p) == 2 for p in parts):
            raise ValueError(f"invalid hhmm (want HH:MM): {hhmm!r}")
        hh, mm = int(parts[0]), int(parts[1])
        if hh > 23 or mm > 59:
            raise ValueError(f"invalid hhmm (want HH:MM): {hhmm!r}")
        mins = hh * 60 + mm
    else:
        try:
            from zoneinfo import ZoneInfo

            now = datetime.datetime.now(ZoneInfo("America/Indiana/Indianapolis"))
        except Exception:
            now = datetime.datetime.now()
        mins = now.hour * 60 + now.minute
    return QUANT_WINDOW_START_MIN <= mins <= QUANT_WINDOW_END_MIN


class ActivepiecesTritHub:
    """Local Activepieces-compatible trigger-action flow runner + MCP Toolkit exporter."""

    def __init__(self, mesh_dir: Optional[Path] = None, vault_dir: Optional[Path] = None, write_ledger: bool = False) -> None:
        self.mesh_dir = Path(mesh_dir) if mesh_dir is not None else DEFAULT_MESH
        self.vault_dir = Path(vault_dir) if vault_dir is not None else DEFAULT_VAULT
        self.write_ledger = write_ledger
        self.pieces: Dict[str, Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = {}
        self.flows: Dict[str, Dict[str, Any]] = {}
        self._register_builtin_pieces()
        self._register_builtin_flows()

    def _register_builtin_pieces(self) -> None:
        # 1. piece:junior-mce
        def _mce_eval(p: Dict[str, Any]) -> Dict[str, Any]:
            from brain.mce_contract import evaluate_mce_contract

            r = evaluate_mce_contract(self.mesh_dir, self.vault_dir, write_ledger=False)
            return {"ok": r["flagstaff_and_pass"], "pillars": {k: v["ok"] for k, v in r["pillars"].items()}, "close": r["close"]}

        def _gov_check(p: Dict[str, Any]) -> Dict[str, Any]:
            from junioros.thermal_power_governor import ingest_bms_to_governor

            frame = str(p.get("vedirect_frame") or "V\t51400\nI\t-1250\nSOC\t840\nP\t64\nT\t29\n")
            r = ingest_bms_to_governor(frame, write_ledger=False)
            return {"ok": True, "governor_state": r["governor"]["governor_state"], "soc_pct": r["bms"]["soc_pct"]}

        def _w3n_step(p: Dict[str, Any]) -> Dict[str, Any]:
            from brain.stellation_gravity import PHI
            from web3node.mce_node import Web3NodeMCEClone

            node = Web3NodeMCEClone(node_id=str(p.get("node_id", "ap_w3n")), mesh_dir=self.mesh_dir)
            r = node.step([math.sin(i * PHI) for i in range(N_DIM)], write_ledger=False)
            return {"ok": bool(r["ok"]), "arc_key": r["arc_key"][:16], "i2s_hex": r["i2s_hex"]}

        self.pieces["piece:junior-mce"] = {
            "evaluate_mce": _mce_eval,
            "governor_check": _gov_check,
            "web3node_mce_step": _w3n_step,
        }

        # 2. piece:trit-pack
        def _winsor_pack(p: Dict[str, Any]) -> Dict[str, Any]:
            vals = p.get("values")
            if isinstance(vals, list) and vals:
                pk = junior_absmean([float(x) for x in vals])
            else:
                pk = junior_absmean(text_to_fieldcore_vec(str(p.get("text", "activepieces trit"))))
            return {"ok": True, "i2s_hex": pk["i2s_hex"], "energy": pk["energy"], "n": pk["n"]}

        def _pack_4b(p: Dict[str, Any]) -> Dict[str, Any]:
            from ports.workflows.temporal_trit_durable import pack_4b_slices

            return pack_4b_slices(seed=int(p.get("seed", 4)))

        def _ham_drift(p: Dict[str, Any]) -> Dict[str, Any]:
            a = junior_absmean(text_to_fieldcore_vec(str(p.get("a", "alpha"))))
            b = junior_absmean(text_to_fieldcore_vec(str(p.get("b", "alpha"))))
            return {"ok": True, "ham_pq": ham_pq(a, b)}

        self.pieces["piece:trit-pack"] = {
            "winsor_pack": _winsor_pack,
            "pack_4b_manifest": _pack_4b,
            "ham_pq_drift": _ham_drift,
        }

        # 3. piece:temporal-durable
        def _temp_start(p: Dict[str, Any]) -> Dict[str, Any]:
            from ports.workflows.temporal_trit_durable import (
                ActivitySpec,
                TemporalTritEngine,
                build_durable_autonomy_maintenance_steps,
                build_mce_land_vs_sea_goldend_steps,
                build_olympus_steps,
            )

            with tempfile.TemporaryDirectory() as td:
                db = Path(p["db_path"]) if p.get("db_path") else (Path(td) / "ap_temp.sqlite3")
                eng = TemporalTritEngine(db, mesh_dir=self.mesh_dir, write_ledger=False)
                try:
                    wf_id = str(p.get("workflow_id", "ap-temporal-001"))
                    wf_type = str(p.get("workflow_type", "ap_inline"))
                    if wf_type == "durable_olympus_land_sea":
                        steps = build_olympus_steps(self.mesh_dir)
                    elif wf_type == "durable_mce_land_vs_sea_goldend":
                        steps = build_mce_land_vs_sea_goldend_steps(self.mesh_dir, self.vault_dir, temp_c_override=50.0)
                    elif wf_type == "durable_autonomy_maintenance":
                        steps = build_durable_autonomy_maintenance_steps(self.mesh_dir, self.vault_dir)
                    else:
                        steps = [ActivitySpec("ap_step_pack", lambda _c: {"ok": True, "stage": "pack"})]
                    r = eng.execute_workflow(wf_id, wf_type, {"source": "activepieces"}, steps)
                    return {"ok": bool(r["ok"]), "workflow_id": wf_id, "tip_close": r["tip_close"]}
                finally:
                    eng.close_db()

        def _temp_signal(p: Dict[str, Any]) -> Dict[str, Any]:
            return {"ok": True, "signaled": str(p.get("workflow_id", "ap-temporal-001")), "signal": str(p.get("signal_name", "tick"))}

        def _temp_query(p: Dict[str, Any]) -> Dict[str, Any]:
            return {"ok": True, "queried": str(p.get("workflow_id", "ap-temporal-001")), "mode": "embedded_sqlite_wal_trit"}

        self.pieces["piece:temporal-durable"] = {
            "start_workflow": _temp_start,
            "signal_workflow": _temp_signal,
            "query_workflow": _temp_query,
        }

        # 4. piece:subagent-swarm
        def _run_4b_sw(p: Dict[str, Any]) -> Dict[str, Any]:
            from brain.subagent_4b_swarm import run_4b_swarm

            r = run_4b_swarm(str(p.get("prompt", "activepieces 4B flow")), prefer="fallback", max_rounds=2, mesh_dir=self.mesh_dir, write_ledger=False)
            return {"ok": bool(r["converged"]), "rounds": r["rounds_executed"], "close": r["close"]}

        def _run_oly(p: Dict[str, Any]) -> Dict[str, Any]:
            from brain.olympus_swarm_runner import run_olympus_cycle

            r = run_olympus_cycle(max_rounds=2, mesh_dir=self.mesh_dir, write_ledgers=False)
            return {"ok": bool(r["chronus_and_pass"]), "status": r["status"], "close": r["close"]}

        self.pieces["piece:subagent-swarm"] = {
            "run_4b_swarm": _run_4b_sw,
            "run_olympus_swarm": _run_oly,
        }

        # 5. piece:calc-fastpath
        def _calc_chore(p: Dict[str, Any]) -> Dict[str, Any]:
            from ports.agent import calc

            edits = p.get("edits")
            if isinstance(edits, dict) and edits:
                with tempfile.TemporaryDirectory() as td:
                    r = calc.execute_chore(Path(td) / "ap_calc.xlsx", edits)
            else:
                r = calc.selftest()
            return {"ok": bool(r["ok"]), "elapsed_ms": r["elapsed_ms"], "vision_tokens": 0, "close": r["close"]}

        self.pieces["piece:calc-fastpath"] = {"calc_chore": _calc_chore}

        # 6. piece:obsidian-vault
        def _obs_note(p: Dict[str, Any]) -> Dict[str, Any]:
            from ports.brain.obsidian_ledger import write_obsidian_note

            with tempfile.TemporaryDirectory() as td:
                vroot = self.vault_dir if p.get("persist") else Path(td)
                lpath = vroot / "brain_close_ledger.jsonl"
                r = write_obsidian_note(
                    vroot,
                    "activepieces",
                    str(p.get("slug", "flow_receipt")),
                    str(p.get("title", "Activepieces Flow Receipt")),
                    str(p.get("body", "ok")),
                    ledger_path=lpath,
                    pack_hex=str(p.get("pack_hex", "24")),
                )
                return {"ok": True, "close": r["entry"]["close"]}

        def _fetch_srch(p: Dict[str, Any]) -> Dict[str, Any]:
            from kernel.engines.fetch_adapter import selftest as fetch_st

            r = fetch_st()
            return {"ok": True, "top_hit": r["top_hit"]["doc_id"], "close": r["close"]}

        def _memsys_st(p: Dict[str, Any]) -> Dict[str, Any]:
            from ports.brain.memsys_palace import selftest as mem_st

            r = mem_st()
            return {"ok": True, "rooms": r["rooms"], "close": r["close"]}

        self.pieces["piece:obsidian-vault"] = {
            "write_close_note": _obs_note,
            "fetch_search": _fetch_srch,
            "memsys_store": _memsys_st,
        }

        # 7. piece:goldend-bus (Local Bus MCE Land vs Sea + T67 header filter + Goldend 60Hz sim)
        def _flt_lvs(p: Dict[str, Any]) -> Dict[str, Any]:
            from ports.goldend_compute_bus import LandVsSeaBusFilter

            flt = LandVsSeaBusFilter()
            return flt.filter_land_vs_sea_frame(dict(p))

        def _goldend_sim(p: Dict[str, Any]) -> Dict[str, Any]:
            from ports.goldend_compute_bus import GoldendSimKernel

            sim = GoldendSimKernel().rollout(ticks=int(p.get("ticks", 8)), elev=bool(p.get("elev", True)))
            return {
                "ok": bool(sim["ok"]),
                "tier": sim["tier"],
                "i2s_hex": sim["last_step"]["i2s_hex"],
                "scale_knockback": sim["last_step"]["scale_knockback"],
            }

        def _t67_hdr_act(p: Dict[str, Any]) -> Dict[str, Any]:
            from ports.goldend_compute_bus import LandVsSeaBusFilter

            flt = LandVsSeaBusFilter()
            hdr = str(p.get("hdr") or ("e" * 64))
            return flt.filter_t67_kinship_header(hdr=hdr, degree=int(p.get("degree", 16)), removal=int(p.get("removal", 1)))

        def _lvs_mce_act(p: Dict[str, Any]) -> Dict[str, Any]:
            from brain.mce_contract import evaluate_land_vs_sea_mce

            r = evaluate_land_vs_sea_mce(
                self.mesh_dir,
                self.vault_dir,
                temp_c_override=float(p["temp_c"]) if "temp_c" in p else 50.0,
                et_hhmm=str(p.get("et_hhmm", "10:30")),
                write_ledger=False,
            )
            return {"ok": bool(r["flagstaff_and_pass"]), "cross_ham_pq": r["cross_domain_ham_pq"], "close": r["close"]}

        self.pieces["piece:goldend-bus"] = {
            "filter_land_sea_frame": _flt_lvs,
            "goldend_sim_step": _goldend_sim,
            "t67_kinship_hdr": _t67_hdr_act,
            "evaluate_land_vs_sea_mce": _lvs_mce_act,
        }

        # 8. piece:touring-sea-federation (Touring x SeaCraft shoreline handoff + ET CalendarOrchestrator + Doctor)
        def _touring_sea_act(p: Dict[str, Any]) -> Dict[str, Any]:
            from kernel.engines.federation_touring_sea_rail import run_touring_sea_federation_cycle

            r = run_touring_sea_federation_cycle(max_ticks=int(p.get("ticks", 1200)))
            return {
                "ok": bool(r["ok"]),
                "land_vehicle": r["land_vehicle"],
                "sea_vehicle": r["sea_vehicle"],
                "winner": r["winner"],
                "coop_complete": r["coop_complete"],
                "close": r["close"],
            }

        def _calendar_slot_act(p: Dict[str, Any]) -> Dict[str, Any]:
            from kernel.engines.calendar_automation_rail import run_calendar_automation_slot

            r = run_calendar_automation_slot(
                slot_name=str(p.get("slot", "Audit")),
                et_hhmm=str(p["et_hhmm"]) if p.get("et_hhmm") else None,
                governor_state_override=str(p["governor_state"]) if p.get("governor_state") else "NOMINAL",
                recent_commit_hours=float(p.get("recent_commit_hours", 24.0)),
            )
            return {
                "ok": bool(r["ok"]),
                "slot": r["slot"]["slot"],
                "build_forward_status": r["build_forward_status"],
                "close": r["close"],
            }

        def _env_worker_act(p: Dict[str, Any]) -> Dict[str, Any]:
            from junioros.envelope_worker import run_isolated_compute_head

            r = run_isolated_compute_head(
                head_id=str(p.get("head_id", "i2sd_packer")),
                module_name="ports.trit_gates",
                callable_name="gaia_receipt",
                governor_state=str(p.get("governor_state", "NOMINAL")),
            )
            return {
                "ok": bool(r["ok"]),
                "admitted": bool(r.get("admitted")),
                "governor_state": r["governor_state"],
                "close": str((r.get("result") or {}).get("close", "")),
            }

        def _doctor_act(_p: Dict[str, Any]) -> Dict[str, Any]:
            from scripts.juniorhome_doctor import run_doctor

            r = run_doctor()
            return {
                "ok": bool(r["ok"]),
                "ui_html_count": r["ui_html_count"],
                "bundled_goldens": r["bundled_goldens"],
                "close": r["close"],
            }

        self.pieces["piece:touring-sea-federation"] = {
            "touring_sea_cycle": _touring_sea_act,
            "calendar_et_slot": _calendar_slot_act,
            "envelope_worker_check": _env_worker_act,
            "doctor_readiness": _doctor_act,
        }

        # 9. piece:pin-registry-envelope (25-module pin_registry + land_pin_envelope + sea_domain_envelope + trit_score_filter)
        def _pin_registry_status_act(_args: Dict[str, Any]) -> Dict[str, Any]:
            from kernel.ui import desktop_server

            st = desktop_server.build_trit_status()
            runtimes = {
                str(r.get("runtime")): int(r.get("module_count", 0))
                for r in (st.get("runtime_details") or [])
                if isinstance(r, dict)
            }
            return {
                "ok": bool(st.get("ok")) and sum(runtimes.values()) == 28 and st.get("sea_slot_present") is True,
                "module_count": sum(runtimes.values()),
                "runtimes": runtimes,
                "sea_slot_present": bool(st.get("sea_slot_present")),
                "read_only": True,
            }

        def _land_pin_envelope_act(_args: Dict[str, Any]) -> Dict[str, Any]:
            from kernel.engines import drive_adapter

            env = drive_adapter.land_pin_envelope_summary()
            return {
                "ok": bool(env.get("canonical_i2s_parity") and bool(env.get("trademark_hygiene_ok"))),
                "repo": env.get("repo"),
                "slot": env.get("slot"),
                "domain": env.get("domain"),
                "runtime": env.get("runtime"),
                "canonical_i2s_parity": bool(env.get("canonical_i2s_parity")),
                "sample_i2s_hex": env.get("sample_i2s_hex"),
                "trademark_hygiene_ok": bool(env.get("trademark_hygiene_ok")),
                "read_only": True,
            }

        def _sea_domain_envelope_act(_args: Dict[str, Any]) -> Dict[str, Any]:
            from kernel.bench import sea_domain_envelope

            env = sea_domain_envelope.execute()
            return {
                "ok": bool(env.get("ok") and env.get("registry_slot") is False),
                "domain": env.get("domain"),
                "registry_slot": env.get("registry_slot"),
                "layer_used": env.get("layer_used"),
                "close": env.get("close"),
                "ledger_close": env.get("ledger_close"),
                "read_only": True,
            }

        def _trit_score_filter_act(args: Dict[str, Any]) -> Dict[str, Any]:
            from kernel.bench import trit_score_filter

            domain = str(args.get("domain", "land"))
            res = trit_score_filter.execute(domain)
            return {
                "ok": bool(res.get("ok") and res.get("parity_vs_l0", {}).get("exact")),
                "domain": domain,
                "kept": res.get("kept"),
                "total": res.get("total"),
                "dropped": res.get("dropped"),
                "close": res.get("close"),
                "read_only": True,
            }

        def _tritpack_status_act(_args: Dict[str, Any]) -> Dict[str, Any]:
            from kernel.ui import desktop_server

            st = desktop_server.build_tritpack_status()
            probe = st.get("landsea_c_accelerator") or {}
            reg = st.get("pin_registry") or {}
            tsf = st.get("trit_score_filter") or {}
            return {
                "ok": bool(st.get("ok")),
                "read_only": True,
                "route": st.get("route"),
                "engine": probe.get("engine"),
                "parity_checked": bool(probe.get("parity_checked")),
                "rollout_parity_exact": bool(probe.get("rollout_parity_exact")),
                "max_dev": probe.get("max_dev"),
                "c_kernel_owner": st.get("c_kernel_owner"),
                "modules": reg.get("modules"),
                "sea_slot_present": reg.get("sea_slot_present"),
                "slot26_present": reg.get("slot26_present"),
                "land_close": (tsf.get("land") or {}).get("close"),
                "sea_close": (tsf.get("sea") or {}).get("close"),
            }

        self.pieces["piece:pin-registry-envelope"] = {
            "pin_registry_status": _pin_registry_status_act,
            "land_pin_envelope": _land_pin_envelope_act,
            "sea_domain_envelope": _sea_domain_envelope_act,
            "trit_score_filter": _trit_score_filter_act,
            "tritpack_status": _tritpack_status_act,
        }

    def _register_builtin_flows(self) -> None:
        self.flows = {
            "4b_trit_automation": {
                "description": "Pack 4B slices, verify JuniorMCE, execute Temporal step, and seal Obsidian receipt.",
                "trigger_type": "mcp_tool_call",
                "touches_quant": False,
                "steps": [
                    ("piece:trit-pack", "winsor_pack", {"text": "4b_trit_automation"}),
                    ("piece:junior-mce", "evaluate_mce", {}),
                    ("piece:temporal-durable", "start_workflow", {"workflow_id": "ap-4b-auto"}),
                    ("piece:obsidian-vault", "write_close_note", {"slug": "ap_4b_auto", "title": "Activepieces 4B Auto"}),
                ],
            },
            "bms_envelope_guard": {
                "description": "Check wired VE.Direct 48V BMS frame and enforce thermal/power governor envelope.",
                "trigger_type": "ledger_event",
                "touches_quant": False,
                "steps": [
                    ("piece:junior-mce", "governor_check", {}),
                    ("piece:trit-pack", "winsor_pack", {"text": "bms_envelope_guard"}),
                ],
            },
            "calc_vault_sync": {
                "description": "Execute sub-100ms Calc OOXML fast path (0 vision tokens) and log close-chained note.",
                "trigger_type": "webhook_loopback",
                "touches_quant": False,
                "steps": [
                    ("piece:calc-fastpath", "calc_chore", {}),
                    ("piece:obsidian-vault", "write_close_note", {"slug": "ap_calc_sync", "title": "Calc Vault Sync"}),
                ],
            },
            "quant_paper_tick": {
                "description": "Paper-only Web3Node stellation tick (guarded by 07:05-09:05 ET quant-window lock).",
                "trigger_type": "schedule_et",
                "touches_quant": True,
                "steps": [
                    ("piece:junior-mce", "web3node_mce_step", {"node_id": "ap_quant_paper"}),
                ],
            },
            "land_vs_sea_mce_goldend": {
                "description": "Filter T67 16C1R header, step Goldend 60Hz bus, arbitrate MCE Land vs Sea, and run Temporal durable seal.",
                "trigger_type": "ledger_event",
                "touches_quant": False,
                "steps": [
                    ("piece:goldend-bus", "t67_kinship_hdr", {"degree": 16, "removal": 1}),
                    ("piece:goldend-bus", "goldend_sim_step", {"ticks": 8, "elev": True}),
                    ("piece:goldend-bus", "evaluate_land_vs_sea_mce", {"temp_c": 50.0, "et_hhmm": "10:30"}),
                    (
                        "piece:temporal-durable",
                        "start_workflow",
                        {"workflow_id": "ap-lvs-goldend", "workflow_type": "durable_mce_land_vs_sea_goldend"},
                    ),
                ],
            },
            "touring_sea_shoreline_handoff": {
                "description": "Execute Touring x SeaCraft 1/60 shoreline handoff, Winsor-P95 pack, and Obsidian close note.",
                "trigger_type": "mcp_tool_call",
                "touches_quant": False,
                "steps": [
                    ("piece:touring-sea-federation", "touring_sea_cycle", {"ticks": 1200}),
                    ("piece:trit-pack", "winsor_pack", {"text": "touring_sea_shoreline_handoff"}),
                    (
                        "piece:obsidian-vault",
                        "write_close_note",
                        {"slug": "ap_touring_sea", "title": "Touring x SeaCraft Shoreline Handoff"},
                    ),
                ],
            },
            "calendar_et_autonomy_cycle": {
                "description": "Execute CalendarOrchestrator ET DAG slot, isolated envelope worker check, and offline Doctor readiness.",
                "trigger_type": "schedule_et",
                "touches_quant": False,
                "steps": [
                    ("piece:touring-sea-federation", "calendar_et_slot", {"slot": "Audit", "et_hhmm": "16:45"}),
                    ("piece:touring-sea-federation", "envelope_worker_check", {"head_id": "i2sd_packer", "governor_state": "NOMINAL"}),
                    ("piece:touring-sea-federation", "doctor_readiness", {}),
                ],
            },
            "pin_registry_land_sea_envelope": {
                "description": "Read-only 25-module pin_registry, JuniorDrive land_pin_envelope, sea_domain_envelope, and canonical Winsor-P95 trit_score_filter check.",
                "trigger_type": "mcp_tool_call",
                "touches_quant": False,
                "steps": [
                    ("piece:pin-registry-envelope", "pin_registry_status", {}),
                    ("piece:pin-registry-envelope", "land_pin_envelope", {}),
                    ("piece:pin-registry-envelope", "sea_domain_envelope", {}),
                    ("piece:pin-registry-envelope", "trit_score_filter", {"domain": "land"}),
                ],
            },
            "pin_registry_quant_guarded_score": {
                "description": "Quant-window guarded (07:05-09:05 ET) pin_registry + canonical Winsor-P95 trit_score_filter flow.",
                "trigger_type": "mcp_tool_call",
                "touches_quant": True,
                "steps": [
                    ("piece:pin-registry-envelope", "pin_registry_status", {}),
                    ("piece:pin-registry-envelope", "trit_score_filter", {"domain": "land"}),
                    ("piece:pin-registry-envelope", "trit_score_filter", {"domain": "sea"}),
                ],
            },
            "tritpack_parity_status": {
                "description": "Read-only Milestone 70 / Pack 70 Inference & TritPack Interconnect + LandvsSea C11 parity probe flow.",
                "trigger_type": "mcp_tool_call",
                "touches_quant": False,
                "steps": [
                    ("piece:pin-registry-envelope", "tritpack_status", {}),
                    ("piece:pin-registry-envelope", "pin_registry_status", {}),
                    ("piece:pin-registry-envelope", "trit_score_filter", {"domain": "land"}),
                ],
            },
        }

    def run_flow(
        self,
        flow_id: str,
        trigger_type: Optional[str] = None,
        trigger_payload: Optional[Dict[str, Any]] = None,
        et_hhmm: Optional[str] = None,
        prev_tip: str = "genesis",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if flow_id not in self.flows:
            return {"ok": False, "error": f"unknown_flow: {flow_id}"}
        flow = self.flows[flow_id]
        eff_trigger = trigger_type or str(flow["trigger_type"])
        if eff_trigger not in TRIGGER_TYPES:
            return {"ok": False, "error": f"unsupported_trigger: {eff_trigger}"}

        # Lock keys on touches_quant, not trigger type: any trigger
        # (mcp/webhook/ledger/schedule) must respect the quant window.
        if flow.get("touches_quant") and is_in_quant_window_et(et_hhmm):
            return {
                "ok": False,
                "protocol": PROTOCOL,
                "flow_id": flow_id,
                "trigger_type": eff_trigger,
                "blocked_reason": "quant_window_non_interference_0705_0905_et",
                "et_hhmm": et_hhmm,
            }

        prev_pk = junior_absmean(text_to_fieldcore_vec(f"trigger|{flow_id}|{eff_trigger}", N_DIM))
        cur_close = canonical_close(prev_tip, prev_pk["i2s_hex"], f"{flow_id}|{eff_trigger}")
        step_logs: List[Dict[str, Any]] = []
        override = trigger_payload or {}

        for piece_name, action_name, default_args in flow["steps"]:
            fn = self.pieces[piece_name][action_name]
            merged = dict(default_args)
            if isinstance(override.get(action_name), dict):
                merged.update(override[action_name])
            elif action_name == "governor_check" and "vedirect_frame" in override:
                merged["vedirect_frame"] = override["vedirect_frame"]
            out = fn(merged)
            pk = junior_absmean(text_to_fieldcore_vec(f"{piece_name}:{action_name}|{json.dumps(out, sort_keys=True)}", N_DIM))
            drift = ham_pq(prev_pk, pk)
            cur_close = canonical_close(cur_close, pk["i2s_hex"], f"{piece_name}:{action_name}")
            prev_pk = pk
            step_logs.append(
                {
                    "piece": piece_name,
                    "action": action_name,
                    "ok": bool(out.get("ok", True)),
                    "i2s_hex": pk["i2s_hex"],
                    "ham_pq_step_delta": drift,
                    "output": out,
                    "close": cur_close,
                }
            )
            if not out.get("ok", True):
                break

        ok = all(s["ok"] for s in step_logs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec: Dict[str, Any] = {
            "ledger": "activepieces_flows",
            "protocol": PROTOCOL,
            "flow_id": flow_id,
            "trigger_type": eff_trigger,
            "pieces_count": len(self.pieces),
            "steps_executed": len(step_logs),
            "ok": ok,
            "steps": step_logs,
            "close": cur_close,
            "bench_pipe_ms_per_note": round(elapsed_ms / max(1, len(step_logs)), 4),
        }
        rec["receipt"] = seal_hashlib(rec)
        if self.write_ledger:
            append_jsonl(self.mesh_dir / "activepieces_flows_ledger.jsonl", rec)
        return rec

    def as_mcp_tools(self) -> List[Dict[str, Any]]:
        """Export flows & core piece actions as MCP tools/list schemas."""
        tools: List[Dict[str, Any]] = []
        for fid, fspec in sorted(self.flows.items()):
            tools.append(
                {
                    "name": f"ap_flow_{fid}",
                    "description": f"Activepieces local flow ({fspec['trigger_type']}): {fspec['description']}",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "trigger_payload": {"type": "object"},
                            "et_hhmm": {"type": "string"},
                        },
                    },
                }
            )
        tools.append(
            {
                "name": "ap_piece_winsor_pack",
                "description": "Activepieces piece:trit-pack Winsor-P95 -> canonical I2_S hex.",
                "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
            }
        )
        tools.append(
            {
                "name": "ap_piece_goldend_sim_step",
                "description": "Activepieces piece:goldend-bus fixed-step FP_SHIFT=6 zero-multiply Goldend rollout.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"ticks": {"type": "integer"}, "elev": {"type": "boolean"}},
                },
            }
        )
        tools.append(
            {
                "name": "ap_piece_touring_sea_cycle",
                "description": "Activepieces piece:touring-sea-federation deterministic Touring x SeaCraft shoreline handoff.",
                "inputSchema": {"type": "object", "properties": {"ticks": {"type": "integer"}}},
            }
        )
        tools.append(
            {
                "name": "ap_piece_calendar_et_slot",
                "description": "Activepieces piece:touring-sea-federation CalendarOrchestrator ET DAG slot runner.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"slot": {"type": "string"}, "et_hhmm": {"type": "string"}},
                },
            }
        )
        tools.append(
            {
                "name": "ap_piece_pin_registry_envelope",
                "description": "Activepieces piece:pin-registry-envelope read-only 25-module pin_registry + land_pin + sea_domain + trit_score summary.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"domain": {"type": "string"}},
                },
            }
        )
        return tools

    def call_mcp_tool(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = arguments or {}
        if tool_name.startswith("ap_flow_"):
            fid = tool_name[len("ap_flow_"):]
            return self.run_flow(
                fid,
                trigger_type="mcp_tool_call" if fid != "quant_paper_tick" else "schedule_et",
                trigger_payload=args.get("trigger_payload"),
                et_hhmm=args.get("et_hhmm"),
            )
        if tool_name == "ap_piece_winsor_pack":
            return self.pieces["piece:trit-pack"]["winsor_pack"](args)
        if tool_name == "ap_piece_goldend_sim_step":
            return self.pieces["piece:goldend-bus"]["goldend_sim_step"](args)
        if tool_name == "ap_piece_touring_sea_cycle":
            return self.pieces["piece:touring-sea-federation"]["touring_sea_cycle"](args)
        if tool_name == "ap_piece_calendar_et_slot":
            return self.pieces["piece:touring-sea-federation"]["calendar_et_slot"](args)
        if tool_name == "ap_piece_pin_registry_envelope":
            return {
                "ok": True,
                "read_only": True,
                "pin_registry": self.pieces["piece:pin-registry-envelope"]["pin_registry_status"](args),
                "land_pin": self.pieces["piece:pin-registry-envelope"]["land_pin_envelope"](args),
                "sea_domain": self.pieces["piece:pin-registry-envelope"]["sea_domain_envelope"](args),
                "trit_score": self.pieces["piece:pin-registry-envelope"]["trit_score_filter"](args),
            }
        raise ValueError(f"Unknown Activepieces MCP tool: {tool_name}")


def selftest() -> Dict[str, Any]:
    probe = probe_activepieces_loopback()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        md = root / "mesh"
        vd = root / "vault"
        md.mkdir(parents=True)
        vd.mkdir(parents=True)
        hub = ActivepiecesTritHub(mesh_dir=md, vault_dir=vd, write_ledger=True)
        assert len(hub.pieces) == 9

        # 1. Non-quant flow runs even inside 07:30 ET window
        r_calc = hub.run_flow("calc_vault_sync", trigger_type="schedule_et", et_hhmm="07:30")
        assert r_calc["ok"] is True and len(r_calc["steps"]) == 2

        # 2. Quant flow blocked during 07:05-09:05 ET window, allowed outside
        r_q_blk = hub.run_flow("quant_paper_tick", trigger_type="schedule_et", et_hhmm="07:30")
        assert r_q_blk["ok"] is False and "quant_window" in r_q_blk["blocked_reason"]
        r_q_ok = hub.run_flow("quant_paper_tick", trigger_type="schedule_et", et_hhmm="10:15")
        assert r_q_ok["ok"] is True

        # 3. BMS low-voltage trigger -> LOW_POWER_SURVIVAL
        r_bms = hub.run_flow(
            "bms_envelope_guard",
            trigger_payload={"vedirect_frame": "V\t45200\nI\t-4500\nSOC\t150\nP\t203\nT\t34\n"},
        )
        assert r_bms["ok"] is True
        assert r_bms["steps"][0]["output"]["governor_state"] == "LOW_POWER_SURVIVAL"

        # 3b. Land vs Sea MCE Goldend flow (T67 16C1R header filter + Goldend sim + MCE + Temporal)
        r_lvs = hub.run_flow("land_vs_sea_mce_goldend", trigger_type="ledger_event")
        assert r_lvs["ok"] is True and len(r_lvs["steps"]) == 4

        # 3c. Touring x SeaCraft shoreline handoff + ET CalendarOrchestrator autonomy cycle
        r_ts = hub.run_flow("touring_sea_shoreline_handoff", trigger_type="mcp_tool_call")
        assert r_ts["ok"] is True and r_ts["steps"][0]["output"]["land_vehicle"] == "Touring"
        r_cal = hub.run_flow("calendar_et_autonomy_cycle", trigger_type="schedule_et", et_hhmm="16:45")
        assert r_cal["ok"] is True and len(r_cal["steps"]) == 3

        # 4. MCP Toolkit export & round-trip call
        tools = hub.as_mcp_tools()
        assert len(tools) >= 10
        mcp_out = hub.call_mcp_tool("ap_flow_calc_vault_sync", {})
        assert mcp_out["ok"] is True
        mcp_sim = hub.call_mcp_tool("ap_piece_goldend_sim_step", {"ticks": 4, "elev": True})
        assert mcp_sim["ok"] is True and mcp_sim["scale_knockback"] is False
        mcp_ts = hub.call_mcp_tool("ap_piece_touring_sea_cycle", {"ticks": 1200})
        assert mcp_ts["ok"] is True and mcp_ts["land_vehicle"] == "Touring" and mcp_ts["sea_vehicle"] == "SeaCraft"

    note = (
        f"receipt: activepieces_trit_flows selftest | pieces={len(hub.pieces)} | tools={len(tools)} "
        f"| land_vs_sea_goldend=true | quant_window_guard=true | bms_survival=true | rate={RATE}"
    )
    cl = canonical_close("cd6846b", r_calc["close"], note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "probe": probe,
        "pieces": sorted(hub.pieces.keys()),
        "mcp_tools_exported": len(tools),
        "quant_window_blocked_0730": True,
        "bms_low_voltage_survival": True,
        "note": note,
        "close": cl,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Activepieces (MIT) Local Pieces & MCP Toolkit Hub")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(argv)
    if args.probe:
        print(json.dumps(probe_activepieces_loopback(), indent=2))
        return 0
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
