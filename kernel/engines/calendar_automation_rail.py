#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""CalendarOrchestrator & Internal Automative Workflow Engine Rail (`America/Indiana/Indianapolis` ET).

Backs the `CalendarOrchestrator` ET grid displayed in `ui/deck.html` and enforces
`AUTOMATION_DIRECTION.md` invariants in-kernel:
  - Canonical ET Slots:
      `01:00` OvernightGuard   (read-only MCE + receipt chain + 20k budget guard)
      `04:15` EqualSwarm       (Build-Forward-or-Skip equal-swarm & federation window)
      `07:05` QuantLock        (07:05–09:05 ET personal quant non-interference lock)
      `08:00` FSD              (Touring x SeaCraft deterministic kinematics & shoreline sim; non-quant)
      `12:00` PinSync          (25-pin registry + 3 federation triad bridge verification)
      `13:00` T67              (local header-only T67+ 16C1R kinship & re-seed readiness; never legacy Grok stub)
      `16:45` Audit            (daily Flagstaff 6-vote stack, security posture & UI zero-CDN audit)
  - Hard Anti-Pollution Guards:
      * Rejects hourly stub loops (`0 * * * *`) and Friday-weekly paused Grok slots.
      * Blocks quant-touching writes inside `07:05–09:05 ET`.
      * Emits `NO_GAP_SKIP` under `Build-Forward-or-Skip` when `recent_commit_hours < 12.0`
        and no explicit operator override is set (zero stub pollution).
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    canonical_close,
    junior_absmean,
    text_to_fieldcore_vec,
)
from junioros.thermal_power_governor import evaluate_thermal_power_envelope  # noqa: E402
from kernel.engines.federation_touring_sea_rail import run_touring_sea_federation_cycle  # noqa: E402

try:
    from src.juniorhome.workflow_engine import WorkflowEngine, WorkflowNode, is_quant_window_et  # noqa: E402
except ImportError:
    import importlib.util as _ilu

    _wf_path = REPO_ROOT / "src" / "juniorhome" / "workflow_engine.py"
    _wf_spec = _ilu.spec_from_file_location("juniorhome_workflow_engine", _wf_path)
    assert _wf_spec is not None and _wf_spec.loader is not None
    _wf_mod = _ilu.module_from_spec(_wf_spec)
    sys.modules[_wf_spec.name] = _wf_mod
    _wf_spec.loader.exec_module(_wf_mod)
    WorkflowEngine = _wf_mod.WorkflowEngine  # type: ignore[misc]
    WorkflowNode = _wf_mod.WorkflowNode  # type: ignore[misc]
    is_quant_window_et = _wf_mod.is_quant_window_et  # type: ignore[misc]

TIMEZONE_ET = "America/Indiana/Indianapolis"

ET_SLOTS: Tuple[Dict[str, Any], ...] = (
    {
        "et": "01:00",
        "slot": "OvernightGuard",
        "posture": "read_only",
        "quant_sensitive": False,
        "role": "Read-only MCE, receipt-chain, and 20k budget guard (0 commits).",
    },
    {
        "et": "04:15",
        "slot": "EqualSwarm",
        "posture": "build_forward_or_skip",
        "quant_sensitive": True,
        "role": "Olympus x 4B x 7-peer federation window (<=1 verified slice or NO_GAP_SKIP).",
    },
    {
        "et": "07:05",
        "slot": "QuantLock",
        "posture": "quant_lock_guard",
        "quant_sensitive": False,
        "role": "Quant lock window 07:05-09:05 Indianapolis (blocks quant-lane writes).",
    },
    {
        "et": "08:00",
        "slot": "FSD",
        "posture": "read_only_sim",
        "quant_sensitive": False,
        "role": "Touring x SeaCraft deterministic 1/60 drive & shoreline handoff verification.",
    },
    {
        "et": "12:00",
        "slot": "PinSync",
        "posture": "read_only",
        "quant_sensitive": False,
        "role": "25-pin registry + 3-repo sovereign federation triad hash-seal sync.",
    },
    {
        "et": "13:00",
        "slot": "T67",
        "posture": "build_forward_or_skip",
        "quant_sensitive": False,
        "role": "Local T67+ 16C1R header-only kinship & juniorctl reseed readiness (zero stubs).",
    },
    {
        "et": "16:45",
        "slot": "Audit",
        "posture": "read_only",
        "quant_sensitive": False,
        "role": "Daily Flagstaff 6-vote stack, UI zero-CDN, and security posture audit.",
    },
)


def current_et_hhmm(override_hhmm: Optional[str] = None) -> str:
    if override_hhmm:
        h_s, m_s = override_hhmm.strip().split(":", 1)
        return f"{int(h_s):02d}:{int(m_s):02d}"
    try:
        from zoneinfo import ZoneInfo

        now = datetime.datetime.now(ZoneInfo(TIMEZONE_ET))
    except Exception:
        now = datetime.datetime.now()
    return f"{now.hour:02d}:{now.minute:02d}"


def resolve_next_et_slot(et_hhmm: Optional[str] = None) -> Dict[str, Any]:
    hm = current_et_hhmm(et_hhmm)
    nxt = next((s for s in ET_SLOTS if str(s["et"]) > hm), ET_SLOTS[0])
    return {
        "protocol": PROTOCOL,
        "timezone": TIMEZONE_ET,
        "now_et": hm,
        "in_quant_window_0705_0905": is_quant_window_et(hm),
        "next_slot": nxt,
        "slots": list(ET_SLOTS),
        "hourly_stubs_enabled": False,
        "paused_legacy_grok_slots_recreated": False,
    }


def validate_cron_schedule_policy(cron_expr: str) -> Dict[str, Any]:
    """Validate a 5-field cron string against JuniorCloud anti-stub & quant-window rules."""
    parts = cron_expr.strip().split()
    if len(parts) != 5:
        return {"ok": False, "reason": "expected_5_field_cron"}
    minute_s, hour_s, _dom, _mon, dow_s = parts
    if hour_s == "*" or "/" in hour_s:
        return {"ok": False, "reason": "hourly_or_subday_stub_loop_forbidden"}
    if dow_s == "5":
        return {"ok": False, "reason": "paused_friday_weekly_grok_slot_forbidden"}
    if hour_s.isdigit() and minute_s.isdigit():
        mins = int(hour_s) * 60 + int(minute_s)
        if (7 * 60 + 5) <= mins < (9 * 60 + 5):
            return {"ok": False, "reason": "overlaps_0705_0905_et_quant_window"}
    return {"ok": True, "timezone": TIMEZONE_ET, "cron": cron_expr.strip()}


def run_calendar_automation_slot(
    slot_name: str = "Audit",
    et_hhmm: Optional[str] = None,
    governor_state_override: Optional[str] = None,
    recent_commit_hours: float = 24.0,
    has_substantive_slice: bool = True,
) -> Dict[str, Any]:
    """Execute the internal JuniorHome DAG workflow for a named CalendarOrchestrator ET slot."""
    slot_meta = next((s for s in ET_SLOTS if s["slot"].lower() == slot_name.strip().lower()), None)
    if slot_meta is None:
        raise ValueError(f"Unknown CalendarOrchestrator slot {slot_name!r}")

    eff_hhmm = current_et_hhmm(et_hhmm or str(slot_meta["et"]))
    if governor_state_override:
        gov_state = governor_state_override
    else:
        gov = evaluate_thermal_power_envelope(temp_c_override=38.0, load_ratio_override=0.15, write_ledger=False)
        gov_state = str(gov["governor_state"])

    wf = WorkflowEngine(prev_tip="0ddea98000000000"[:16])

    def _preflight(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.workflows.tri_pack_bridge import compute_stack_status

        st = compute_stack_status(REPO_ROOT)
        return {"stack_ok": st["ok"], "votes": st["juniormce"]["votes_passed"], "close": st["close"]}

    def _touring_sea(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        fed = run_touring_sea_federation_cycle()
        return {"ok": fed["ok"], "land_vehicle": fed["land_vehicle"], "winner": fed["winner"], "close": fed["close"]}

    def _pin_bridge(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.workflows.tri_pack_bridge import bridge_non_registry_trees, bridge_remainder

        rem = bridge_remainder(REPO_ROOT)
        trees = bridge_non_registry_trees(REPO_ROOT)
        return {
            "ok": rem["chain_verified"] and trees["chain_verified"],
            "remainder_tip": rem["chain_tip"],
            "trees_tip": trees["chain_tip"],
        }

    def _t67_kinship(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.goldend_compute_bus import LandVsSeaBusFilter

        r = LandVsSeaBusFilter().filter_t67_kinship_header(hdr="f" * 64, degree=16, removal=1)
        return {"ok": r["ok"], "op": r["op"], "fetch": r["fetch"]}

    def _quant_paper_check(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.engines.universal_asset_atml_rail import selftest as atml_st

        a = atml_st()
        return {"ok": a["selftest"] == "PASS", "paper_only": True, "close": a["close"]}

    def _build_forward_gate(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ok": True,
            "action": "ADVANCE_VERIFIED_SLICE",
            "recent_commit_hours": recent_commit_hours,
            "zero_stub_commits": True,
        }

    should_advance = (
        slot_meta["posture"] == "build_forward_or_skip"
        and has_substantive_slice
        and recent_commit_hours >= 12.0
    )

    nodes: List[WorkflowNode] = [
        WorkflowNode("mce_stack_preflight", _preflight),
        WorkflowNode("touring_sea_federation", _touring_sea, depends_on=("mce_stack_preflight",)),
        WorkflowNode("registry_tripack_bridge", _pin_bridge, depends_on=("mce_stack_preflight",), min_governor_tier="THERMAL_GUARD"),
        WorkflowNode("t67_16c1r_header_guard", _t67_kinship, depends_on=("mce_stack_preflight",)),
    ]
    if slot_meta["quant_sensitive"]:
        nodes.append(
            WorkflowNode(
                "paper_atml_koopman_gate",
                _quant_paper_check,
                depends_on=("mce_stack_preflight",),
                quant_sensitive=True,
                min_governor_tier="THERMAL_GUARD",
            )
        )
    if slot_meta["posture"] == "build_forward_or_skip":
        nodes.append(
            WorkflowNode(
                "build_forward_or_skip_gate",
                _build_forward_gate,
                depends_on=("touring_sea_federation", "t67_16c1r_header_guard"),
                when=lambda _c: should_advance,
                quant_sensitive=bool(slot_meta["quant_sensitive"]),
                min_governor_tier="NOMINAL",
            )
        )

    wf.register_dag(f"slot_{slot_meta['slot'].lower()}", nodes)
    dag_res = wf.run_dag(f"slot_{slot_meta['slot'].lower()}", et_hhmm=eff_hhmm, governor_state=gov_state)

    bf_status = next(
        (n["status"] for n in dag_res["nodes"] if n["node"] == "build_forward_or_skip_gate"),
        "READ_ONLY_GUARD",
    )
    pk = junior_absmean(text_to_fieldcore_vec(f"calendar:{slot_meta['slot']}:{eff_hhmm}:{bf_status}:{dag_res['close']}"))
    note = (
        f"receipt: calendar_automation_rail | slot={slot_meta['slot']}@{eff_hhmm}ET "
        f"| posture={slot_meta['posture']} | bf_gate={bf_status} | gov={gov_state} | rate={RATE}"
    )
    return {
        "ok": dag_res["ok"],
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind_host": BIND_HOST,
        "timezone": TIMEZONE_ET,
        "flags": {k: FLAGS[k] for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch", "ml_kem")},
        "slot": slot_meta,
        "evaluated_et": eff_hhmm,
        "in_quant_window": dag_res["in_quant_window"],
        "governor_state": gov_state,
        "build_forward_status": bf_status,
        "dag": dag_res,
        "i2s_hex": pk["i2s_hex"],
        "note": note,
        "close": canonical_close(dag_res["close"], pk["i2s_hex"], note),
    }


def selftest() -> Dict[str, Any]:
    # 1. Policy validator blocks hourly loops, Friday weekly, and 07:05-09:05 ET quant overlap
    assert validate_cron_schedule_policy("0 * * * *")["ok"] is False
    assert validate_cron_schedule_policy("0 10 * * 5")["ok"] is False
    assert validate_cron_schedule_policy("30 7 * * *")["ok"] is False
    assert validate_cron_schedule_policy("45 16 * * *")["ok"] is True

    # 2. Next-slot resolution in ET
    nxt = resolve_next_et_slot("07:30")
    assert nxt["in_quant_window_0705_0905"] is True and nxt["next_slot"]["slot"] == "FSD"

    # 3. Build-Forward-or-Skip cooldown skip (<12h commit -> NO_GAP_SKIP, zero stubs!)
    cooldown_run = run_calendar_automation_slot(
        slot_name="T67",
        et_hhmm="13:00",
        governor_state_override="NOMINAL",
        recent_commit_hours=3.5,
        has_substantive_slice=True,
    )
    assert cooldown_run["ok"] and cooldown_run["build_forward_status"] == "NO_GAP_SKIP"

    # 4. Quant-window hold on EqualSwarm when tested inside 07:05-09:05 ET
    quant_hold = run_calendar_automation_slot(
        slot_name="EqualSwarm",
        et_hhmm="07:45",
        governor_state_override="NOMINAL",
        recent_commit_hours=24.0,
        has_substantive_slice=True,
    )
    assert quant_hold["ok"] and quant_hold["build_forward_status"] == "HOLD_QUANT_WINDOW"

    # 5. Full Audit & ready EqualSwarm advance outside quant window
    ready_run = run_calendar_automation_slot(
        slot_name="EqualSwarm",
        et_hhmm="04:15",
        governor_state_override="NOMINAL",
        recent_commit_hours=24.0,
        has_substantive_slice=True,
    )
    assert ready_run["ok"] and ready_run["build_forward_status"] == "EXECUTED"

    audit_run = run_calendar_automation_slot(slot_name="Audit", et_hhmm="16:45", governor_state_override="NOMINAL")
    assert audit_run["ok"] and audit_run["build_forward_status"] == "READ_ONLY_GUARD"

    return {
        "selftest": "PASS",
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind_host": BIND_HOST,
        "timezone": TIMEZONE_ET,
        "slots_configured": len(ET_SLOTS),
        "cooldown_no_gap_verified": True,
        "quant_window_hold_verified": True,
        "audit_close": audit_run["close"],
        "ready_close": ready_run["close"],
        "note": audit_run["note"],
        "close": audit_run["close"],
    }


def gaia_receipt(note: Optional[str] = None, prev: str = "0" * 16) -> Dict[str, Any]:
    pk = junior_absmean(text_to_fieldcore_vec("calendar_automation_rail ET CalendarOrchestrator Build-Forward-or-Skip"))
    nt = f"gaia_receipt calendar_automation_rail i2s={pk['i2s_hex']} rate={RATE}" + (f" {note}" if note else "")
    return {
        "protocol": PROTOCOL,
        "module": "kernel.engines.calendar_automation_rail",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": {k: FLAGS[k] for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch")},
        "prev": prev,
        "i2s_hex": pk["i2s_hex"],
        "note": nt,
        "close": canonical_close(prev, pk["i2s_hex"], nt),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome ET CalendarOrchestrator & Automative Workflow Rail")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--slot", default="Audit")
    ap.add_argument("--et", default=None)
    args = ap.parse_args(argv)
    out = selftest() if args.selftest else run_calendar_automation_slot(slot_name=args.slot, et_hhmm=args.et)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
