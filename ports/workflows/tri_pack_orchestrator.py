# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Tri-Pack Orchestrator: JuniorMCE x Temporal (MIT) x Activepieces (MIT) over Trit-Pack.

Coordinates:
  1. Activepieces local trigger-action intake & MCP Toolkit schema export
  2. JuniorMCE (Mesh x Compute x Envelope) Flagstaff 6-vote contract gate
  3. Temporal durable SQLite WAL event-sourced execution & deterministic replay check
  4. Canonical T0/T1/T2 Trit-Pack (Winsor-P95 -> I2_S hex) + 4B brain budget status
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    DEFAULT_MESH,
    DEFAULT_VAULT,
    FLAGS,
    PROTOCOL,
    RATE,
    append_jsonl,
    canonical_close,
    seal_hashlib,
)
from brain.mce_contract import evaluate_land_vs_sea_mce, evaluate_mce_contract  # noqa: E402
from ports.workflows.activepieces_trit_flows import ActivepiecesTritHub, probe_activepieces_loopback  # noqa: E402
from ports.workflows.temporal_trit_durable import (  # noqa: E402
    TemporalTritEngine,
    build_4b_campaign_steps,
    build_durable_autonomy_maintenance_steps,
    build_mce_land_vs_sea_goldend_steps,
    build_olympus_steps,
    probe_temporal_loopback,
)


def tri_pack_status() -> Dict[str, Any]:
    """Return status of all three Tri-Pack microservices plus hard policy invariants."""
    hub = ActivepiecesTritHub(write_ledger=False)
    return {
        "protocol": PROTOCOL,
        "bind_host": BIND_HOST,
        "rate": RATE,
        "flags": dict(FLAGS),
        "juniormce": {"module": "brain.mce_contract", "pillars": ["mesh", "compute", "envelope"]},
        "temporal": probe_temporal_loopback(),
        "activepieces": probe_activepieces_loopback(),
        "mcp_toolkit_count": len(hub.as_mcp_tools()),
        "pieces": sorted(hub.pieces.keys()),
    }


def run_tri_pack_4b_pipeline(
    workflow_id: str = "tripack-4b-run",
    mesh_dir: Optional[Path] = None,
    vault_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    write_ledger: bool = False,
) -> Dict[str, Any]:
    """Execute one unified Tri-Pack 4B run across JuniorMCE, Activepieces, and Temporal."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        md = Path(mesh_dir) if mesh_dir is not None else (tmp / "gaia_mesh")
        vd = Path(vault_dir) if vault_dir is not None else (tmp / "vault")
        db = Path(db_path) if db_path is not None else (tmp / "temporal.sqlite3")
        md.mkdir(parents=True, exist_ok=True)
        vd.mkdir(parents=True, exist_ok=True)

        # 1. JuniorMCE preflight
        mce = evaluate_mce_contract(md, vd, write_ledger=write_ledger)

        # 2. Activepieces trigger-action flow (Calc fast path + vault sync + MCP export)
        hub = ActivepiecesTritHub(mesh_dir=md, vault_dir=vd, write_ledger=write_ledger)
        ap_res = hub.run_flow("calc_vault_sync", trigger_type="mcp_tool_call")

        # 3. Temporal durable execution + zero-drift replay verification
        eng = TemporalTritEngine(db, mesh_dir=md, write_ledger=write_ledger)
        try:
            try:
                from brain import subagent_4b_swarm  # noqa: F401
                from bitnet_mlx.core import trit_pack_4b  # noqa: F401

                steps = build_4b_campaign_steps(md, vd)
                wf_type = "durable_4b_trit_campaign"
            except Exception:
                steps = build_olympus_steps(md)
                wf_type = "durable_olympus_land_sea"

            t_run = eng.execute_workflow(workflow_id, wf_type, {"tripack": True}, steps)
            t_replay = eng.execute_workflow(workflow_id, wf_type, {"tripack": True}, steps)
        finally:
            eng.close_db()

        votes = {
            "V1_mce_flagstaff_pass": bool(mce["flagstaff_and_pass"]),
            "V2_activepieces_flow_ok": bool(ap_res["ok"]),
            "V3_temporal_run_ok": bool(t_run["ok"]),
            "V4_temporal_replay_zero_drift": t_replay["replay_ham_pq_drift"] == 0 and len(t_replay["executed_steps"]) == 0,
            "V5_loopback_and_zero_svd": (BIND_HOST == "127.0.0.1") and bool(FLAGS["svd_removed"]),
            "V6_flags_locked_ml_kem_false": (not FLAGS["ml_kem"]) and (not FLAGS["ue5_launch"]) and (not FLAGS["model_pull"]),
        }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        note = (
            f"receipt: tri_pack_orchestrator | wf={wf_type} | mce={mce['flagstaff_and_pass']} "
            f"| ap={ap_res['ok']} | replay_drift={t_replay['replay_ham_pq_drift']} | rate={RATE}"
        )
        out: Dict[str, Any] = {
            "ledger": "pipeline_runs",
            "protocol": PROTOCOL,
            "ok": all(votes.values()),
            "workflow_type": wf_type,
            "workflow_id": workflow_id,
            "juniormce": {"ok": mce["flagstaff_and_pass"], "close": mce["close"]},
            "activepieces": {"ok": ap_res["ok"], "close": ap_res["close"], "mcp_tools": len(hub.as_mcp_tools())},
            "temporal": {
                "ok": t_run["ok"],
                "executed_steps": len(t_run["executed_steps"]),
                "replayed_steps": len(t_replay["replayed_steps"]),
                "replay_ham_pq_drift": t_replay["replay_ham_pq_drift"],
                "tip_close": t_run["tip_close"],
            },
            "flagstaff_6_votes": votes,
            "flagstaff_and_pass": all(votes.values()),
            "elapsed_ms": round(elapsed_ms, 3),
            "note": note,
            "close": canonical_close(mce["close"], t_run["tip_close"], note),
        }
        out["receipt"] = seal_hashlib(out)
        if write_ledger:
            append_jsonl(md / "pipeline_runs_ledger.jsonl", out)
        return out


def run_tri_pack_land_vs_sea_goldend(
    workflow_id: str = "tripack-lvs-goldend",
    temp_c_override: float = 50.0,
    write_ledger: bool = False,
) -> Dict[str, Any]:
    """Execute unified Tri-Pack Land vs Sea Goldend cycle across MCE, Activepieces & Temporal."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        md = tmp / "gaia_mesh"
        vd = tmp / "vault"
        db = tmp / "temporal_lvs.sqlite3"
        md.mkdir(parents=True, exist_ok=True)
        vd.mkdir(parents=True, exist_ok=True)

        lvs = evaluate_land_vs_sea_mce(md, vd, temp_c_override=temp_c_override, et_hhmm="10:30", write_ledger=write_ledger)
        hub = ActivepiecesTritHub(mesh_dir=md, vault_dir=vd, write_ledger=write_ledger)
        ap = hub.run_flow("land_vs_sea_mce_goldend", trigger_type="ledger_event")

        eng = TemporalTritEngine(db, mesh_dir=md, write_ledger=write_ledger)
        try:
            steps = build_mce_land_vs_sea_goldend_steps(md, vd, temp_c_override=temp_c_override)
            tr1 = eng.execute_workflow(workflow_id, "durable_mce_land_vs_sea_goldend", {"lvs": True}, steps)
            tr2 = eng.execute_workflow(workflow_id, "durable_mce_land_vs_sea_goldend", {"lvs": True}, steps)
        finally:
            eng.close_db()

        ok = bool(lvs["flagstaff_and_pass"] and ap["ok"] and tr1["ok"] and tr2["replay_ham_pq_drift"] == 0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        note = (
            f"receipt: tri_pack_land_vs_sea_goldend | mce_lvs={lvs['flagstaff_and_pass']} "
            f"| ap={ap['ok']} | replay_drift={tr2['replay_ham_pq_drift']} | rate={RATE}"
        )
        return {
            "protocol": PROTOCOL,
            "ok": ok,
            "workflow_id": workflow_id,
            "partition": lvs["partition"],
            "cross_domain_ham_pq": lvs["cross_domain_ham_pq"],
            "activepieces_steps": len(ap["steps"]),
            "temporal_executed": len(tr1["executed_steps"]),
            "temporal_replayed": len(tr2["replayed_steps"]),
            "replay_ham_pq_drift": tr2["replay_ham_pq_drift"],
            "elapsed_ms": elapsed_ms,
            "note": note,
            "close": canonical_close(lvs["close"], tr1["tip_close"], note),
        }


def run_tri_pack_autonomy_maintenance(
    workflow_id: str = "tripack-autonomy-maint",
    mesh_dir: Optional[Path] = None,
    vault_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    write_ledger: bool = False,
) -> Dict[str, Any]:
    """Execute unified Tri-Pack autonomy maintenance (Touring x SeaCraft + ET Calendar + Goldend + Rotation)."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        md = Path(mesh_dir) if mesh_dir is not None else (tmp / "gaia_mesh")
        vd = Path(vault_dir) if vault_dir is not None else (tmp / "vault")
        db = Path(db_path) if db_path is not None else (tmp / "temporal_autonomy.sqlite3")
        md.mkdir(parents=True, exist_ok=True)
        vd.mkdir(parents=True, exist_ok=True)

        mce = evaluate_mce_contract(md, vd, write_ledger=write_ledger)
        hub = ActivepiecesTritHub(mesh_dir=md, vault_dir=vd, write_ledger=write_ledger)
        ap_ts = hub.run_flow("touring_sea_shoreline_handoff", trigger_type="mcp_tool_call")
        ap_cal = hub.run_flow("calendar_et_autonomy_cycle", trigger_type="schedule_et", et_hhmm="16:45")

        eng = TemporalTritEngine(db, mesh_dir=md, write_ledger=write_ledger)
        try:
            steps = build_durable_autonomy_maintenance_steps(md, vd)
            tr1 = eng.execute_workflow(workflow_id, "durable_autonomy_maintenance", {"autonomy": True}, steps)
            tr2 = eng.execute_workflow(workflow_id, "durable_autonomy_maintenance", {"autonomy": True}, steps)
        finally:
            eng.close_db()

        ok = bool(
            mce["flagstaff_and_pass"]
            and ap_ts["ok"]
            and ap_cal["ok"]
            and tr1["ok"]
            and tr2["replay_ham_pq_drift"] == 0
            and len(tr2["executed_steps"]) == 0
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        note = (
            f"receipt: tri_pack_autonomy_maintenance | mce={mce['flagstaff_and_pass']} "
            f"| touring_sea={ap_ts['ok']} | calendar={ap_cal['ok']} "
            f"| replay_drift={tr2['replay_ham_pq_drift']} | rate={RATE}"
        )
        return {
            "protocol": PROTOCOL,
            "ok": ok,
            "workflow_type": "durable_autonomy_maintenance",
            "workflow_id": workflow_id,
            "juniormce": {"ok": mce["flagstaff_and_pass"], "close": mce["close"]},
            "activepieces": {
                "ok": bool(ap_ts["ok"] and ap_cal["ok"]),
                "touring_sea_close": ap_ts["close"],
                "calendar_close": ap_cal["close"],
                "mcp_tools": len(hub.as_mcp_tools()),
            },
            "temporal": {
                "ok": tr1["ok"],
                "executed_steps": len(tr1["executed_steps"]),
                "replayed_steps": len(tr2["replayed_steps"]),
                "replay_ham_pq_drift": tr2["replay_ham_pq_drift"],
                "tip_close": tr1["tip_close"],
            },
            "elapsed_ms": elapsed_ms,
            "note": note,
            "close": canonical_close(mce["close"], tr1["tip_close"], note),
        }


def selftest() -> Dict[str, Any]:
    res = run_tri_pack_4b_pipeline(workflow_id="tripack-selftest", write_ledger=False)
    assert res["ok"] is True and res["flagstaff_and_pass"] is True
    assert res["temporal"]["replay_ham_pq_drift"] == 0
    lvs = run_tri_pack_land_vs_sea_goldend(workflow_id="tripack-lvs-selftest", write_ledger=False)
    assert lvs["ok"] is True and lvs["replay_ham_pq_drift"] == 0
    aut = run_tri_pack_autonomy_maintenance(workflow_id="tripack-autonomy-selftest", write_ledger=False)
    assert aut["ok"] is True and aut["temporal"]["replay_ham_pq_drift"] == 0
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "workflow_type": res["workflow_type"],
        "juniormce_ok": res["juniormce"]["ok"],
        "activepieces_ok": res["activepieces"]["ok"],
        "autonomy_maintenance_ok": aut["ok"],
        "mcp_tools": res["activepieces"]["mcp_tools"],
        "temporal_ok": res["temporal"]["ok"],
        "temporal_replay_drift": res["temporal"]["replay_ham_pq_drift"],
        "elapsed_ms": res["elapsed_ms"],
        "note": res["note"],
        "close": res["close"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorMCE x Temporal x Activepieces Tri-Pack Orchestrator")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--write-ledger", action="store_true")
    args = ap.parse_args(argv)
    if args.status:
        print(json.dumps(tri_pack_status(), indent=2))
        return 0
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    res = run_tri_pack_4b_pipeline(mesh_dir=DEFAULT_MESH, vault_dir=DEFAULT_VAULT, write_ledger=args.write_ledger)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
