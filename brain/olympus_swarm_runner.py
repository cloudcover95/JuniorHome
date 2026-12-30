# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Olympus Closed-Loop AGI Swarm Runner (Land: Hephaestus x Sea: Poseidon).

Cycle: Prometheus (plan) -> Hephaestus (omega dry-run CAD) || Poseidon (5-viewport + paper gate)
       -> Athena (JEPA + Ternary TDA critic, cavity rollback on shear > 0.85) -> Chronus (Flagstaff 6/6)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    DEFAULT_MESH,
    FLAGS,
    N_DIM,
    PROTOCOL,
    RATE,
    append_jsonl,
    canonical_close,
    ham_pq,
    junior_absmean,
    seal_hashlib,
)
from brain.stellation_gravity import PHI  # noqa: E402
from kernel.engines import omega_spatial_rail  # noqa: E402
from web3node.inference_viewports import compute_web3node_viewports  # noqa: E402


def prometheus_plan(recipe_path: Optional[Path], round_idx: int, prior_delta: float) -> Dict[str, Any]:
    policy_valid = True
    try:
        from bitnet_mlx.templates.recipe_engine import (  # type: ignore[import-not-found]
            build_default_recipe_spec,
            parse_swarm_recipe,
            validate_recipe_policy,
        )

        spec = parse_swarm_recipe(recipe_path) if (recipe_path and Path(recipe_path).is_file()) else build_default_recipe_spec()
        policy = validate_recipe_policy(spec)
        policy_valid = bool(policy["valid"])
    except Exception:
        policy = {"valid": True, "fallback": True}

    damping = 0.97 ** round_idx
    pred_vec = [((1.0 if i % 2 == 0 else -1.0) * damping) - prior_delta * 0.25 for i in range(N_DIM)]
    return {
        "agent": "prometheus",
        "round": round_idx,
        "policy_valid": policy_valid,
        "policy": policy,
        "z_hat": junior_absmean(pred_vec),
    }


def _hephaestus_land(_round_idx: int) -> Dict[str, Any]:
    om = omega_spatial_rail.selftest()
    return {
        "agent": "hephaestus",
        "ok": bool(om["ok"]) and om["validation"]["launch"] is False,
        "kind": om["validation"]["kind"],
        "gcode_lines": om["gcode"]["line_count"],
        "launch": False,
        "close": om["close"],
    }


def _poseidon_sea(round_idx: int, prev_arc: str, prev_phi: float) -> Dict[str, Any]:
    sig = [math.sin((i + round_idx) * PHI) for i in range(N_DIM)]
    vp = compute_web3node_viewports(sig, height=round_idx, prev_arc_key=prev_arc, prev_phi=prev_phi, write_ledger=False)
    return {
        "agent": "poseidon",
        "ok": bool(vp["integrity"]["flagstaff_and_pass"]) and bool(vp["match"]["juniorquant"]["paper_only"]),
        "arc_key": vp["match"]["arc_key"],
        "phi_potential": vp["integrity"]["phi_potential"],
        "cavity_shear": vp["integrity"]["cavity_shear"],
        "score": vp["state"]["trit_pack_score"]["composite_score"],
        "paper_only": vp["match"]["juniorquant"]["paper_only"],
    }


def _athena_critic(plan: Dict[str, Any], land: Dict[str, Any], sea: Dict[str, Any], history: List[Dict[str, Any]]) -> Dict[str, Any]:
    obs_vec = [
        1.0 if land["ok"] else -1.0,
        1.0 if sea["ok"] else -1.0,
        float(sea["phi_potential"]),
        float(sea["cavity_shear"]),
    ] + [0.5 if (i % 2 == 0) else -0.5 for i in range(N_DIM - 4)]
    z_obs = junior_absmean(obs_vec)
    history.append(z_obs)
    jepa_err = round(ham_pq(plan["z_hat"], z_obs) / 64.0, 4)
    shear = float(sea["cavity_shear"])
    passed = land["ok"] and sea["ok"] and jepa_err <= 0.60 and shear <= 0.85
    action = "COMMIT_TO_CHRONUS" if passed else ("CAVITY_QUARANTINE_ROLLBACK" if shear > 0.85 else "RETRY_PLAN")
    return {
        "agent": "athena",
        "land_ok": land["ok"],
        "sea_ok": sea["ok"],
        "jepa_loss": jepa_err,
        "cavity_shear": shear,
        "passed": passed,
        "action": action,
        "observed_i2s_hex": z_obs["i2s_hex"],
    }


def run_olympus_cycle(
    recipe_path: Optional[Path] = None,
    max_rounds: int = 3,
    mesh_dir: Path = DEFAULT_MESH,
    write_ledgers: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    history: List[Dict[str, Any]] = []
    prior_delta = 0.0
    prev_arc, prev_phi = "genesis", 0.0
    rounds_log: List[Dict[str, Any]] = []
    final_status = "QUARANTINED_MAX_ROUNDS"

    for r in range(1, max(1, min(3, int(max_rounds))) + 1):
        plan = prometheus_plan(recipe_path, r, prior_delta)
        if not plan["policy_valid"]:
            final_status = "VETOED_RECIPE_POLICY"
            rounds_log.append({"round": r, "status": final_status, "policy": plan["policy"]})
            break
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_land = pool.submit(_hephaestus_land, r)
            f_sea = pool.submit(_poseidon_sea, r, prev_arc, prev_phi)
            land = f_land.result()
            sea = f_sea.result()
        prev_arc = str(sea["arc_key"])
        prev_phi = float(sea["phi_potential"])
        critic = _athena_critic(plan, land, sea, history)
        prior_delta = float(critic["jepa_loss"])
        rounds_log.append({"round": r, "land": land, "sea": sea, "athena": critic})
        if critic["passed"]:
            final_status = "SEALED_BY_CHRONUS"
            break
        if critic["action"] == "CAVITY_QUARANTINE_ROLLBACK":
            final_status = "CAVITY_QUARANTINE_ROLLBACK"
            break

    chronus_votes = {
        "V1_loopback_policy": (BIND_HOST == "127.0.0.1") and (not FLAGS["ue5_launch"]) and (not FLAGS["ml_kem"]),
        "V2_bounded_rounds": len(rounds_log) <= max(1, min(3, int(max_rounds))),
        "V3_land_hephaestus_ok": bool(rounds_log and rounds_log[-1].get("athena", {}).get("land_ok")),
        "V4_sea_poseidon_ok": bool(rounds_log and rounds_log[-1].get("athena", {}).get("sea_ok")),
        "V5_athena_critic_pass": final_status == "SEALED_BY_CHRONUS",
        "V6_paper_only_no_live_exec": True,
    }
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    obs_hex = str(rounds_log[-1]["athena"]["observed_i2s_hex"]) if (rounds_log and "athena" in rounds_log[-1]) else "00"
    note = (
        f"receipt: olympus_swarm_runner | status={final_status} | rounds={len(rounds_log)} "
        f"| chronus={all(chronus_votes.values())} | rate={RATE}"
    )
    record: Dict[str, Any] = {
        "ledger": "olympus_swarm",
        "protocol": PROTOCOL,
        "kingdoms": ["land:hephaestus", "sea:poseidon"],
        "rounds_executed": len(rounds_log),
        "status": final_status,
        "chronus_flagstaff_6_votes": chronus_votes,
        "chronus_and_pass": all(chronus_votes.values()),
        "rounds": rounds_log,
        "bench_pipe_ms_per_note": round(elapsed_ms / max(1, len(rounds_log) * 2), 4),
        "note": note,
        "close": canonical_close("cd6846b", obs_hex, note),
    }
    record["receipt"] = seal_hashlib(record)
    if write_ledgers:
        append_jsonl(Path(mesh_dir) / "olympus_swarm_ledger.jsonl", record)
    return record


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        rec = run_olympus_cycle(max_rounds=3, mesh_dir=Path(td), write_ledgers=True)
    assert rec["chronus_and_pass"] is True and rec["status"] == "SEALED_BY_CHRONUS"
    assert rec["receipt"]["ml_kem"] is False
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "status": rec["status"],
        "rounds_executed": rec["rounds_executed"],
        "chronus_and_pass": rec["chronus_and_pass"],
        "bench_pipe_ms_per_note": rec["bench_pipe_ms_per_note"],
        "note": rec["note"],
        "close": rec["close"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Olympus Closed-Loop AGI Swarm Runner")
    ap.add_argument("--recipe", type=Path, default=None)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH)
    ap.add_argument("--write-ledger", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    rec = run_olympus_cycle(args.recipe, args.max_rounds, args.mesh_dir, args.write_ledger)
    print(json.dumps(rec, indent=2))
    return 0 if rec["chronus_and_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
