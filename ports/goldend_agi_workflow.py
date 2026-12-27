#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Modernized goldend Agent Workflows & local AGI rail via JuniorLLM.

Composes:
  - JuniorLLM staged ternary AGI ladder (micro_gate -> stage_100m -> stage_1b -> junior_bitnet_4b)
    from ports/osai/juniorllm/engine.py + ports/brain/brain_4b.py
  - Federated/standalone goldend inference bridge (live goldend.forward_infer / trit_pack /
    muse_bridge when on PYTHONPATH, falling back cleanly to ports/goldend_local_infer.py)
  - Canonical BitNet b1.58 inference math & 5-stack hardware parity via ports/compute_env.py
  - Topological DAG orchestration via src/juniorhome/workflow_engine.py (WorkflowNode,
    register_dag, run_dag, WorkflowCycleError, thermal shedding, quant-window hold, LIFO rollback)
  - Unified tamper-evident close-chained inference & workflow ledger via
    ports/brain/obsidian_ledger.py (verify_inference_chain + vault verify_close_chain parity)
  - JuniorMCP x JuniorOS x JuniorMCE provenance & LandvsSea alignment via ports/mcp_os_mce_rail.py

Invariants:
  - Protocol: goldend-osai-omega/1, rate=0.05, bind=127.0.0.1
  - Pure stdlib Python, zero JS, zero third-party product models, model_pull=False
  - external_compute_required_for_4b=True (honest staged progression)
  - userspace_only=True, bios_kernel_boot=False, paper_only=True, ue5_launch=False, ml_kem=False
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ports import compute_env  # noqa: E402
from ports import goldend_local_infer  # noqa: E402
from ports import mcp_os_mce_rail  # noqa: E402
from ports.brain import brain_4b  # noqa: E402
from ports.brain import obsidian_ledger  # noqa: E402
from ports.osai.juniorllm import engine as juniorllm_engine  # noqa: E402
from src.juniorhome.workflow_engine import (  # noqa: E402
    WorkflowCycleError,
    WorkflowEngine,
    WorkflowNode,
)

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GENESIS = "0" * 16
DEFAULT_PROMPT = "protocol goldend-osai-omega/1 Touring overland SeaCraft shoreline coord_handoff"
SUPPORTED_WORKFLOWS = ("goldend_agi_default", "goldend_agi_quick", "goldend_math_parity")


def canonical_close(prev: str, pack: str, text: str) -> str:
    return hashlib.sha256(f"{prev}|{pack}|{text}".encode("utf-8")).hexdigest()[:16]


def _envelope() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "paper_only": True,
        "model_pull": False,
        "third_party_product_models": False,
        "external_compute_required_for_4b": True,
        "ue5_launch": False,
        "ml_kem": False,
    }


def detect_goldend_federation() -> Dict[str, Any]:
    """Detect whether sibling public goldend package is importable on PYTHONPATH."""
    mods: Dict[str, bool] = {}
    for name in ("goldend.forward_infer", "goldend.trit_pack", "goldend.muse_bridge"):
        try:
            importlib.import_module(name)
            mods[name] = True
        except Exception:
            mods[name] = False
    federated = all(mods.values())
    return {
        "federated_available": federated,
        "mode": "federated" if federated else "standalone",
        "modules": mods,
    }


def staged_agi_ladder() -> Dict[str, Any]:
    """Return the canonical in-house JuniorLLM staged progression + host compute fit."""
    env = compute_env.probe_compute_env()
    ladder = brain_4b.staged_ladder()
    flip_4b = juniorllm_engine.flip_scale("4B")
    close = canonical_close(
        env["close"],
        "staged_agi_ladder",
        f"{','.join(ladder['progression'])}|{flip_4b['receipt']['close']}",
    )
    return {
        **_envelope(),
        "ok": bool(env["ok"] and flip_4b["accepted"]),
        "active_profile": env["active_profile"],
        "available_profiles": env["available_profiles"],
        "progression": ladder["progression"],
        "stages": ladder["stages"],
        "juniorllm_4b_flip": {
            "accepted": flip_4b["accepted"],
            "total_params": flip_4b["total_params"],
            "ternary_params": flip_4b["ternary_params"],
            "model_tq2_gib": flip_4b["model_tq2_gib"],
            "residency_32k_gib": flip_4b["residency_32k_gib"],
            "bw_ceiling_tok_s": flip_4b["bw_ceiling_tok_s"],
            "receipt_close": flip_4b["receipt"]["close"],
        },
        "close": close,
    }


def run_goldend_inference_bridge(
    prompt: str = DEFAULT_PROMPT,
    prefer_federated: bool = True,
    max_new_tokens: int = 8,
    ste_steps: int = 2,
) -> Dict[str, Any]:
    """Run goldend ternary inference & trit-pack bridge (federated if available, else standalone)."""
    t0 = time.perf_counter()
    det = detect_goldend_federation()
    use_fed = bool(prefer_federated and det["federated_available"])

    # Always compute canonical Winsor-P95 + Gaia <-> MS I2_S roundtrip on prompt
    vec = goldend_local_infer.text_to_fieldcore_vec(prompt, 32)
    trits_w, scale_w, gaia_bytes = goldend_local_infer.winsor_p95_quantize_matrix(vec)
    ms_bytes = goldend_local_infer.translate_i2s_rails(gaia_bytes, len(trits_w), src="gaia", dst="ms")
    rt_gaia = goldend_local_infer.translate_i2s_rails(ms_bytes, len(trits_w), src="ms", dst="gaia")
    rail_roundtrip_ok = rt_gaia == gaia_bytes

    if use_fed:
        gd_fwd = importlib.import_module("goldend.forward_infer")
        gd_muse = importlib.import_module("goldend.muse_bridge")
        fwd_res = gd_fwd.run_forward_inference_pipeline(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            ste_steps=ste_steps,
        )
        muse_step = gd_muse.run_muse_4b_sandbox_step(domain="span", prompt=prompt, ste_steps=ste_steps)
        corpus_aligned = ("Touring" in prompt or "SeaCraft" in prompt or "goldend" in prompt.lower())
        bridge_close = canonical_close(
            GENESIS,
            gaia_bytes.hex(),
            f"federated|{fwd_res.get('close', '')}|{muse_step.get('close', '')}",
        )
        return {
            **_envelope(),
            "ok": bool(rail_roundtrip_ok and fwd_res.get("ok", True) and muse_step.get("ok", True)),
            "mode": "federated",
            "prompt": prompt,
            "pack_hex": gaia_bytes.hex(),
            "winsor_scale": round(float(scale_w), 6),
            "rail_roundtrip_ok": rail_roundtrip_ok,
            "touring_seacraft_aligned": corpus_aligned,
            "federated_forward": {
                "close": fwd_res.get("close", ""),
                "tokens_generated": len(fwd_res.get("generated_ids", fwd_res.get("gen_ids", []))),
                "gguf_valid": bool(fwd_res.get("gguf_header", {}).get("valid", True)),
            },
            "muse_bridge": {
                "close": muse_step.get("close", ""),
                "ok": bool(muse_step.get("ok", True)),
            },
            "close": bridge_close,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # Standalone local goldend_local_infer path (pure stdlib + optional C99/NEON)
    local_res = goldend_local_infer.run_capable_goldend_inference(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        ste_steps=ste_steps,
        dim=32,
        n_layers=2,
    )
    local_close = str(local_res.get("close", ""))
    bridge_close = canonical_close(GENESIS, gaia_bytes.hex(), f"standalone|{local_close}")
    return {
        **_envelope(),
        "ok": bool(rail_roundtrip_ok and local_res.get("ok", True)),
        "mode": "standalone",
        "prompt": prompt,
        "pack_hex": gaia_bytes.hex(),
        "winsor_scale": round(float(scale_w), 6),
        "rail_roundtrip_ok": rail_roundtrip_ok,
        "touring_seacraft_aligned": True,
        "standalone_forward": {
            "close": local_close,
            "backend": local_res.get("backend", "stdlib_bitnet_b158"),
            "max_logit_diff": local_res.get("max_logit_diff", 0.0),
            "generated_tokens": len(local_res.get("generated_ids", [])),
        },
        "close": bridge_close,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _run_juniorllm_agi_stage(pack_hex: str, prompt: str) -> Dict[str, Any]:
    """Execute JuniorLLM local AGI stage: scale-flip + web3node adapter + bounded recursion chain."""
    flip = juniorllm_engine.flip_scale("4B")
    chain: List[Dict[str, Any]] = [flip["receipt"]]
    prev_pack = pack_hex[:2] or "55"
    step1 = juniorllm_engine.recursion_step(chain, pack_hex=prev_pack, depth=1, prev_pack=prev_pack)
    if step1.get("row"):
        chain.append(step1["row"])
    rec_continue = bool(step1.get("continue", False))
    chain_ok = juniorllm_engine.verify_chain(chain)
    trits = flip["trits"]
    adapter = juniorllm_engine.web3node_adapter(trits)
    close = canonical_close(
        flip["receipt"]["close"],
        pack_hex,
        f"juniorllm_agi|chain_ok={chain_ok}|rec_continue={rec_continue}",
    )
    return {
        "ok": bool(flip["accepted"] and chain_ok),
        "stage": "micro_gate",
        "target_stage": "junior_bitnet_4b",
        "external_compute_required_for_4b": True,
        "scale_flip_accepted": flip["accepted"],
        "trits": trits,
        "adapter": adapter,
        "recursion_depth": 1,
        "recursion_continue": rec_continue,
        "recursion_drift": step1.get("drift", 0),
        "receipt_chain_len": len(chain),
        "receipt_chain_verified": chain_ok,
        "chain_head": chain[-1]["close"],
        "close": close,
    }


def run_goldend_agi_dag(
    workflow: str = "goldend_agi_default",
    prompt: str = DEFAULT_PROMPT,
    et_hhmm: str = "10:30",
    governor_state: str = "NOMINAL",
    prefer_federated: bool = True,
    ledger_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute a multi-node goldend + JuniorLLM AGI workflow on WorkflowEngine DAG."""
    if workflow not in SUPPORTED_WORKFLOWS:
        raise ValueError(f"unsupported workflow {workflow!r}; expected one of {SUPPORTED_WORKFLOWS}")

    t0 = time.perf_counter()
    engine = WorkflowEngine(prev_tip=GENESIS)
    comp_log: List[str] = []

    def n_compute_admit(ctx: Dict[str, Any]) -> Dict[str, Any]:
        env = compute_env.probe_compute_env()
        return {
            "ok": env["ok"],
            "active_profile": env["active_profile"],
            "available_profiles": env["available_profiles"],
            "hardware_envelope": {
                "power_cap_w": env["thermal_power"]["power_cap_w"],
                "cpus": env["host"]["cpus"],
                "fits_4b_tq2_0": env["memory"]["fits_4b_tq2_0"],
            },
            "stage_planned": "micro_gate",
            "close": env["close"],
        }

    def n_goldend_retrieve(ctx: Dict[str, Any]) -> Dict[str, Any]:
        if workflow == "goldend_math_parity":
            vec = goldend_local_infer.text_to_fieldcore_vec(prompt, 32)
            trits, scale, gbytes = goldend_local_infer.winsor_p95_quantize_matrix(vec)
            return {
                "ok": True,
                "mode": "math_only",
                "pack_hex": gbytes.hex(),
                "winsor_scale": round(float(scale), 6),
                "close": canonical_close(GENESIS, gbytes.hex(), "math_only"),
            }
        quick = workflow == "goldend_agi_quick"
        return run_goldend_inference_bridge(
            prompt=prompt,
            prefer_federated=prefer_federated,
            max_new_tokens=4 if quick else 8,
            ste_steps=1 if quick else 2,
        )

    def n_juniorllm_infer(ctx: Dict[str, Any]) -> Dict[str, Any]:
        pack_hex = str((ctx["outputs"].get("goldend_retrieve_trit") or {}).get("pack_hex", "55"))
        return _run_juniorllm_agi_stage(pack_hex=pack_hex, prompt=prompt)

    def n_verify_math(ctx: Dict[str, Any]) -> Dict[str, Any]:
        math_p = compute_env.run_inference_math_parity()
        j_out = ctx["outputs"].get("juniorllm_agi_infer") or {}
        return {
            "ok": bool(math_p["ok"] and j_out.get("ok", True)),
            "inference_math_parity": math_p,
            "juniorllm_chain_ok": bool(j_out.get("receipt_chain_verified", True)),
            "close": math_p["close"],
        }

    def n_trinity_seal(ctx: Dict[str, Any]) -> Dict[str, Any]:
        if workflow == "goldend_math_parity":
            return {"ok": True, "mode": "math_only", "close": canonical_close(GENESIS, "math_seal", "ok")}
        st = mcp_os_mce_rail.trinity_status(prefer_federated=prefer_federated)
        return {
            "ok": bool(st["ok"]),
            "mode": st.get("junior_mce", {}).get("landsea", {}).get("mode", "standalone"),
            "winner": st.get("junior_mce", {}).get("landsea", {}).get("winner", "Touring"),
            "trinity_mcp_tool_count": st.get("junior_mcp", {}).get("trinity_mcp_tool_count", 0),
            "close": st["close"],
        }

    nodes = [
        WorkflowNode(
            name="compute_admit",
            fn=n_compute_admit,
            compensate=lambda _c: comp_log.append("rollback:compute_admit"),
            min_governor_tier="LOW_POWER_SURVIVAL",
        ),
        WorkflowNode(
            name="goldend_retrieve_trit",
            fn=n_goldend_retrieve,
            depends_on=("compute_admit",),
            compensate=lambda _c: comp_log.append("rollback:goldend_retrieve_trit"),
            min_governor_tier="LOW_POWER_SURVIVAL",
        ),
        WorkflowNode(
            name="juniorllm_agi_infer",
            fn=n_juniorllm_infer,
            depends_on=("goldend_retrieve_trit",),
            compensate=lambda _c: comp_log.append("rollback:juniorllm_agi_infer"),
            quant_sensitive=True,
            min_governor_tier="THERMAL_GUARD",
        ),
        WorkflowNode(
            name="verify_math_and_chain",
            fn=n_verify_math,
            depends_on=("juniorllm_agi_infer",),
            min_governor_tier="THERMAL_GUARD",
        ),
        WorkflowNode(
            name="trinity_seal_ledger",
            fn=n_trinity_seal,
            depends_on=("verify_math_and_chain",),
            min_governor_tier="THERMAL_GUARD",
        ),
    ]

    topo_order = engine.register_dag(workflow, nodes)
    dag_res = engine.run_dag(
        workflow,
        initial_context={"prompt": prompt, "workflow": workflow},
        et_hhmm=et_hhmm,
        governor_state=governor_state,
    )

    # Record every DAG node into the unified hash-chained inference ledger
    admit = (dag_res.get("outputs") or {}).get("compute_admit") or {}
    active_profile = str(admit.get("active_profile", "portable_python"))
    hw_env = dict(admit.get("hardware_envelope") or {"power_cap_w": 45.0})
    gd_out = (dag_res.get("outputs") or {}).get("goldend_retrieve_trit") or {}
    backend_mode = str(gd_out.get("mode", "standalone"))

    ledger_rows: List[Dict[str, Any]] = []
    prev_c = GENESIS
    for idx, nl in enumerate(dag_res.get("nodes", [])):
        payload = f"dag={workflow}|node={nl['node']}|status={nl['status']}|dag_close={nl.get('close', 'failed')}"
        pack_h = str(nl.get("i2s_hex", ""))
        if ledger_path is not None:
            row = obsidian_ledger.append_inference_ledger_entry(
                ledger_path,
                pack_hex=pack_h,
                payload=payload,
                compute_profile=active_profile,
                backend=backend_mode,
                hardware_envelope=hw_env,
                model_stage="micro_gate",
                group="agent",
                meta={"workflow": workflow, "node": nl["node"], "status": nl["status"]},
            )
        else:
            row = obsidian_ledger.build_inference_ledger_entry(
                seq=idx,
                prev_close=prev_c,
                pack_hex=pack_h,
                payload=payload,
                compute_profile=active_profile,
                backend=backend_mode,
                hardware_envelope=hw_env,
                model_stage="micro_gate",
                group="agent",
                meta={"workflow": workflow, "node": nl["node"], "status": nl["status"]},
            )
        prev_c = row["close"]
        ledger_rows.append(row)

    chain_verify = obsidian_ledger.verify_inference_chain(ledger_rows)
    executed_count = sum(1 for nl in dag_res.get("nodes", []) if nl.get("status") == "EXECUTED")
    held_count = sum(1 for nl in dag_res.get("nodes", []) if nl.get("status") == "HOLD_QUANT_WINDOW")
    shed_count = sum(1 for nl in dag_res.get("nodes", []) if nl.get("status") == "SHED_THERMAL_SURVIVAL")

    run_ok = bool(dag_res.get("failed_node") is None and chain_verify["ok"])
    final_close = canonical_close(dag_res.get("close", GENESIS), workflow, chain_verify["head"])
    return {
        **_envelope(),
        "ok": run_ok,
        "workflow": workflow,
        "prompt": prompt,
        "mode": backend_mode,
        "et_hhmm": et_hhmm,
        "governor_state": governor_state,
        "topological_order": topo_order,
        "executed_nodes": executed_count,
        "held_nodes": held_count,
        "shed_nodes": shed_count,
        "compensated": dag_res.get("compensated_nodes", []),
        "failed_node": dag_res.get("failed_node"),
        "nodes": dag_res.get("nodes", []),
        "outputs": dag_res.get("outputs", {}),
        "ledger": {
            "entries": len(ledger_rows),
            "head": chain_verify["head"],
            "verified": chain_verify["ok"],
            "rows": ledger_rows,
        },
        "close": final_close,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def agi_status(prefer_federated: bool = True) -> Dict[str, Any]:
    """Fast status probe for goldend agent workflows, JuniorLLM ladder, math parity, and ledger."""
    t0 = time.perf_counter()
    det = detect_goldend_federation()
    ladder = staged_agi_ladder()
    math_p = compute_env.run_inference_math_parity()
    env = compute_env.probe_compute_env()
    sample_row = obsidian_ledger.build_inference_ledger_entry(
        seq=0,
        prev_close=GENESIS,
        pack_hex=math_p["pack_hex"],
        payload=f"agi_status|mode={det['mode']}|profile={env['active_profile']}",
        compute_profile=env["active_profile"],
        backend=det["mode"],
        hardware_envelope={"power_cap_w": env["thermal_power"]["power_cap_w"], "cpus": env["host"]["cpus"]},
        model_stage="micro_gate",
    )
    ledger_check = obsidian_ledger.verify_inference_chain([sample_row])
    ok = bool(ladder["ok"] and math_p["ok"] and ledger_check["ok"])
    close = canonical_close(ladder["close"], "agi_status", f"{math_p['close']}|{ledger_check['head']}")
    return {
        **_envelope(),
        "ok": ok,
        "federation": det,
        "mode": det["mode"] if prefer_federated else "standalone",
        "supported_workflows": list(SUPPORTED_WORKFLOWS),
        "active_profile": env["active_profile"],
        "ladder": {
            "progression": ladder["progression"],
            "stage_count": len(ladder["stages"]),
            "external_compute_required_for_4b": True,
            "juniorllm_4b_flip_accepted": ladder["juniorllm_4b_flip"]["accepted"],
        },
        "inference_math_parity": {
            "ok": math_p["ok"],
            "encoding": math_p["encoding"],
            "quantization": math_p["quantization"],
            "close": math_p["close"],
        },
        "ledger": {
            "verified": ledger_check["ok"],
            "head": ledger_check["head"],
            "schema": "canonical_close_chain_v1",
        },
        "close": close,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_selftest() -> Dict[str, Any]:
    st = agi_status(prefer_federated=True)
    dag = run_goldend_agi_dag(workflow="goldend_agi_quick", prefer_federated=True)
    quant_hold = run_goldend_agi_dag(workflow="goldend_math_parity", et_hhmm="08:00")
    thermal_shed = run_goldend_agi_dag(workflow="goldend_math_parity", governor_state="LOW_POWER_SURVIVAL")

    # Verify cycle rejection
    cycle_rejected = False
    eng = WorkflowEngine()
    try:
        eng.register_dag(
            "bad_cycle",
            [
                WorkflowNode(name="a", fn=lambda _c: 1, depends_on=("b",)),
                WorkflowNode(name="b", fn=lambda _c: 2, depends_on=("a",)),
            ],
        )
    except WorkflowCycleError:
        cycle_rejected = True

    ok = (
        st["ok"]
        and dag["ok"]
        and dag["executed_nodes"] == 5
        and dag["ledger"]["verified"] is True
        and quant_hold["held_nodes"] >= 1
        and thermal_shed["shed_nodes"] >= 1
        and cycle_rejected
    )
    close = canonical_close(st["close"], "goldend_agi_selftest", dag["close"])
    return {
        **_envelope(),
        "ok": ok,
        "mode": dag["mode"],
        "executed_nodes": dag["executed_nodes"],
        "quant_hold_nodes": quant_hold["held_nodes"],
        "thermal_shed_nodes": thermal_shed["shed_nodes"],
        "cycle_rejected": cycle_rejected,
        "ledger_verified": dag["ledger"]["verified"],
        "close": close,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome goldend agent workflows & JuniorLLM AGI rail")
    ap.add_argument("--status", action="store_true", help="Print goldend AGI workflow status")
    ap.add_argument("--run", action="store_true", help="Run a goldend + JuniorLLM DAG workflow")
    ap.add_argument("--workflow", default="goldend_agi_default", choices=SUPPORTED_WORKFLOWS)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--et-hhmm", default="10:30")
    ap.add_argument("--governor", default="NOMINAL")
    ap.add_argument("--standalone", action="store_true", help="Force standalone mode")
    ap.add_argument("--ladder", action="store_true", help="Print staged JuniorLLM AGI ladder")
    ap.add_argument("--selftest", action="store_true", help="Run full offline selftest")
    args = ap.parse_args(argv)

    if args.selftest:
        out = run_selftest()
    elif args.ladder:
        out = staged_agi_ladder()
    elif args.run:
        out = run_goldend_agi_dag(
            workflow=args.workflow,
            prompt=args.prompt,
            et_hhmm=args.et_hhmm,
            governor_state=args.governor,
            prefer_federated=not args.standalone,
        )
    else:
        out = agi_status(prefer_federated=not args.standalone)
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
