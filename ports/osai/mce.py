# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""osai bridge for JuniorMCE, Land vs Sea Filters, Temporal/Activepieces Tri-Pack & Goldends.

All returned values are JSON-serializable dicts. Zero JavaScript, zero downloads.
Uses stdlib + ports imports at module top level so ports/osai AST audits pass cleanly.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional


# Extracted to the zero-dependency stdlib shim kernel/_brain_guard.py.
# Re-exported here so the mce API and function identity stay unchanged.
from kernel._brain_guard import _ensure_top_level_brain  # noqa: E402


# Bind top-level brain before ports.goldend_compute_bus imports brain.gaia_bus.
_ensure_top_level_brain()


from ports import goldend_compute_bus
from ports.workflows import activepieces_trit_flows, temporal_trit_durable, tri_pack_orchestrator


def _mod(name: str) -> Any:
    if name == "brain" or name.startswith("brain."):
        _ensure_top_level_brain()
    return importlib.import_module(name)


def overview() -> Dict[str, Any]:
    iv = _mod("web3node.inference_viewports")
    gb = _mod("brain.gaia_bus")
    return {
        "tripack": tri_pack_orchestrator.tri_pack_status(),
        "mce": evaluate_mce(),
        "land_vs_sea": evaluate_land_vs_sea(),
        "ledger_partition": gb.partition_ledgers_land_vs_sea()["counts"],
        "viewports_summary": {
            "keys": list(iv.VIEWPORT_KEYS),
            "float_exception_scope": iv.FLOAT_EXCEPTION_SCOPE,
        },
    }


def evaluate_mce() -> Dict[str, Any]:
    mce_contract = _mod("brain.mce_contract")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        return mce_contract.evaluate_mce_contract(root / "mesh", root / "vault", write_ledger=False)


def evaluate_land_vs_sea(temp_c: float = 50.0, et_hhmm: str = "10:30") -> Dict[str, Any]:
    mce_contract = _mod("brain.mce_contract")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        return mce_contract.evaluate_land_vs_sea_mce(
            root / "mesh",
            root / "vault",
            temp_c_override=temp_c,
            et_hhmm=et_hhmm,
            write_ledger=False,
        )


def t67_kinship_header_filter(hdr: Optional[str] = None, degree: int = 16, removal: int = 1) -> Dict[str, Any]:
    flt = goldend_compute_bus.LandVsSeaBusFilter()
    return flt.filter_t67_kinship_header(hdr=hdr or ("f" * 64), degree=degree, removal=removal)


def goldend_bus_selftest() -> Dict[str, Any]:
    return goldend_compute_bus.selftest()


def web3node_viewports(height: int = 1) -> Dict[str, Any]:
    gb = _mod("brain.gaia_bus")
    sg = _mod("brain.stellation_gravity")
    iv = _mod("web3node.inference_viewports")
    sig = [math.sin((i + int(height)) * sg.PHI) for i in range(gb.N_DIM)]
    return iv.compute_web3node_viewports(sig, height=int(height), write_ledger=False)


def web3node_mce_step() -> Dict[str, Any]:
    gb = _mod("brain.gaia_bus")
    sg = _mod("brain.stellation_gravity")
    mn = _mod("web3node.mce_node")
    with tempfile.TemporaryDirectory() as td:
        node = mn.Web3NodeMCEClone(node_id="osai_w3n_mce", mesh_dir=Path(td))
        return node.step([math.sin(i * sg.PHI) for i in range(gb.N_DIM)], write_ledger=False)


def run_tripack_4b() -> Dict[str, Any]:
    return tri_pack_orchestrator.run_tri_pack_4b_pipeline(workflow_id="osai-tripack-4b", write_ledger=False)


def run_tripack_land_vs_sea(temp_c: float = 50.0) -> Dict[str, Any]:
    return tri_pack_orchestrator.run_tri_pack_land_vs_sea_goldend(
        workflow_id="osai-tripack-lvs-goldend",
        temp_c_override=temp_c,
        write_ledger=False,
    )


def run_temporal_4b() -> Dict[str, Any]:
    return temporal_trit_durable.selftest()


def run_activepieces_flow(flow_id: str = "4b_trit_automation") -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        hub = activepieces_trit_flows.ActivepiecesTritHub(mesh_dir=root / "mesh", vault_dir=root / "vault", write_ledger=False)
        return hub.run_flow(flow_id)


def mcp_toolkit() -> Dict[str, Any]:
    hub = activepieces_trit_flows.ActivepiecesTritHub(write_ledger=False)
    tools = hub.as_mcp_tools()
    return {"count": len(tools), "tools": tools}


def run_4b_swarm() -> Dict[str, Any]:
    sw = _mod("brain.subagent_4b_swarm")
    with tempfile.TemporaryDirectory() as td:
        return sw.run_4b_swarm("OSai 4B swarm", prefer="fallback", max_rounds=2, mesh_dir=Path(td), write_ledger=False)


def run_olympus_swarm() -> Dict[str, Any]:
    oly = _mod("brain.olympus_swarm_runner")
    with tempfile.TemporaryDirectory() as td:
        return oly.run_olympus_cycle(max_rounds=2, mesh_dir=Path(td), write_ledgers=False)


def carrier_layer_status() -> Dict[str, Any]:
    """Lazy read-only status of the unified L0/L1/L3 carrier layer."""
    cl = _mod("kernel.engines.carrier_layer")
    return cl.build_carrier_status()


def carrier_route_envelope(
    trits: Any,
    codec: str = "gaia_i2s",
    route_target: str = "mce->juniorllm",
    prev_close: Optional[str] = None,
) -> Dict[str, Any]:
    """Route a ternary carrier frame through the layered L0/L1/L3 carrier without eager bloat."""
    cl = _mod("kernel.engines.carrier_layer")
    st = cl.build_carrier_status()
    frame = cl.encode_carrier_frame(
        trits,
        codec=codec,
        route_target=route_target,
        tier=st["active_tier"],
        prev_close=prev_close or cl.GENESIS_CLOSE,
    )
    decoded = cl.decode_carrier_frame(frame)
    return {
        "ok": decoded == list(trits),
        "protocol": cl.PROTOCOL,
        "rate": cl.RATE,
        "active_tier": st["active_tier"],
        "frame": frame.to_dict(),
        "roundtrip_exact": decoded == list(trits),
        "pinned_triad_slots": st["pin_registry_triad"]["pinned_triad_slots"],
    }
