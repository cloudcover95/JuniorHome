# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""osai bridge for JuniorMCE, Temporal/Activepieces Tri-Pack, Web3Node 5-Viewport & 4B Swarms.

All returned values are JSON-serializable dicts. Zero JavaScript, zero downloads.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Dict

from brain import mce_contract, olympus_swarm_runner, subagent_4b_swarm
from brain.gaia_bus import N_DIM
from brain.stellation_gravity import PHI
from ports.workflows import activepieces_trit_flows, temporal_trit_durable, tri_pack_orchestrator
from web3node import inference_viewports, mce_node


def overview() -> Dict[str, Any]:
    return {
        "tripack": tri_pack_orchestrator.tri_pack_status(),
        "mce": evaluate_mce(),
        "viewports_summary": {
            "keys": list(inference_viewports.VIEWPORT_KEYS),
            "float_exception_scope": inference_viewports.FLOAT_EXCEPTION_SCOPE,
        },
    }


def evaluate_mce() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        return mce_contract.evaluate_mce_contract(root / "mesh", root / "vault", write_ledger=False)


def web3node_viewports(height: int = 1) -> Dict[str, Any]:
    sig = [math.sin((i + int(height)) * PHI) for i in range(N_DIM)]
    return inference_viewports.compute_web3node_viewports(sig, height=int(height), write_ledger=False)


def web3node_mce_step() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        node = mce_node.Web3NodeMCEClone(node_id="osai_w3n_mce", mesh_dir=Path(td))
        return node.step([math.sin(i * PHI) for i in range(N_DIM)], write_ledger=False)


def run_tripack_4b() -> Dict[str, Any]:
    return tri_pack_orchestrator.run_tri_pack_4b_pipeline(workflow_id="osai-tripack-4b", write_ledger=False)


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
    with tempfile.TemporaryDirectory() as td:
        return subagent_4b_swarm.run_4b_swarm("OSai 4B swarm", prefer="fallback", max_rounds=2, mesh_dir=Path(td), write_ledger=False)


def run_olympus_swarm() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        return olympus_swarm_runner.run_olympus_cycle(max_rounds=2, mesh_dir=Path(td), write_ledgers=False)
