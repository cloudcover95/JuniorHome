#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""SovereignEdgeOrchestrator: Local-First Tri-State & Batched Execution Bus Coordinator.

Fixes the legacy constructor mismatch with `TriStateExecutionEngine`, replaces the
`/dev/junior_spark` comment placeholder with real `SovereignExecutionBus` ring-buffer
and batched JSONL/SQLite consensus flushes, and enforces zero container sockets.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import BIND_HOST, PROTOCOL, RATE, canonical_close  # noqa: E402
from kernel.engines.sovereign_execution_bus import SovereignExecutionBus  # noqa: E402
from src.bitnet.backends import BackendRouter  # noqa: E402
from src.tri_state_execution_engine import TriStateExecutionEngine  # noqa: E402


class SovereignEdgeOrchestrator:
    """Central <45 W edge orchestrator uniting TriStateExecutionEngine, BackendRouter & Bus."""

    def __init__(self, mesh_dir: Optional[Path] = None, db_path: Optional[Path] = None) -> None:
        self.execution_bus = SovereignExecutionBus(mesh_dir=mesh_dir, db_path=db_path)
        self.backend_router = BackendRouter()
        self.tri_state_engine = TriStateExecutionEngine(
            agent_orchestrator=self._get_agent_orchestrator(),
            second_brain_pipeline=None,
            execution_bus=self.execution_bus,
        )
        self.active_local_workers: Dict[str, Dict[str, Any]] = {}

    def _get_agent_orchestrator(self) -> Any:
        try:
            from src.juniorhome.agent_orchestrator import AgentOrchestrator  # type: ignore[import-not-found]

            return AgentOrchestrator()
        except Exception:
            return None

    def execute(self, state: Any, mode: str = "auto", agent_context: Any = None) -> Dict[str, Any]:
        route = self.backend_router.route_workload("inference")
        result = self.tri_state_engine.execute(state, mode=mode, agent_context=agent_context)
        result["backend_route"] = route["selected_backend"]
        result["governor_state"] = route["governor_state"]
        return result

    def analyze_manifold(self, state: Any) -> Dict[str, Any]:
        return self.tri_state_engine.user_box.execute(state)

    def flush_consensus(self, write_ledger: bool = True) -> Dict[str, Any]:
        return self.execution_bus.flush_consensus_batch(write_ledger=write_ledger)

    def spawn_local_worker(self, task_type: str, runtime: str = "os") -> str:
        wid = f"worker_{len(self.active_local_workers) + 1}_{task_type}"
        self.active_local_workers[wid] = {
            "task_type": task_type,
            "runtime": runtime,
            "bind": BIND_HOST,
            "container_socket": False,
        }
        return wid

    def get_status(self) -> Dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "bind_host": BIND_HOST,
            "tri_state_boxes": self.tri_state_engine.get_box_status(),
            "routing": self.backend_router.suggest_routing(),
            "pending_bus_frames": len(self.execution_bus.compute_ring),
            "flushed_bus_frames": self.execution_bus.total_flushed,
            "active_local_workers": len(self.active_local_workers),
            "model_pull": False,
        }

    def shutdown(self) -> Dict[str, Any]:
        self.active_local_workers.clear()
        return self.flush_consensus(write_ledger=False)


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        orch = SovereignEdgeOrchestrator(mesh_dir=root / "mesh", db_path=root / "edge.sqlite3")
        r1 = orch.execute("edge spatial manifold tick", mode="auto")
        r2 = orch.execute("swarm consensus check", mode="swarm")
        wid = orch.spawn_local_worker("tda_delta_etch", runtime="notes")
        assert r1["status"] == "KERNEL_INJECTED" and r2["ok"] is True and wid.startswith("worker_1_")
        flushed = orch.flush_consensus(write_ledger=True)
        assert flushed["flushed"] == 2 and flushed["parquet"] is False
        st = orch.get_status()
        assert st["pending_bus_frames"] == 0 and st["flushed_bus_frames"] == 2
        orch.shutdown()

    note = f"receipt: sovereign_edge_orchestrator selftest | backend={r1['backend_route']} | flushed=2 | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "backend": r1["backend_route"],
        "flushed": flushed["flushed"],
        "tip_close": flushed["tip_close"],
        "note": note,
        "close": canonical_close(flushed["tip_close"], r1["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
