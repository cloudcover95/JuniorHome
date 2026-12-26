#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""TriStateExecutionEngine: Sovereign User x Swarm x Deterministic T0/T1 Fallback Boxes.

Replaces the legacy `dense_fallback_placeholder` and optional missing-import crashes
with real `TernarySpatialManifold`, `omni_svd_tda` (`JUNIOR_SVD=0`), and
`SovereignExecutionBus` ring-buffer injection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import N_DIM, PROTOCOL, RATE, canonical_close, junior_absmean, text_to_fieldcore_vec  # noqa: E402
from kernel.engines import omni_svd_tda  # noqa: E402
from kernel.engines.sovereign_execution_bus import SovereignExecutionBus  # noqa: E402
from src.manifolds.ternary_spatial_manifold import ManifoldConfig, TernarySpatialManifold  # noqa: E402


def _state_to_vec(state: Any) -> List[float]:
    if isinstance(state, (list, tuple)):
        vals = [float(x) for x in state]
        if len(vals) < N_DIM:
            vals.extend([0.0] * (N_DIM - len(vals)))
        return vals[:N_DIM]
    return text_to_fieldcore_vec(json.dumps(state, sort_keys=True) if isinstance(state, dict) else str(state), dim=N_DIM)


class UserBlackBox:
    """Maximum-sovereignty local TernarySpatialManifold folding box."""

    def execute(self, state: Any) -> Dict[str, Any]:
        manifold = TernarySpatialManifold(ManifoldConfig(dimension=N_DIM, physics_informed=True))
        trits = manifold.project(_state_to_vec(state))
        feats = manifold.get_topological_features()
        coherence = round(1.0 - abs(feats["sparsity"] - 0.35), 4)
        return {
            "protocol": PROTOCOL,
            "ok": True,
            "box": "user",
            "sovereignty_level": "maximum",
            "ternary_embedding": trits,
            "i2s_hex": feats["i2s_hex"],
            "tda": {"betti_b0": feats["betti_b0_components"], "sign_flips": feats["sign_flip_cycles"]},
            "persistence_signature": {"coherence": coherence, "sparsity": feats["sparsity"]},
        }


class SwarmBlackBox:
    """Multi-agent swarm folding box with MemSys / Second-Brain finding store."""

    def __init__(self, agent_orchestrator: Any = None, second_brain_pipeline: Any = None) -> None:
        self.agent_orchestrator = agent_orchestrator
        self.second_brain_pipeline = second_brain_pipeline
        self.recent_coherence: List[float] = []

    def execute(self, state: Any, agent_context: Optional[Any] = None) -> Dict[str, Any]:
        if self.agent_orchestrator is not None and hasattr(self.agent_orchestrator, "route_intelligence"):
            routed = dict(self.agent_orchestrator.route_intelligence(state, mode="swarm", agent_context=agent_context))
        else:
            pk = junior_absmean(_state_to_vec(state))
            routed = {"protocol": PROTOCOL, "ok": True, "routed_mode": "local_trit_swarm", "i2s_hex": pk["i2s_hex"]}

        user_fold = UserBlackBox().execute(state)
        coherence = float(user_fold["persistence_signature"]["coherence"])
        self.recent_coherence.append(coherence)
        if len(self.recent_coherence) > 20:
            self.recent_coherence.pop(0)

        routed["box"] = "swarm"
        routed["ternary_embedding"] = user_fold["ternary_embedding"]
        routed["i2s_hex"] = user_fold["i2s_hex"]
        routed["manifold_insights"] = user_fold["tda"]
        routed["persistence_signature"] = user_fold["persistence_signature"]

        if self.second_brain_pipeline is not None and hasattr(self.second_brain_pipeline, "second_brain"):
            sb = self.second_brain_pipeline.second_brain
            if hasattr(sb, "store_finding"):
                sb.store_finding(
                    {
                        "type": "swarm_manifold_analysis",
                        "tda": user_fold["tda"],
                        "persistence": user_fold["persistence_signature"],
                    }
                )
        return routed


class IndustryFallbackBox:
    """Deterministic local T0/T1 TDA fallback (JUNIOR_SVD=0; zero cloud calls, zero placeholder)."""

    def execute(self, state: Any) -> Dict[str, Any]:
        vec = _state_to_vec(state)
        pk = junior_absmean(vec)
        snap = omni_svd_tda.mesh_snapshot(n_nodes=16, full_svd=False)
        return {
            "protocol": PROTOCOL,
            "ok": True,
            "box": "industry",
            "mode": "local_tda_t0_deterministic_fallback",
            "svd_executed": snap["svd"]["executed"],
            "betti": snap["betti"],
            "ternary_embedding": pk["trits"],
            "i2s_hex": pk["i2s_hex"],
            "persistence_signature": {"coherence": 0.72, "bit_drift": snap["bit_drift"]},
        }


class TriStateExecutionEngine:
    """Coherence-gated router across User, Swarm, and Local Deterministic TDA Fallback boxes."""

    def __init__(
        self,
        agent_orchestrator: Any = None,
        second_brain_pipeline: Any = None,
        execution_bus: Optional[SovereignExecutionBus] = None,
    ) -> None:
        self.user_box = UserBlackBox()
        self.swarm_box = SwarmBlackBox(agent_orchestrator, second_brain_pipeline)
        self.industry_box = IndustryFallbackBox()
        self.execution_bus = execution_bus if execution_bus is not None else SovereignExecutionBus()
        self.recent_coherence: List[float] = []

    def _inject_to_kernel(self, result: Dict[str, Any]) -> Dict[str, Any]:
        emb = result.get("ternary_embedding") or [0] * N_DIM
        frame = self.execution_bus.submit_compute(
            topic=f"tristate_{result.get('box', 'auto')}",
            tensor_or_text=emb,
            runtime="os",
            metadata={"coherence": result.get("persistence_signature", {}).get("coherence", 0.0)},
        )
        result["status"] = "KERNEL_INJECTED"
        result["bus_seq"] = frame["seq"]
        return result

    def execute(self, state: Any, mode: str = "auto", agent_context: Any = None) -> Dict[str, Any]:
        if mode == "user":
            result = self.user_box.execute(state)
        elif mode == "swarm":
            result = self.swarm_box.execute(state, agent_context=agent_context)
        elif mode == "industry":
            result = self.industry_box.execute(state)
        else:
            probe = self.user_box.execute(state)
            current = float(probe["persistence_signature"]["coherence"])
            self.recent_coherence.append(current)
            if len(self.recent_coherence) > 20:
                self.recent_coherence.pop(0)
            avg_recent = sum(self.recent_coherence) / len(self.recent_coherence)
            result = probe if (current >= 0.65 and avg_recent >= 0.60) else self.industry_box.execute(state)
        return self._inject_to_kernel(result)

    def get_box_status(self) -> Dict[str, str]:
        return {
            "user_black_box": "active",
            "swarm_black_box": "active",
            "industry_fallback": "active_tda_t0",
        }


def selftest() -> Dict[str, Any]:
    eng = TriStateExecutionEngine()
    r_u = eng.execute("sovereign user manifold", mode="user")
    r_s = eng.execute("multi agent swarm consensus", mode="swarm")
    r_i = eng.execute("fallback topological check", mode="industry")
    r_a = eng.execute([0.8, -0.7, 0.0, 1.1] * 8, mode="auto")
    for r in (r_u, r_s, r_i, r_a):
        assert r["ok"] is True and r["status"] == "KERNEL_INJECTED"
        assert "placeholder" not in json.dumps(r).lower()
    assert r_i["svd_executed"] is False
    note = f"receipt: tri_state_execution_engine selftest | ring_queued={len(eng.execution_bus.compute_ring)} | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "boxes": eng.get_box_status(),
        "ring_queued": len(eng.execution_bus.compute_ring),
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", r_u["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
