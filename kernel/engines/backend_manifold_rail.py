#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unified BackendRouter x TernarySpatialManifold Kernel Rail.

Aligns JuniorHome, JuniorStock, JuniorFetch, JuniorOmega, and web3node around one
hardware-agnostic routing + discrete {-1, 0, +1} spatial manifold contract within
the <45 W Apple Silicon / Linux 6.18 edge envelope.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import PROTOCOL, RATE, canonical_close  # noqa: E402
from src.bitnet.backends import BackendRouter  # noqa: E402
from src.manifolds.ternary_spatial_manifold import ManifoldConfig, TernarySpatialManifold  # noqa: E402


def route_and_fold_manifold(
    signal: Sequence[float],
    physics_prior: Optional[Sequence[float]] = None,
    workload: str = "inference",
    temp_c_override: Optional[float] = None,
) -> Dict[str, Any]:
    router = BackendRouter()
    route = router.route_workload(workload=workload, temp_c_override=temp_c_override)
    manifold = TernarySpatialManifold(
        ManifoldConfig(dimension=32, physics_informed=True, backend=route["selected_backend"])
    )
    manifold.project(signal)
    if physics_prior is not None:
        manifold.update(physics_prior=physics_prior, damping=0.08)
    feats = manifold.get_topological_features()
    return {
        "protocol": PROTOCOL,
        "ok": True,
        "route": route,
        "features": feats,
        "persistence": manifold.persistence,
    }


def selftest() -> Dict[str, Any]:
    sig = [((i * 5 + 3) % 11 - 5) * 0.35 for i in range(32)]
    prior = [0.5 if (i % 3 == 0) else -0.25 for i in range(32)]
    res = route_and_fold_manifold(sig, physics_prior=prior, workload="inference", temp_c_override=49.0)
    assert res["ok"] is True and res["route"]["model_pull"] is False
    i2s = res["features"]["i2s_hex"]
    note = (
        f"receipt: backend_manifold_rail selftest | backend={res['route']['selected_backend']} "
        f"| b0={res['features']['betti_b0_components']} | i2s={i2s} | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "selected_backend": res["route"]["selected_backend"],
        "features": res["features"],
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", i2s, note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
