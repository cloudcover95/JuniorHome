#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Hardware-Agnostic TernarySpatialManifold (Stdlib-First, Zero Unguarded MLX Crash).

Projects continuous spatial/sensor/market vectors into discrete {-1, 0, +1} ternary
manifolds via canonical Winsor-P95 -> `junior_absmean` -> 2-bit `I2_S` hex, supports
physics-informed damping folding, computes topological sparsity & connected-run Betti
proxies, and persists close-chained JSONL state (zero Parquet).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import (  # noqa: E402
    DEFAULT_MESH,
    PROTOCOL,
    RATE,
    append_jsonl,
    canonical_close,
    ham_pq,
    junior_absmean,
    pack_i2s_hex,
    seal_hashlib,
)


@dataclass
class ManifoldConfig:
    dimension: int = 32
    physics_informed: bool = True
    persistence_enabled: bool = True
    backend: str = "c11_neon_or_stdlib"


def _to_float_list(data: Any, dim: int) -> List[float]:
    if hasattr(data, "tolist"):
        raw = data.tolist()
    elif isinstance(data, Iterable):
        raw = list(data)
    else:
        raw = [float(data)]
    flat: List[float] = []
    for item in raw:
        if isinstance(item, (list, tuple)):
            flat.extend(float(x) for x in item)
        else:
            flat.append(float(item))
    if not flat:
        return [0.0] * dim
    if len(flat) < dim:
        flat.extend([0.0] * (dim - len(flat)))
    return flat[:dim]


class TernarySpatialManifold:
    """Discrete {-1, 0, +1} spatial manifold with Winsor-P95 I2_S packing & physics folding."""

    def __init__(self, config: Optional[ManifoldConfig] = None) -> None:
        self.config = config or ManifoldConfig()
        self.continuous_latent: Optional[List[float]] = None
        self.state: Optional[List[int]] = None
        self.packed: Optional[Dict[str, Any]] = None
        self.active_adapter_id: Optional[str] = None
        self.persistence: Optional[Dict[str, Any]] = {} if self.config.persistence_enabled else None

    def project(self, data: Any) -> List[int]:
        vec = _to_float_list(data, self.config.dimension)
        self.continuous_latent = vec
        self.packed = junior_absmean(vec, winsor_p95=True)
        self.state = list(self.packed["trits"])
        if self.persistence is not None:
            self.persistence["last_i2s_hex"] = self.packed["i2s_hex"]
            self.persistence["projections"] = int(self.persistence.get("projections", 0)) + 1
        return list(self.state)

    def update(
        self,
        physics_prior: Optional[Sequence[float]] = None,
        damping: float = 0.10,
        energy_bound: float = 1.0,
    ) -> List[int]:
        if self.state is None or self.continuous_latent is None or self.packed is None:
            raise ValueError("No state to update; call project() first")

        prev_packed = dict(self.packed)
        cur = [float(t) for t in self.state]
        if self.config.physics_informed and physics_prior is not None:
            prior = _to_float_list(physics_prior, self.config.dimension)
            cur = [
                max(-energy_bound, min(energy_bound, c + 0.25 * p))
                for c, p in zip(cur, prior)
            ]

        keep = max(0.0, min(1.0, 1.0 - float(damping)))
        damped = [max(-1.0, min(1.0, c * keep)) for c in cur]
        self.continuous_latent = damped
        self.packed = junior_absmean(damped, winsor_p95=True)
        self.state = list(self.packed["trits"])
        if self.persistence is not None:
            self.persistence["last_ham_pq_drift"] = ham_pq(prev_packed, self.packed)
            self.persistence["last_i2s_hex"] = self.packed["i2s_hex"]
        return list(self.state)

    def pack_i2s(self) -> str:
        if self.state is None:
            return ""
        return pack_i2s_hex(self.state)

    def get_topological_features(self) -> Dict[str, Any]:
        if not self.state:
            return {}
        n = len(self.state)
        zeros = sum(1 for t in self.state if t == 0)
        active = n - zeros
        # 1D simplicial active components (b0) and sign-flip boundary transitions (b1 proxy)
        b0 = 0
        flips = 0
        in_comp = False
        prev_nz = 0
        for t in self.state:
            if t != 0:
                if not in_comp:
                    b0 += 1
                    in_comp = True
                if prev_nz != 0 and prev_nz != t:
                    flips += 1
                prev_nz = t
            else:
                in_comp = False
        return {
            "dimension": n,
            "mean_abs": round(active / float(n), 6),
            "sparsity": round(zeros / float(n), 6),
            "betti_b0_components": b0,
            "sign_flip_cycles": flips,
            "i2s_hex": self.pack_i2s(),
        }

    def persist_jsonl(self, ledger_dir: Optional[Path] = None, tag: str = "spatial_fold") -> Dict[str, Any]:
        feats = self.get_topological_features()
        rec: Dict[str, Any] = {
            "ledger": "tern_spatial_manifold",
            "protocol": PROTOCOL,
            "tag": tag,
            "adapter_id": self.active_adapter_id,
            "features": feats,
            "parquet": False,
        }
        rec["receipt"] = seal_hashlib(rec)
        target = (Path(ledger_dir) if ledger_dir else DEFAULT_MESH) / "stellation_sandbox_ledger.jsonl"
        append_jsonl(target, rec)
        return rec


def selftest() -> Dict[str, Any]:
    cfg = ManifoldConfig(dimension=32, physics_informed=True, persistence_enabled=True)
    m = TernarySpatialManifold(cfg)
    raw = [((i % 7) - 3) * 0.45 for i in range(32)]
    s0 = m.project(raw)
    assert len(s0) == 32 and set(s0).issubset({-1, 0, 1})
    prior = [0.8 if i % 2 == 0 else -0.8 for i in range(32)]
    s1 = m.update(physics_prior=prior, damping=0.12, energy_bound=1.0)
    assert len(s1) == 32
    feats = m.get_topological_features()
    assert 0.0 <= feats["sparsity"] <= 1.0 and len(feats["i2s_hex"]) == 16
    with tempfile.TemporaryDirectory() as td:
        rec = m.persist_jsonl(Path(td), tag="selftest_fold")
        assert rec["receipt"]["ml_kem"] is False and rec["parquet"] is False
    note = f"receipt: ternary_spatial_manifold selftest | dim=32 | i2s={feats['i2s_hex']} | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "features": feats,
        "persistence": m.persistence,
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", feats["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
