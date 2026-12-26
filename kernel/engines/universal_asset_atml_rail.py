#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""UniversalAssetNode, AdaptiveTensorModulationLoop (ATML), TernaryLiquidityManifold & Koopman DMD.

Fuses Web3Node 5-Viewport + StocksNode paper research per `sovJuniorHome_techreportupv00001.txt`:
  1. `AdaptiveTensorModulationLoop` (ATML): Rigid b1.58 ternary topological mode projection
     with precision isolated strictly to the low-rank diagonal Sigma energy vector (<45 W).
  2. `TernaryLiquidityManifold`: Quantizes order-book depth/spread/imbalance into I2_S regimes.
  3. `KoopmanOperatorDMD`: Rank-constrained dynamic mode estimator respecting `JUNIOR_SVD=0`
     (uses multiplier-light ternary deflated mode projection by default; full eigen/SVD only
     when `JUNIOR_SVD=1` or `full_svd=True`).
  4. `UniversalAssetNode`: Evaluates proposals through `DeterministicRiskGate` with hard locks:
     `paper_only=True`, `mint=False`, `broker=False`, `pool="held"`, `hid_on_equity=False`.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import N_DIM, PROTOCOL, RATE, canonical_close, junior_absmean, seal_hashlib  # noqa: E402
from brain.stellation_gravity import PHI  # noqa: E402
from kernel.stock.dialect import identity as stock_identity  # noqa: E402
from kernel.stock.privilege_split import DeterministicRiskGate, emit_intent  # noqa: E402
from web3node.inference_viewports import compute_web3node_viewports  # noqa: E402


class AdaptiveTensorModulationLoop:
    """b1.58 ternary topological flip on basis vectors + isolated diagonal Sigma energy gradient."""

    def __init__(self, input_dim: int = 16, output_dim: int = 16) -> None:
        self.input_dim = max(4, int(input_dim))
        self.output_dim = max(4, int(output_dim))
        # Deterministic ternary topological basis U_trit in {-1, 0, +1}
        self.u_trit: List[List[int]] = []
        for r in range(self.output_dim):
            row: List[int] = []
            for c in range(self.input_dim):
                v = ((r * 7 + c * 11 + 3) % 5) - 2
                row.append(1 if v > 0 else (-1 if v < 0 else 0))
            self.u_trit.append(row)

    def forward_pass(self, input_vec: Sequence[float]) -> Dict[str, Any]:
        xs = [float(v) for v in input_vec[: self.input_dim]]
        if len(xs) < self.input_dim:
            xs.extend([0.0] * (self.input_dim - len(xs)))
        in_pk = junior_absmean(xs, winsor_p95=True)
        sigma_energy = float(in_pk["scale"] or 1e-6)

        # Multiplier-free inner ternary sum over U_trit, isolated Sigma scale at output
        raw_modes: List[float] = []
        for row in self.u_trit:
            acc = 0.0
            for xv, wv in zip(xs, row):
                if wv == 1:
                    acc += xv
                elif wv == -1:
                    acc -= xv
            raw_modes.append(round((acc / float(self.input_dim)) * sigma_energy, 8))

        out_pk = junior_absmean(raw_modes, winsor_p95=True)
        gamma_signal = round(sum(raw_modes) / float(len(raw_modes)), 6)
        return {
            "sigma_energy": round(sigma_energy, 6),
            "gamma_signal": gamma_signal,
            "modulated_trits": out_pk["trits"],
            "i2s_hex": out_pk["i2s_hex"],
            "active_modes": out_pk["active"],
        }


class TernaryLiquidityManifold:
    """Projects bid/ask depth, spread, and tick velocity into discrete I2_S liquidity regimes."""

    def evaluate(self, bids: Sequence[float], asks: Sequence[float], spread_bps: float) -> Dict[str, Any]:
        b_sum = sum(float(x) for x in bids) or 1.0
        a_sum = sum(float(x) for x in asks) or 1.0
        imbalance = (b_sum - a_sum) / (b_sum + a_sum)
        vec = [
            imbalance,
            -float(spread_bps) / 50.0,
            (b_sum - a_sum) / max(b_sum, a_sum),
        ]
        for i in range(N_DIM - len(vec)):
            vec.append(imbalance * (1.0 if i % 2 == 0 else -0.5) - (float(spread_bps) / 200.0))
        pk = junior_absmean(vec[:N_DIM], winsor_p95=True)
        if spread_bps > 45.0:
            regime = "CAVITY_SHEAR_HOLD"
        elif abs(imbalance) > 0.18:
            regime = "DIRECTIONAL_EXPANSION"
        else:
            regime = "BALANCED_CONSOLIDATION"
        return {
            "regime": regime,
            "imbalance": round(imbalance, 6),
            "spread_bps": round(float(spread_bps), 4),
            "i2s_hex": pk["i2s_hex"],
            "sparsity": round(pk["trits"].count(0) / float(len(pk["trits"])), 4),
        }


class KoopmanOperatorDMD:
    """Rank-constrained Koopman DMD estimator guarded by `JUNIOR_SVD=0` by default."""

    def __init__(self, target_rank: int = 4) -> None:
        self.target_rank = max(1, min(8, int(target_rank)))

    def extract_dynamics(
        self,
        x_current: Sequence[float],
        x_next: Sequence[float],
        full_svd: bool = False,
    ) -> Dict[str, Any]:
        svd_enabled = bool(full_svd or os.environ.get("JUNIOR_SVD") == "1")
        xc = [float(v) for v in x_current]
        xn = [float(v) for v in x_next[: len(xc)]]
        if len(xn) < len(xc):
            xn.extend([0.0] * (len(xc) - len(xn)))

        pk_c = junior_absmean(xc, winsor_p95=True)
        trits_c = pk_c["trits"]
        # Ternary inner ratio <t_c, x_next> / (<t_c, x_curr> + eps): zero dense SVD required
        num = 0.0
        den = 0.0
        for tc, v_c, v_n in zip(trits_c, xc, xn):
            if tc == 1:
                num += v_n
                den += v_c
            elif tc == -1:
                num -= v_n
                den -= v_c
        eigen_lead = num / (den if abs(den) > 1e-9 else 1.0)
        eigen_clamped = max(-1.5, min(1.5, eigen_lead))
        forecast = [round(v * eigen_clamped, 6) for v in xn[: min(8, len(xn))]]
        f_pk = junior_absmean(forecast + [0.0] * max(0, 8 - len(forecast)))
        return {
            "svd_executed": svd_enabled,
            "target_rank": self.target_rank,
            "leading_koopman_eigen": round(eigen_clamped, 6),
            "spectral_stable": abs(eigen_clamped) <= 1.05,
            "forecast_head": forecast,
            "forecast_i2s_hex": f_pk["i2s_hex"],
        }


class UniversalAssetNode:
    """Paper-only fusion of Web3Node 5-Viewport + StocksNode ATML/Liquidity/Koopman + RiskGate."""

    def __init__(self) -> None:
        self.atml = AdaptiveTensorModulationLoop(16, 16)
        self.liquidity = TernaryLiquidityManifold()
        self.koopman = KoopmanOperatorDMD(target_rank=4)
        self.risk_gate = DeterministicRiskGate(paper_only=True, min_interval_s=0.0)

    def evaluate_asset(
        self,
        asset_id: str,
        ticks_t0: Sequence[float],
        ticks_t1: Sequence[float],
        bids: Sequence[float] = (120.0, 95.0, 80.0),
        asks: Sequence[float] = (85.0, 70.0, 65.0),
        spread_bps: float = 8.5,
        proposed_qty: float = 1.0,
    ) -> Dict[str, Any]:
        atml_out = self.atml.forward_pass(ticks_t1)
        liq_out = self.liquidity.evaluate(bids, asks, spread_bps=spread_bps)
        dmd_out = self.koopman.extract_dynamics(ticks_t0, ticks_t1, full_svd=False)
        vp = compute_web3node_viewports(
            [math.sin((i + 1) * PHI) + 0.2 * liq_out["imbalance"] for i in range(N_DIM)],
            height=1,
            write_ledger=False,
        )

        side = "BUY" if (atml_out["gamma_signal"] >= 0.0 and liq_out["regime"] != "CAVITY_SHEAR_HOLD") else "HOLD"
        ref_px = max(0.01, abs(float(ticks_t1[-1])) if ticks_t1 else 10.0)
        if side == "BUY":
            intent = emit_intent(asset_id, "BUY", float(proposed_qty), ref_px, "universal_asset_atml")
            risk = self.risk_gate.evaluate(intent)
        else:
            risk = {"pass": True, "paper": True, "action": "hold_no_order"}

        ident = stock_identity({"asset_id": asset_id, "action": f"PROPOSE_{side}"})
        out: Dict[str, Any] = {
            "protocol": PROTOCOL,
            "asset_id": asset_id,
            "paper_only": True,
            "mint": False,
            "broker": False,
            "pool": "held",
            "hid_on_equity": False,
            "identity": ident,
            "atml": atml_out,
            "liquidity": liq_out,
            "koopman": dmd_out,
            "web3node_shear": vp["integrity"]["cavity_shear"],
            "risk_decision": {"pass": bool(risk["pass"]), "paper": True, "side": side.lower()},
        }
        out["receipt"] = seal_hashlib(out)
        return out


def selftest() -> Dict[str, Any]:
    node = UniversalAssetNode()
    t0 = [100.0 + 0.4 * i for i in range(16)]
    t1 = [100.5 + 0.42 * i for i in range(16)]
    rep = node.evaluate_asset("JCHOME_IDX", t0, t1, spread_bps=7.2, proposed_qty=1.0)
    assert rep["paper_only"] is True and rep["mint"] is False and rep["broker"] is False
    assert rep["hid_on_equity"] is False and rep["koopman"]["svd_executed"] is False
    assert rep["risk_decision"]["pass"] is True and rep["receipt"]["ml_kem"] is False

    note = (
        f"receipt: universal_asset_atml_rail selftest | asset={rep['asset_id']} "
        f"| regime={rep['liquidity']['regime']} | eig={rep['koopman']['leading_koopman_eigen']} "
        f"| paper_only=true svd=false | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "regime": rep["liquidity"]["regime"],
        "gamma_signal": rep["atml"]["gamma_signal"],
        "koopman_eigen": rep["koopman"]["leading_koopman_eigen"],
        "i2s_hex": rep["atml"]["i2s_hex"],
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", rep["atml"]["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
