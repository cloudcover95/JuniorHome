#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Hardware-Agnostic BackendRouter for Sub-2-Bit Ternary & 45 W Edge Workloads.

Routes memory-bound inference to local Apple Silicon / ARM64 unified memory
(`C11_NEON` -> guarded `MLX` -> `STDLIB_T0`) under `thermal_power_governor`, while
emitting declarative `CUDA` descriptors for offline training batches (`train=False`
hard-locked on the Home node, `model_pull=False`, zero unguarded Metal dlopen crashes).
"""
from __future__ import annotations

from enum import Enum
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import BIND_HOST, FLAGS, PROTOCOL, RATE, canonical_close, junior_absmean  # noqa: E402
from junioros.thermal_power_governor import evaluate_thermal_power_envelope  # noqa: E402


class Backend(Enum):
    C11_NEON = "c11_neon"
    MLX = "mlx"
    STDLIB_T0 = "stdlib_t0"
    CUDA = "cuda"


def _stdlib_skip_zero_matmul(
    x_rows: Sequence[Sequence[float]],
    ternary_w: Sequence[Sequence[int]],
    scale: float = 1.0,
) -> List[List[float]]:
    """Multiplier-free inner accumulation over W in {-1, 0, +1}; single outer scale apply."""
    out_rows: List[List[float]] = []
    gamma = float(scale)
    for x in x_rows:
        row_out: List[float] = []
        for w_col in ternary_w:
            acc = 0.0
            for xv, wv in zip(x, w_col):
                if wv == 1:
                    acc += float(xv)
                elif wv == -1:
                    acc -= float(xv)
            row_out.append(round(acc * gamma, 8))
        out_rows.append(row_out)
    return out_rows


class BackendRouter:
    """Capacity- and thermal-aware hardware router across C11/NEON, Apple UMA, T0, and CUDA."""

    def __init__(self, prefer_native: bool = True) -> None:
        self.host_arch = platform.machine().lower()
        self.host_os = platform.system().lower()
        self.c11_lib_path = REPO_ROOT / "kernel" / "trit_mcp" / "bin" / "libjunior_trit_mcp.dylib"
        if not self.c11_lib_path.is_file():
            alt = REPO_ROOT / "kernel" / "trit_mcp" / "bin" / "libjunior_trit.dylib"
            if alt.is_file():
                self.c11_lib_path = alt
        self.has_c11_neon = self.c11_lib_path.is_file() and ("arm64" in self.host_arch or "aarch64" in self.host_arch)
        self._current = Backend.C11_NEON if (prefer_native and self.has_c11_neon) else Backend.STDLIB_T0

    @property
    def current(self) -> Backend:
        return self._current

    def set_backend(self, backend: Backend) -> Backend:
        if not isinstance(backend, Backend):
            backend = Backend(str(backend).lower())
        self._current = backend
        return self._current

    def route_workload(
        self,
        workload: str = "inference",
        estimated_agent_mb: float = 450.0,
        temp_c_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Dispatch memory-bound inference to local UMA/NEON and training to declarative CUDA descriptor."""
        gov = evaluate_thermal_power_envelope(temp_c_override=temp_c_override, write_ledger=False)
        state = gov["governor_state"]
        max_mem_mb = float(gov["envelope"]["max_mem_mb"])
        max_agents = max(1, int(max_mem_mb // max(64.0, float(estimated_agent_mb))))

        kind = (workload or "inference").strip().lower()
        if kind in ("train", "training", "cuda_batch"):
            return {
                "protocol": PROTOCOL,
                "workload": kind,
                "selected_backend": Backend.CUDA.value,
                "executed_locally": False,
                "train_flag_home_node": False,
                "model_pull": False,
                "governor_state": state,
                "descriptor": {
                    "target": "external_cuda_training_descriptor_only",
                    "precision": "b1.58_master_weights_fp16_residual",
                    "home_envelope_watts": 45.0,
                },
            }

        if state == "LOW_POWER_SURVIVAL":
            chosen = Backend.C11_NEON if self.has_c11_neon else Backend.STDLIB_T0
        elif self.has_c11_neon:
            chosen = Backend.C11_NEON
        elif self.host_os == "darwin" and "arm64" in self.host_arch and os.environ.get("JUNIOR_ENABLE_MLX") == "1":
            chosen = Backend.MLX
        else:
            chosen = Backend.STDLIB_T0

        return {
            "protocol": PROTOCOL,
            "workload": kind,
            "selected_backend": chosen.value,
            "uma_memory_bound": True,
            "has_c11_neon": self.has_c11_neon,
            "governor_state": state,
            "estimated_max_agents": max_agents,
            "max_workers": gov["envelope"]["max_workers"],
            "bind_host": BIND_HOST,
            "model_pull": False,
        }

    def suggest_routing(self, estimated_agent_mb: float = 450.0, temp_c_override: Optional[float] = None) -> Dict[str, Any]:
        rep = self.route_workload("inference", estimated_agent_mb=estimated_agent_mb, temp_c_override=temp_c_override)
        return {
            "backend": rep["selected_backend"].upper(),
            "governor_state": rep["governor_state"],
            "estimated_max_agents": rep["estimated_max_agents"],
            "max_workers": rep["max_workers"],
        }

    def ternary_matmul(
        self,
        input_matrix: Sequence[Sequence[float]],
        ternary_weight: Sequence[Sequence[int]],
        scale: Optional[float] = None,
    ) -> List[List[float]]:
        """Execute skip-zero ternary matmul; auto-derives Winsor-P95 gamma when scale is None."""
        if scale is None:
            flat = [float(v) for row in input_matrix for v in row]
            pk = junior_absmean(flat) if flat else {"scale": 1.0}
            eff_scale = float(pk["scale"] or 1.0)
        else:
            eff_scale = float(scale)
        return _stdlib_skip_zero_matmul(input_matrix, ternary_weight, eff_scale)


router = BackendRouter()


def selftest() -> Dict[str, Any]:
    rt = BackendRouter()
    inf = rt.route_workload("inference", estimated_agent_mb=450.0, temp_c_override=48.0)
    trn = rt.route_workload("training", estimated_agent_mb=450.0, temp_c_override=48.0)
    surv = rt.route_workload("inference", estimated_agent_mb=450.0, temp_c_override=88.0)
    assert inf["uma_memory_bound"] is True and inf["model_pull"] is False
    assert trn["selected_backend"] == "cuda" and trn["executed_locally"] is False and trn["train_flag_home_node"] is False
    assert surv["governor_state"] == "LOW_POWER_SURVIVAL"

    x = [[1.5, -2.0, 0.5, 4.0], [-1.0, 3.0, -0.5, 2.0]]
    w = [[1, -1, 0, 1], [0, 1, -1, 0]]
    y = rt.ternary_matmul(x, w, scale=0.5)
    assert y == [[3.75, -1.25], [-1.0, 1.75]], y

    pk = junior_absmean([y[0][0], y[0][1], y[1][0], y[1][1]])
    note = (
        f"receipt: backend_router selftest | backend={inf['selected_backend']} "
        f"| neon={rt.has_c11_neon} | train_home=false | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "selected_inference_backend": inf["selected_backend"],
        "training_route": trn["selected_backend"],
        "survival_governor_verified": True,
        "matmul_output": y,
        "i2s_hex": pk["i2s_hex"],
        " flags_locked": not FLAGS["model_pull"] and not FLAGS["ml_kem"],
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", pk["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
