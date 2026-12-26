#!/usr/bin/env python3
"""Local trainer for tiny I2_S layers.
Protocol: goldend-osai-omega/1

Phase-0 / small phase-1 only. Produces real weights from user data.
No model pull. Larger phases require operator approval.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
MODELS = VAULT / "trained"
try:
    MODELS.mkdir(parents=True, exist_ok=True)
except OSError:
    MODELS = REPO_ROOT / "archive" / "gaia_mesh_local" / "trained"
    MODELS.mkdir(parents=True, exist_ok=True)

def _ternary(x: float, thresh: float) -> int:
    if x > thresh:
        return 1
    if x < -thresh:
        return -1
    return 0

def train_tiny(
    name: str,
    data: list[tuple[list[float], list[float]]],
    hidden: int = 16,
    steps: int = 50,
    lr: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a tiny two-layer ternary-ish net on (x, y) pairs.

    data: list of (input_vec, target_vec). All local. Phase-0/1 scale.
    """
    if not data:
        return {"ok": False, "reason": "empty_data"}
    random.seed(seed)
    in_dim = len(data[0][0])
    out_dim = len(data[0][1])
    # Small random init
    w1 = [[random.uniform(-0.1, 0.1) for _ in range(hidden)] for _ in range(in_dim)]
    w2 = [[random.uniform(-0.1, 0.1) for _ in range(out_dim)] for _ in range(hidden)]

    def forward(x):
        h = []
        for j in range(hidden):
            s = sum(x[i] * w1[i][j] for i in range(in_dim))
            h.append(math.tanh(s))
        y = []
        for k in range(out_dim):
            s = sum(h[j] * w2[j][k] for j in range(hidden))
            y.append(s)
        return h, y

    # Crude SGD
    for step in range(steps):
        x, target = data[step % len(data)]
        h, y = forward(x)
        # Output grad
        dy = [y[k] - target[k] for k in range(out_dim)]
        # Update w2
        for j in range(hidden):
            for k in range(out_dim):
                w2[j][k] -= lr * dy[k] * h[j]
        # Hidden grad
        dh = []
        for j in range(hidden):
            g = sum(dy[k] * w2[j][k] for k in range(out_dim))
            dh.append(g * (1 - h[j] ** 2))
        # Update w1
        for i in range(in_dim):
            for j in range(hidden):
                w1[i][j] -= lr * dh[j] * x[i]

    # Pack final weights to ternary via absmean-style threshold
    flat = [v for row in w1 for v in row] + [v for row in w2 for v in row]
    abs_mean = sum(abs(v) for v in flat) / max(len(flat), 1)
    thresh = 0.5 * abs_mean if abs_mean > 1e-9 else 0.0
    tw1 = [[_ternary(v, thresh) for v in row] for row in w1]
    tw2 = [[_ternary(v, thresh) for v in row] for row in w2]

    env = {
        "type": "trained_tiny",
        "name": name,
        "in": in_dim,
        "hidden": hidden,
        "out": out_dim,
        "steps": steps,
        "w1_trit": tw1,
        "w2_trit": tw2,
        "thresh": round(thresh, 6),
        "precision": "I2_S",
        "model_pull": False,
        "phase": 0,
        "ts": time.time(),
        "protocol": "goldend-osai-omega/1",
    }
    path = MODELS / f"{name}_{int(time.time())}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(env), encoding="utf-8")
    except OSError:
        fb_dir = REPO_ROOT / "archive" / "gaia_mesh_local" / "trained"
        fb_dir.mkdir(parents=True, exist_ok=True)
        path = fb_dir / path.name
        path.write_text(json.dumps(env), encoding="utf-8")
    return {"ok": True, "path": str(path), "params": in_dim * hidden + hidden * out_dim, "thresh": env["thresh"]}
