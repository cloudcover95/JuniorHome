#!/usr/bin/env python3
"""Mini trainer — next layer above tiny.
Protocol: goldend-osai-omega/1

Trains a slightly larger local net and emits a constraint-checked envelope.
Still phase-0 / small phase-1. No model pull.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

from kernel.kinship.defaults import secure_entry

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain" / "trained"
VAULT.mkdir(parents=True, exist_ok=True)

def train_mini(
    name: str,
    data: list[tuple[list[float], list[float]]],
    hidden: int = 64,
    steps: int = 100,
    lr: float = 0.03,
    seed: int = 0,
) -> dict[str, Any]:
    if not data:
        return {"ok": False, "reason": "empty_data"}
    random.seed(seed)
    in_dim = len(data[0][0])
    out_dim = len(data[0][1])
    w1 = [[random.uniform(-0.05, 0.05) for _ in range(hidden)] for _ in range(in_dim)]
    w2 = [[random.uniform(-0.05, 0.05) for _ in range(out_dim)] for _ in range(hidden)]

    def forward(x):
        h = [math.tanh(sum(x[i] * w1[i][j] for i in range(in_dim))) for j in range(hidden)]
        y = [sum(h[j] * w2[j][k] for j in range(hidden)) for k in range(out_dim)]
        return h, y

    for step in range(steps):
        x, target = data[step % len(data)]
        h, y = forward(x)
        dy = [y[k] - target[k] for k in range(out_dim)]
        for j in range(hidden):
            for k in range(out_dim):
                w2[j][k] -= lr * dy[k] * h[j]
        dh = [sum(dy[k] * w2[j][k] for k in range(out_dim)) * (1 - h[j] ** 2) for j in range(hidden)]
        for i in range(in_dim):
            for j in range(hidden):
                w1[i][j] -= lr * dh[j] * x[i]

    flat = [v for row in w1 for v in row] + [v for row in w2 for v in row]
    abs_mean = sum(abs(v) for v in flat) / max(len(flat), 1)
    thresh = 0.5 * abs_mean if abs_mean > 1e-9 else 0.0

    def tern(v):
        return 1 if v > thresh else (-1 if v < -thresh else 0)

    env = secure_entry({
        "type": "trained_mini",
        "name": name,
        "layer": "mini",
        "in": in_dim,
        "hidden": hidden,
        "out": out_dim,
        "steps": steps,
        "thresh": round(thresh, 6),
        "params": in_dim * hidden + hidden * out_dim,
        "precision": "I2_S",
        "phase": 1,
        "ts": time.time(),
    })
    path = VAULT / f"mini_{name}_{int(time.time())}.json"
    path.write_text(json.dumps(env))
    return {"ok": True, "path": str(path), "params": env["params"], "layer": "mini"}
