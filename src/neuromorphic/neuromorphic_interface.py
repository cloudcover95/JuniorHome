#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Bipolar Ternary Spiking Leaky-Integrate-and-Fire (LIF) Neuromorphic Interface.

Replaces the previously empty 0-byte `neuromorphic_interface.py` with a deterministic,
multiplier-light bipolar ternary LIF neuron bank (`{-1, 0, +1}` -> canonical `I2_S` hex)
for event-driven edge telemetry under the <45 W JuniorHome envelope.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import N_DIM, PROTOCOL, RATE, canonical_close, pack_i2s_hex  # noqa: E402


class SpikingTernaryLIFInterface:
    """Event-driven bipolar {-1, 0, +1} LIF neuron bank with refractory reset."""

    def __init__(self, n_neurons: int = N_DIM, threshold: float = 0.75, leak_shift_decay: float = 0.875) -> None:
        self.n = max(4, int(n_neurons))
        self.threshold = float(threshold)
        self.decay = float(leak_shift_decay)
        self.membrane: List[float] = [0.0] * self.n
        self.refractory: List[int] = [0] * self.n

    def step(self, currents: Sequence[float]) -> Dict[str, Any]:
        spikes: List[int] = []
        for i in range(self.n):
            cur = float(currents[i]) if i < len(currents) else 0.0
            if self.refractory[i] > 0:
                self.refractory[i] -= 1
                self.membrane[i] = 0.0
                spikes.append(0)
                continue
            v = self.membrane[i] * self.decay + cur
            if v >= self.threshold:
                spikes.append(1)
                self.membrane[i] = 0.0
                self.refractory[i] = 1
            elif v <= -self.threshold:
                spikes.append(-1)
                self.membrane[i] = 0.0
                self.refractory[i] = 1
            else:
                spikes.append(0)
                self.membrane[i] = round(v, 6)
        hx = pack_i2s_hex(spikes)
        active = sum(1 for s in spikes if s != 0)
        return {
            "protocol": PROTOCOL,
            "spikes": spikes,
            "active_spikes": active,
            "sparsity": round(1.0 - (active / float(self.n)), 4),
            "i2s_hex": hx,
        }


def selftest() -> Dict[str, Any]:
    lif = SpikingTernaryLIFInterface(n_neurons=32, threshold=0.70)
    r1 = lif.step([0.45 if i % 2 == 0 else -0.45 for i in range(32)])
    r2 = lif.step([0.45 if i % 2 == 0 else -0.45 for i in range(32)])
    assert r1["active_spikes"] == 0 and r2["active_spikes"] == 32
    r3 = lif.step([0.90] * 32)
    assert r3["active_spikes"] == 0, "Refractory period must suppress immediate re-fire"
    note = f"receipt: neuromorphic_interface selftest | neurons=32 | i2s={r2['i2s_hex']} | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "burst_i2s_hex": r2["i2s_hex"],
        "refractory_verified": True,
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", r2["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
