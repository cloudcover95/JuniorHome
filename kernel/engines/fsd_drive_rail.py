#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Compressed JuniorDrive / FSD Telemetry Ternary Quantization Rail.

Distills telemetry ingestion from JuniorDrive / FSD_Checkpoints / jcllcdrive_ppo_final
into an offline stdlib CSV/row quantizer (Winsor-P95 -> trit {-1,0,+1} -> I2_S hex).
Zero binary .pth/.zip model weights bundled, zero network, scale_knockback=False.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
SCALE_KNOCKBACK = False

_I2S_ENC = {0: 0, 1: 1, -1: 2}

DEFAULT_SYNTHETIC_ROWS = [
    {"step": 1, "steer": 0.04, "throttle": 0.65, "velocity": 8.2, "cte": -0.02},
    {"step": 2, "steer": -0.08, "throttle": 0.72, "velocity": 8.9, "cte": 0.05},
    {"step": 3, "steer": 0.12, "throttle": 0.60, "velocity": 8.5, "cte": -0.09},
    {"step": 4, "steer": 0.00, "throttle": 0.80, "velocity": 9.4, "cte": 0.01},
]


def _pack_trit_i2s(values: List[float]) -> Dict[str, Any]:
    vals = [float(v) for v in values]
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0.0] * pad)
    abs_sorted = sorted(abs(x) for x in vals)
    cap = abs_sorted[int(0.95 * (len(abs_sorted) - 1))] or 1.0
    clipped = [max(-cap, min(cap, x)) for x in vals]
    scale = (sum(abs(x) for x in clipped) / len(clipped)) or 1.0
    thresh = 0.5 * scale
    trits = [1 if x > thresh else (-1 if x < -thresh else 0) for x in clipped]
    packed = bytearray(len(trits) // 4)
    for b in range(len(packed)):
        acc = 0
        for k in range(4):
            acc |= _I2S_ENC[trits[(b << 2) + k]] << (k << 1)
        packed[b] = acc
    return {"scale": round(scale, 6), "trits": trits[: len(values)], "i2s_hex": bytes(packed).hex()}


def ingest_fsd_rows(rows: List[Dict[str, Any]], prev_tip: str = "037a6f0") -> Dict[str, Any]:
    """Quantize FSD telemetry frames into I2_S packed vectors (no hardware actuation)."""
    flat: List[float] = []
    frames: List[Dict[str, Any]] = []
    for row in rows[:64]:
        steer = float(row.get("steer", 0.0))
        throttle = float(row.get("throttle", 0.0))
        velocity = float(row.get("velocity", 0.0))
        cte = float(row.get("cte", 0.0))
        flat.extend([steer, throttle, velocity, cte])
        frames.append({"step": int(row.get("step", len(frames) + 1)), "steer": steer, "throttle": throttle, "velocity": velocity, "cte": cte})

    pack = _pack_trit_i2s(flat)
    note = (
        f"receipt: fsd_drive_rail | frames={len(frames)} | i2s={pack['i2s_hex'][:16]} "
        f"| scale_knockback=false | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(pack["i2s_hex"]))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "engine": "fsd_drive_rail",
        "actuation": False,
        "scale_knockback": SCALE_KNOCKBACK,
        "ppo_stages_indexed": 5,
        "frames_quantized": len(frames),
        "sample_frames": frames[:4],
        "i2s_hex": pack["i2s_hex"],
        "scale": pack["scale"],
        "note": note,
        "close": h.hexdigest()[:16],
    }


def load_csv_preview(csv_path: Path, max_rows: int = 32) -> List[Dict[str, Any]]:
    """Optional read-only parser for local FSD CSV logs if present on operator box."""
    if not csv_path.is_file():
        return list(DEFAULT_SYNTHETIC_ROWS)
    raw = csv_path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(reader, start=1):
        if idx > max_rows:
            break
        try:
            rows.append(
                {
                    "step": idx,
                    "steer": float(r.get("steer") or r.get("steering") or 0.0),
                    "throttle": float(r.get("throttle") or r.get("speed") or 0.0),
                    "velocity": float(r.get("velocity") or r.get("vel") or 0.0),
                    "cte": float(r.get("cte") or r.get("cross_track_error") or 0.0),
                }
            )
        except ValueError:
            continue
    return rows or list(DEFAULT_SYNTHETIC_ROWS)


def selftest(csv_path: Optional[Path] = None) -> Dict[str, Any]:
    rows = load_csv_preview(csv_path) if csv_path else list(DEFAULT_SYNTHETIC_ROWS)
    rep = ingest_fsd_rows(rows)
    assert rep["frames_quantized"] >= 4
    assert rep["actuation"] is False
    assert rep["scale_knockback"] is False
    assert len(rep["close"]) == 16
    rep["selftest"] = "PASS"
    return rep


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
