#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Media runtime: VisionTextEngine (`vision_quant`) + GoldendSimKernel 60 Hz fixed-step."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from kernel.engines.vision_text_engine import VisionTextEngine
from ports.goldend_compute_bus import GoldendSimKernel

NOTES = Path.home() / ".juniorhome" / "notes"


def status() -> Dict[str, Any]:
    try:
        NOTES.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return {
        "runtime": "media",
        "engines": [
            "kernel/engines/vision_text_engine.py",
            "ports/goldend_compute_bus.py",
        ],
        "notes": str(NOTES),
        "scale_knockback": False,
        "ue5_launch": False,
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }


def execute(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = dict(payload or {})
    grid = data.get("grid") or [[1.0 if (2 <= r <= 5 and 2 <= c <= 5) else -0.3 for c in range(8)] for r in range(8)]
    tags = data.get("tags") or ["arena_bloomreach", "story_zoom_tag:@cloudcover95", "cad_view"]
    vis = VisionTextEngine().rank_tags(grid, tags, ocr_or_zoom_hint=str(data.get("hint", "story_zoom_tag:@cloudcover95")))
    sim = GoldendSimKernel().rollout(ticks=int(data.get("ticks", 6)), elev=bool(data.get("elev", True)))
    return {
        "runtime": "media",
        "ok": bool(vis["ok"] and sim["ok"]),
        "top_tag": vis["top_tag"],
        "vision_i2s_hex": vis["vision_i2s_hex"],
        "sim_i2s_hex": sim["last_step"]["i2s_hex"],
        "scale_knockback": sim["last_step"]["scale_knockback"],
        "protocol": "goldend-osai-omega/1",
        "model_pull": False,
    }
