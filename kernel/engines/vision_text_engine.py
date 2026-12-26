#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Multimodal VisionTextEngine & Sub-2-Bit Vision Feature Quantizer (`vision_quant`).

Implements local-first (<45 W, 0 cloud VLM calls, model_pull=False) multimodal ternary
quantization aligned to `sovJuniorHome_techreportupv00001.txt`:
  1. `VisionFeatureQuantizer`: Converts 2D luminance/patch grids into multi-scale zoom
     pyramids (`gaia_tick` 0.97 decay), extracts multiplier-free horizontal/vertical/center
     spatial differences, and quantizes into 32-trit `I2_S` bit-planes via `junior_absmean`.
  2. `VisionTextEngine`: Fuses quantized visual `I2_S` features with `text_to_fieldcore_vec`
     tag/prompt trits via `ham_pq` + signed ternary agreement for zoom-tag recognition,
     UI widget grounding, and CAD/arena scene tagging.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import (  # noqa: E402
    N_DIM,
    PROTOCOL,
    RATE,
    canonical_close,
    ham_pq,
    junior_absmean,
    seal_hashlib,
    text_to_fieldcore_vec,
)


class VisionFeatureQuantizer:
    """Multiplier-free 2D spatial patch + zoom-tag ternary feature quantizer (`vision_quant`)."""

    def __init__(self, zoom_levels: int = 3) -> None:
        self.zoom_levels = max(1, min(5, int(zoom_levels)))

    def _pool_2x2_add_shift(self, grid: Sequence[Sequence[float]]) -> List[List[float]]:
        h = len(grid)
        w = len(grid[0]) if h else 0
        if h < 2 or w < 2:
            return [[float(v) for v in row] for row in grid]
        out: List[List[float]] = []
        for r in range(0, h - 1, 2):
            row_out: List[float] = []
            for c in range(0, w - 1, 2):
                s = float(grid[r][c]) + float(grid[r][c + 1]) + float(grid[r + 1][c]) + float(grid[r + 1][c + 1])
                row_out.append(s * 0.25)
            out.append(row_out)
        return out

    def extract_spatial_descriptor(self, grid: Sequence[Sequence[float]], roi_tag_hint: str = "") -> Dict[str, Any]:
        """Extract 32-dim multi-scale edge/center/quadrant descriptor and pack to I2_S."""
        cur = [[float(v) for v in row] for row in grid if row]
        if not cur:
            cur = [[0.0, 0.0], [0.0, 0.0]]

        feats: List[float] = []
        zoom = 1.0
        for _lvl in range(self.zoom_levels):
            h = len(cur)
            w = len(cur[0])
            gx_acc = 0.0
            gy_acc = 0.0
            center_acc = 0.0
            border_acc = 0.0
            r_mid_lo, r_mid_hi = h // 4, max(1, (3 * h) // 4)
            c_mid_lo, c_mid_hi = w // 4, max(1, (3 * w) // 4)
            for r in range(h):
                for c in range(w):
                    val = cur[r][c]
                    if c + 1 < w:
                        gx_acc += abs(cur[r][c + 1] - val)
                    if r + 1 < h:
                        gy_acc += abs(cur[r + 1][c] - val)
                    if r_mid_lo <= r < r_mid_hi and c_mid_lo <= c < c_mid_hi:
                        center_acc += val
                    else:
                        border_acc += val
            denom = float(max(1, h * w))
            feats.extend(
                [
                    gx_acc / denom,
                    gy_acc / denom,
                    (center_acc - border_acc) / denom,
                    (center_acc + border_acc) / denom,
                    (gx_acc - gy_acc) / denom,
                    zoom,
                ]
            )
            zoom = max(0.35, round(zoom * 0.97, 6))
            cur = self._pool_2x2_add_shift(cur)

        if roi_tag_hint:
            hint_vec = text_to_fieldcore_vec(roi_tag_hint, dim=N_DIM)
            for i in range(N_DIM):
                base = feats[i] if i < len(feats) else 0.0
                if i < len(feats):
                    feats[i] = base + 0.35 * hint_vec[i]
                else:
                    feats.append(0.35 * hint_vec[i])
        while len(feats) < N_DIM:
            feats.append(feats[len(feats) % max(1, len(feats))] if feats else 0.0)

        packed = junior_absmean(feats[:N_DIM], winsor_p95=True)
        return {
            "protocol": PROTOCOL,
            "zoom_levels": self.zoom_levels,
            "terminal_zoom": zoom,
            "packed": packed,
            "i2s_hex": packed["i2s_hex"],
            "active_trits": packed["active"],
        }


class VisionTextEngine:
    """Cross-modal ternary Vision x Text scorer & zoom-tag recognizer inside JuniorHome."""

    def __init__(self, zoom_levels: int = 3) -> None:
        self.quantizer = VisionFeatureQuantizer(zoom_levels=zoom_levels)

    def quantize_text_tag(self, tag: str) -> Dict[str, Any]:
        return junior_absmean(text_to_fieldcore_vec(tag, dim=N_DIM), winsor_p95=True)

    def rank_tags(
        self,
        image_grid: Sequence[Sequence[float]],
        candidate_tags: Sequence[str],
        ocr_or_zoom_hint: str = "",
    ) -> Dict[str, Any]:
        vis = self.quantizer.extract_spatial_descriptor(image_grid, roi_tag_hint=ocr_or_zoom_hint)
        v_pk = vis["packed"]
        v_trits = v_pk["trits"]

        ranked: List[Dict[str, Any]] = []
        for tag in candidate_tags:
            t_pk = self.quantize_text_tag(tag)
            dist = ham_pq(v_pk, t_pk)
            dot = 0
            for vt, tt in zip(v_trits, t_pk["trits"]):
                if vt != 0 and tt != 0:
                    dot += 1 if vt == tt else -1
            score = round((1.0 - (dist / 64.0)) * 0.65 + ((dot / 32.0) * 0.35), 6)
            ranked.append(
                {
                    "tag": tag,
                    "score": score,
                    "ham_pq": dist,
                    "ternary_dot": dot,
                    "tag_i2s_hex": t_pk["i2s_hex"],
                }
            )
        ranked.sort(key=lambda r: (-r["score"], r["ham_pq"], r["tag"]))
        out: Dict[str, Any] = {
            "protocol": PROTOCOL,
            "ok": True,
            "model_pull": False,
            "vision_i2s_hex": vis["i2s_hex"],
            "active_trits": vis["active_trits"],
            "terminal_zoom": vis["terminal_zoom"],
            "top_tag": ranked[0]["tag"] if ranked else None,
            "ranked_tags": ranked,
        }
        out["receipt"] = seal_hashlib(out)
        return out


def selftest() -> Dict[str, Any]:
    # 8x8 synthetic high-contrast center zoom-tag badge frame
    grid: List[List[float]] = []
    for r in range(8):
        row: List[float] = []
        for c in range(8):
            in_badge = 2 <= r <= 5 and 2 <= c <= 5
            edge_bar = r in (2, 5) or c in (2, 5)
            row.append(1.0 if (in_badge and edge_bar) else (0.6 if in_badge else -0.4))
        grid.append(row)

    eng = VisionTextEngine(zoom_levels=3)
    tags = [
        "story_zoom_tag:@cloudcover95",
        "thermal_bms_48v_panel",
        "cad_bracket_orthographic",
        "arena_elevator_shaft",
    ]
    res = eng.rank_tags(grid, tags, ocr_or_zoom_hint="story_zoom_tag:@cloudcover95")
    assert res["ok"] is True and res["model_pull"] is False
    assert res["top_tag"] == "story_zoom_tag:@cloudcover95", res["ranked_tags"]
    assert res["receipt"]["ml_kem"] is False and len(res["vision_i2s_hex"]) == 16

    note = (
        f"receipt: vision_text_engine selftest | top={res['top_tag']} "
        f"| vis_i2s={res['vision_i2s_hex']} | zoom={res['terminal_zoom']} | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "top_tag": res["top_tag"],
        "vision_i2s_hex": res["vision_i2s_hex"],
        "ranked_count": len(res["ranked_tags"]),
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", res["vision_i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
