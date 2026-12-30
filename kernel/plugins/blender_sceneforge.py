# SPDX-License-Identifier: MIT
"""blender_sceneforge — Blender designing options in,
SceneForge generation out (JuniorEats-shaped plugin).

Blender-side scene options (seed text, biome, density,
water, time of day) validate against the declared
spec, derive the SceneForge scene seed deterministically,
and the generation record pools into kernel.ledgers
(module sceneforge.generation) where the SceneForge
TDA / data-collection surface reads it. Same options,
same scene seed, on any machine."""
from __future__ import annotations

import hashlib
import json

OPTIONS = {
    "biome": ["land", "sea", "shore", "summit", "void"],
    "density": ["sparse", "medium", "dense"],
    "time_of_day": ["dawn", "day", "dusk", "night"],
    "weather": ["clear", "rain", "fog", "storm"],
    "relief": ["flat", "rolling", "rugged"],
    "palette": ["main", "periwinkle", "maroon", "golden"],
}
MODULE = "sceneforge.generation"


def _pool(record):
    try:
        from kernel.ledgers.ledger_pool import LedgerPool, default_root
        return LedgerPool(default_root()).ingest(record)
    except Exception as e:
        return {"pooled": False, "reason": str(e)}


def generate(payload):
    seed_text = str(payload.get("seed_text", "touring shore"))
    opts = {}
    for key, allowed in OPTIONS.items():
        val = payload.get(key, allowed[0])
        if val not in allowed:
            return {"ok": False, "plugin": MODULE,
                    "error": f"option {key}={val!r} not in {allowed}"}
        opts[key] = val
    water = bool(payload.get("water", opts["biome"] in ("sea", "shore")))
    canon = json.dumps({"seed_text": seed_text, **opts, "water": water},
                       sort_keys=True)
    scene_seed = hashlib.sha256(canon.encode()).hexdigest()[:16]
    record = {"module": MODULE, "seed_text": seed_text,
              "options": {**opts, "water": water},
              "scene_seed": scene_seed, "paper_only": False}
    pooled = _pool({**record, "trit_pack_score": {
        "composite_score": None}})
    return {"ok": True, "plugin": MODULE, "scene_seed": scene_seed,
            "close": scene_seed,
            "generation": {"seed_text": seed_text, **opts, "water": water},
            "pooled": pooled.get("pooled", True) if isinstance(pooled, dict) else True,
            "ledger_close": pooled.get("close") if isinstance(pooled, dict) else None}
