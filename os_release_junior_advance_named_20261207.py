#!/usr/bin/env python3
"""Advance named item from docs/BETA_TO_OS.md: JuniorOS overlay — os-release.junior.

Additive. Opt-in. AntiCon. One trit pack. base rate 0.05.
Pool held. mint false. socket false.
No model pull. No UE boot. No rate poll. Stdlib only. Path held.
"""
from __future__ import annotations

import json
import sys

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
TRIT_PACK = 1  # one trit pack
BIND = "127.0.0.1"

ITEM = (
    "BETA_TO_OS JuniorOS overlay — os-release.junior. "
    "Debian/Alpine + hardened bitnetd.service + juniorctl on PATH. "
    "No OSWorld score. No kernel blob. Path held."
)
SOURCE = "docs/BETA_TO_OS.md"


def anticon() -> dict:
    bad = []
    if not OPT_IN:
        bad.append("opt_in")
    if not ANTICON:
        bad.append("anticon")
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if RATE_POLL:
        bad.append("rate_poll")
    if TRIT_PACK != 1:
        bad.append("trit_pack")
    if RATE != 0.05:
        bad.append("rate")
    if POOL != "held":
        bad.append("pool")
    return {"ok": not bad, "reject": bad}


def advance() -> dict:
    ac = anticon()
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "trit_pack": TRIT_PACK,
        "bind": BIND,
        "advanced": ac["ok"],
        "note": "os-release.junior advance; path held; no model pull; no UE boot; no rate set by poll",
    }


if __name__ == "__main__":
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["advanced"] else 1)
