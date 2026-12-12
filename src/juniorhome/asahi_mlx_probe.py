#!/usr/bin/env python3
"""Asahi MLX probe — named ROADMAP item.

Advances Asahi MLX (probe only from automations).
Opt-in. AntiCon. One trit pack. base rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No rate poll.
Does not wrap path.py, chain_record.py, or record_block.py.
"""
from __future__ import annotations

ITEM = "Asahi MLX"
BASE_RATE = 0.05
POOL_HELD = True
MINT = False
SOCKET = False
MODEL_PULL = False
UE_BOOT = False
PROBE_FROM_AUTOMATIONS_ONLY = True
OPT_IN = True
ANTICON = True
ONE_TRIT_PACK = True

def status() -> dict:
    return {
        "item": ITEM,
        "base_rate": BASE_RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue_boot": UE_BOOT,
        "probe_from_automations_only": PROBE_FROM_AUTOMATIONS_ONLY,
        "opt_in": OPT_IN,
        "anticon": ANTICON,
        "one_trit_pack": ONE_TRIT_PACK,
        "live": False,
    }

if __name__ == "__main__":
    print(status())
