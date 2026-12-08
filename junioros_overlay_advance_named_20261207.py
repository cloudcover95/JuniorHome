#!/usr/bin/env python3
"""Advance named ROADMAP / BETA_TO_OS item: JuniorOS overlay.

Named item: JuniorOS overlay (Debian/Alpine + os-release.junior + hardened bitnetd.service + juniorctl on PATH).
Path held. Opt-in AntiCon. One trit pack.

base rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. No docker.sock.
Does not wrap path.py, chain_record.py, or record_block.py.
Additive only. Cap 1 file. Dated 20261207.
"""
from pathlib import Path

ITEM = "JuniorOS overlay"
SOURCE = "BETA_TO_OS"
OVERLAY = "JuniorOS"
BASE_RATE = 0.05
POOL_HELD = True
MINT = False
SOCKET = False
MODEL_PULL = False
UE_BOOT = False
OPT_IN = True
ANTICON = True
TRIT_PACK = 1
BIND = ("127.0.0.1", 0)  # no listen; socket false
DOCKER_SOCK = False


def status() -> dict:
    return {
        "item": ITEM,
        "source": SOURCE,
        "overlay": OVERLAY,
        "base_rate": BASE_RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue_boot": UE_BOOT,
        "opt_in": OPT_IN,
        "anticon": ANTICON,
        "trit_pack": TRIT_PACK,
        "bind": f"{BIND[0]}:{BIND[1]}",
        "docker_sock": DOCKER_SOCK,
        "note": "JuniorOS overlay advance stub; os-release.junior; bitnetd.service; juniorctl PATH; path held; no model pull; no UE boot; socket false",
        "roadmap": "ROADMAP JuniorOS overlay",
        "beta_to_os": "BETA_TO_OS JuniorOS overlay",
    }


if __name__ == "__main__":
    print(status())
