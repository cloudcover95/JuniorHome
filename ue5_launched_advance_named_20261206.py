"""Advance named ROADMAP item: UE5 launched.

Additive status stub. Opt-in. AntiCon. One trit pack.
base rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Path held.
os_route.launch false until JUNIOR_UE5=1 and watts>=80.
Default FrameForge2D.
"""
from pathlib import Path

ITEM = "UE5 launched"
SOURCE = "ROADMAP"
ORDER = 5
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
LAUNCH = False  # os_route.launch false until conditions met


def status() -> dict:
    return {
        "item": ITEM,
        "source": SOURCE,
        "order": ORDER,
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
        "launch": LAUNCH,
        "note": "UE5 launched advance stub; JUNIOR_UE5=1 and watts>=80 required; os_route.launch false until then; default FrameForge2D; path held; no model pull; no UE boot",
        "roadmap": "ROADMAP Order #5 UE5 launched",
    }


if __name__ == "__main__":
    print(status())
