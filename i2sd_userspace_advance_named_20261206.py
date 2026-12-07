"""Advance named ROADMAP item: i2sd userspace.

Additive status stub. Opt-in. AntiCon. One trit pack.
base rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only. Path held.
127.0.0.1:8767. No docker.sock.
"""
from pathlib import Path

ITEM = "i2sd userspace"
SOURCE = "ROADMAP"
ORDER = 3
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
BIND = ("127.0.0.1", 8767)  # loopback; no docker.sock; socket false means no open listen in this stub
NO_DOCKER_SOCK = True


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
        "no_docker_sock": NO_DOCKER_SOCK,
        "note": "i2sd userspace advance stub; 127.0.0.1:8767; no docker.sock; path held; no model pull; no UE boot",
        "roadmap": "ROADMAP Order #3 i2sd userspace",
    }


if __name__ == "__main__":
    print(status())
