"""JuniorOS overlay stub for bitnetd loopback.

Advances bitnetd on 127.0.0.1:8765 from BETA_TO_OS / JuniorOS overlay.
Pool held. base rate 0.05. mint false. socket false.
No model pull. No UE boot.
"""
from pathlib import Path

BIND = ("127.0.0.1", 8765)
BASE_RATE = 0.05
POOL_HELD = True
MINT = False
SOCKET = False
MODEL_PULL = False
UE_BOOT = False

def status():
    return {
        "item": "bitnetd",
        "bind": f"{BIND[0]}:{BIND[1]}",
        "base_rate": BASE_RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue_boot": UE_BOOT,
        "overlay": "JuniorOS",
    }

if __name__ == "__main__":
    print(status())
