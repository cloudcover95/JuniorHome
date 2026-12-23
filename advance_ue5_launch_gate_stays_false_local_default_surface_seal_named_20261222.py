#!/usr/bin/env python3
"""UE5 launch gate that stays false: local default surface seal.

Advances JuniorHome docs/ROADMAP.md item 5 (UE5 launched). Gate remains false.
Default surface is always FrameForge2D. No UE boot, no socket, no model pull.
Stdlib only. Rate 0.05, pool held, mint false, socket false.
Close rule: sha256(prev || pack || text)[:16] with balanced trits packed as
2-bit i2s (0->0, 1->1, -1->2), MSB first, zero-padded.
"""
from __future__ import annotations

import hashlib
import os
import sys

RATE = 0.05
POOL_HELD = True
MINT = False
SOCKET = False
LAYER_ONE = False
FETCH = False
UE5_LAUNCH = False
DOWNLOAD = False
MODEL_PULL = False
BIND = "127.0.0.1"
WATTS_MIN = 80
ENV_UE5 = "JUNIOR_UE5"
ENV_WATTS = "JUNIOR_WATTS"
CLOSE = "sha256(prev || pack || text)[:16]"
GENESIS = "0" * 16
ROADMAP_ITEM = "UE5 launched \u2014 JUNIOR_UE5=1 and watts>=80. Default FrameForge2D. os_route.launch false until then."
DAY = "2026-12-22"
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
DEFAULT_SURFACE = "FrameForge2D"
SEAL_TAG = "local_default_surface_seal_20261222"

_ROLES = {
    "Home": "launch gate stays false",
    "OSai": "reads watts and JUNIOR_UE5",
    "FieldCore": "jsonl intent",
    "Flagstaff": "6-vote AND",
    "JuniorLLM": "bitnet consumer",
}
_TRITS = {
    "Home": (1, -1, 0, 1),
    "OSai": (0, 1, 1, -1),
    "FieldCore": (-1, 0, 1, 0, 1),
    "Flagstaff": (1, 0, 1, -1, 0, 1),
    "JuniorLLM": (0, -1, 1, 1, -1),
}

_ENC = {0: 0, 1: 1, -1: 2}
_DEC = {0: 0, 1: 1, 2: -1}


def pack(trits) -> bytes:
    """Balanced trits as 2-bit i2s codes, MSB first, zero-padded."""
    acc = bits = 0
    out = bytearray()
    for t in trits:
        if t not in _ENC:
            raise ValueError("trit must be -1, 0 or 1")
        acc = (acc << 2) | _ENC[t]
        bits += 2
        if bits == 8:
            out.append(acc)
            acc = bits = 0
    if bits:
        out.append(acc << (8 - bits))
    return bytes(out)


def unpack(data: bytes, n: int) -> list[int]:
    out = []
    for b in data:
        for s in (6, 4, 2, 0):
            out.append(_DEC[(b >> s) & 3])
    return out[:n]


def side_commit(prev: str, pk: bytes, text: str) -> str:
    """sha256(prev || pack || text)[:16]."""
    return hashlib.sha256(prev.encode() + pk + text.encode()).hexdigest()[:16]


def gate_state(env=None) -> dict:
    """Local probe only. Gate stays false. Never launches UE5. Default surface sealed."""
    env = os.environ if env is None else env
    ue5_raw = (env.get(ENV_UE5) or "").strip()
    watts_raw = (env.get(ENV_WATTS) or "").strip()
    try:
        watts = float(watts_raw) if watts_raw else 0.0
    except ValueError:
        watts = 0.0
    ue5_set = ue5_raw == "1"
    watts_ok = watts >= WATTS_MIN
    launch = False  # always false; gate stays closed
    return {
        "env_ue5": ENV_UE5,
        "env_watts": ENV_WATTS,
        "ue5_set": ue5_set,
        "watts": watts,
        "watts_ok": watts_ok,
        "launch": launch,
        "reason": "gate stays false until JUNIOR_UE5=1 and watts>=80; default FrameForge2D",
        "ue5_boot": False,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "default_surface": DEFAULT_SURFACE,
        "seal": SEAL_TAG,
    }


def port_map(state: dict) -> dict:
    return {
        "ue5_gate": {
            "launch": state["launch"],
            "bind": BIND,
            "watts_min": WATTS_MIN,
            "ready": False,
            "socket": SOCKET,
            "role": "UE5 launch gate stays false",
            "default": DEFAULT_SURFACE,
            "seal": SEAL_TAG,
        },
        **{p: {"role": _ROLES[p], "bind": BIND, "socket": SOCKET} for p in PORTS},
    }


def _tag(port: str, state: dict) -> str:
    return (
        f"ue5-gate:{DAY}:{port}:{_ROLES[port]}:launch={state['launch']}:"
        f"watts={state['watts']}:ue5={state['ue5_set']}:rate={RATE}:boot=False:"
        f"default={DEFAULT_SURFACE}:seal={SEAL_TAG}"
    )


def build_chain(links, prev: str = GENESIS) -> list[dict]:
    out = []
    for trits, text in links:
        c = side_commit(prev, pack(trits), text)
        out.append({"prev": prev, "trits": list(trits), "text": text, "commit": c})
        prev = c
    return out


def verify_chain(chain, prev: str = GENESIS) -> dict:
    for i, link in enumerate(chain):
        if link["prev"] != prev:
            return {"ok": False, "at": i, "reason": "prev"}
        if side_commit(prev, pack(link["trits"]), link["text"]) != link["commit"]:
            return {"ok": False, "at": i, "reason": "commit"}
        prev = link["commit"]
    return {"ok": True, "n": len(chain), "tip": prev}


def handshake_check(env=None) -> dict:
    st = gate_state(env)
    pm = port_map(st)
    chain = build_chain((_TRITS[p], _tag(p, st)) for p in PORTS)
    v = verify_chain(chain)
    return {
        "ok": v["ok"] and len(chain) == len(PORTS),
        "roadmap_item": ROADMAP_ITEM,
        "day": DAY,
        "gate": st,
        "ports": list(PORTS),
        "chain": chain,
        "tip": v.get("tip"),
        "close": CLOSE,
        "launch": st["launch"],
        "default_surface": DEFAULT_SURFACE,
        "seal": SEAL_TAG,
    }


def self_check() -> dict:
    assert BIND == "127.0.0.1"
    assert WATTS_MIN == 80
    assert not (MINT or SOCKET or LAYER_ONE or FETCH or UE5_LAUNCH or DOWNLOAD or MODEL_PULL)
    assert RATE == 0.05
    assert POOL_HELD
    assert "JUNIOR_UE5=1 and watts>=80" in ROADMAP_ITEM
    assert "false until then" in ROADMAP_ITEM
    assert DEFAULT_SURFACE == "FrameForge2D"
    for p in PORTS:
        t = list(_TRITS[p])
        assert unpack(pack(t), len(t)) == t

    # default: gate false, surface sealed
    live = handshake_check({})
    assert live["ok"] and live["launch"] is False
    assert live["gate"]["launch"] is False
    assert live["gate"]["ue5_boot"] is False
    assert live["default_surface"] == DEFAULT_SURFACE
    assert live["seal"] == SEAL_TAG
    assert live["gate"]["seal"] == SEAL_TAG

    # even if env set high, gate stays false (no UE boot)
    high = handshake_check({ENV_UE5: "1", ENV_WATTS: "120"})
    assert high["ok"] and high["launch"] is False
    assert high["gate"]["watts_ok"] is True and high["gate"]["ue5_set"] is True
    assert high["gate"]["launch"] is False
    assert high["default_surface"] == DEFAULT_SURFACE

    low = handshake_check({ENV_UE5: "1", ENV_WATTS: "40"})
    assert low["launch"] is False and low["gate"]["watts_ok"] is False

    for hs in (live, high, low):
        assert all(f"rate={RATE}" in r["text"] for r in hs["chain"])
        assert all("boot=False" in r["text"] for r in hs["chain"])
        assert all("launch=False" in r["text"] for r in hs["chain"])
        assert all(f"default={DEFAULT_SURFACE}" in r["text"] for r in hs["chain"])
        assert all(f"seal={SEAL_TAG}" in r["text"] for r in hs["chain"])
        assert len(hs["tip"]) == 16
        assert verify_chain(hs["chain"])["ok"]

    # tamper detection
    t = [dict(r) for r in high["chain"]]
    t[1]["text"] = t[1]["text"].replace("launch=False", "launch=True")
    assert verify_chain(t) == {"ok": False, "at": 1, "reason": "commit"}

    return {
        "ok": True,
        "roadmap_item": ROADMAP_ITEM,
        "day": DAY,
        "rate": RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "close": CLOSE,
        "tip": live["tip"],
        "launch": False,
        "default_surface": DEFAULT_SURFACE,
        "seal": SEAL_TAG,
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv or len(sys.argv) == 1:
        result = self_check()
        print(result)
        if not result.get("ok"):
            sys.exit(1)
    else:
        print(handshake_check())
