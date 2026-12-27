"""Asahi MLX probe handshake — ROADMAP #4 Asahi MLX: probe only from automations.

Advances JuniorHome docs/ROADMAP.md item 4 (Asahi MLX). Pure in-process
handshake + port map between Home, OSai, FieldCore, Flagstaff and JuniorLLM.
The probe is honest: by default it measures this host (platform, device-tree
model, DRM driver names, mlx find_spec) and reports absent on non-Asahi /
non-MLX hosts; callers may inject facts instead. It never imports mlx,
never pulls a model,
never opens a socket, never fetches, never runs a subprocess, never boots UE.
A probe only counts when origin == "automation" and the operator opted in.

Existing path: opt-in, AntiCon, one trit pack, base rate 0.05, pool held,
mint false, socket false, fetch false, layer_one false, ue5_launch false,
bind 127.0.0.1 only. Rate is a constant; no poll sets it.
Close rule: sha256(prev || pack || text)[:16], balanced trits packed as
2-bit codes (0->0, 1->1, -1->2), MSB first, zero-padded. Stdlib only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import platform
import sys

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL_HELD = True
MINT = False
SOCKET = False
FETCH = False
LAYER_ONE = False
UE5_LAUNCH = False
MODEL_PULL = False
MLX_IMPORT = False
BIND = "127.0.0.1"
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
CLOSE = "sha256(prev || pack || text)[:16]"
GENESIS = "0" * 16
ROADMAP_ITEM = "Asahi MLX — probe only from automations."
DAY = "2026-10-16"
PROBE_ORIGIN = "automation"

_ROLES = {
    "Home": "operator box / rails.linux.backend.probe().asahi",
    "OSai": "agent layer / probe reader",
    "FieldCore": "jsonl intent / probe record",
    "Flagstaff": "6-vote AND / probe gate",
    "JuniorLLM": "goldens junior_osai/goldens/asahi.json",
}
# ONE trit pack for the whole handshake (balanced -1/0/1), reused every link.
TRIT_PACK = (1, 0, -1, 1, 0, -1, 1, 1)

_ENC = {0: 0, 1: 1, -1: 2}
_DEC = {0: 0, 1: 1, 2: -1}

# Injected-facts fallback shape. probe() with no argument measures live
# via live_facts() instead of trusting this all-absent dict.
DEFAULT_FACTS = {
    "origin": PROBE_ORIGIN,
    "asahi": False,
    "soc": "unknown",
    "gpu_driver": False,
    "mlx_present": False,
}


def live_facts() -> dict:
    """Measure this host honestly; absent stays absent. No mlx import."""
    system, machine = platform.system(), platform.machine()
    model = ""
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            with open(path, "rb") as fh:
                model = fh.read().decode("utf-8", "replace").strip("\x00 ").strip()
            if model:
                break
        except OSError:
            pass
    drivers = []
    try:
        for card in sorted(os.listdir("/sys/class/drm")):
            try:
                drivers.append(os.path.basename(os.readlink(f"/sys/class/drm/{card}/device/driver")))
            except OSError:
                pass
    except OSError:
        pass
    apple_silicon = machine in ("arm64", "aarch64") and ("Apple" in model or system == "Darwin")
    asahi = bool(system == "Linux" and machine == "aarch64" and "Apple" in model)
    return {
        "origin": PROBE_ORIGIN,
        "measured": True,
        "system": system,
        "machine": machine,
        "model": model or "unknown",
        "asahi": asahi,
        "apple_silicon": bool(apple_silicon),
        "soc": model or machine or "unknown",
        "gpu_driver": any(d in ("asahi", "apple", "agx") for d in drivers),
        "drm_drivers": drivers,
        "mlx_present": importlib.util.find_spec("mlx") is not None,
    }


def pack(trits) -> bytes:
    """Balanced trits as 2-bit codes, MSB first, zero-padded."""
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


def unpack(data: bytes, n: int) -> list:
    out = []
    for b in data:
        for s in (6, 4, 2, 0):
            out.append(_DEC[(b >> s) & 3])
    return out[:n]


PACK = pack(TRIT_PACK)


def close(prev: str, pk: bytes, text: str) -> str:
    """sha256(prev || pack || text)[:16]."""
    return hashlib.sha256(prev.encode() + pk + text.encode()).hexdigest()[:16]


def anticon(facts: dict) -> dict:
    """AntiCon gate: reject anything that would widen the path."""
    bad = []
    if facts.get("origin") != PROBE_ORIGIN:
        bad.append("origin")
    for k in ("bind",):
        if k in facts and facts[k] != BIND:
            bad.append("bind")
    for k in ("socket", "fetch", "mint", "layer_one", "ue5_launch",
              "model_pull", "mlx_import", "rate_poll"):
        if facts.get(k):
            bad.append(k)
    if "rate" in facts and facts["rate"] != RATE:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def probe(facts: dict | None = None) -> dict:
    """Asahi MLX probe: live-measured by default, injected facts if given."""
    f = live_facts() if facts is None else dict(facts)
    ac = anticon(f)
    ready = bool(f.get("asahi") and f.get("gpu_driver") and f.get("mlx_present"))
    return {
        "opt_in": OPT_IN,
        "anticon": ac,
        "counted": OPT_IN and ac["ok"],
        "origin": f.get("origin"),
        "asahi": bool(f.get("asahi")),
        "soc": f.get("soc", "unknown"),
        "mlx_ready": ready and ac["ok"],
        "measured": bool(f.get("measured")),
        "system": f.get("system", "unknown"),
        "machine": f.get("machine", "unknown"),
        "model": f.get("model", "unknown"),
        "apple_silicon": bool(f.get("apple_silicon")),
        "gpu_driver": bool(f.get("gpu_driver")),
        "mlx_present": bool(f.get("mlx_present")),
        "model_pull": MODEL_PULL,
        "mlx_import": MLX_IMPORT,
    }


def port_map() -> dict:
    """Conceptual loopback port map (never opened)."""
    return {
        p: {"role": _ROLES[p], "bind": BIND, "socket": SOCKET, "fetch": FETCH}
        for p in PORTS
    }


def _text(port: str, pr: dict) -> str:
    return (
        f"asahi-mlx-probe:{DAY}:{port}:{_ROLES[port]}:origin={pr['origin']}:"
        f"counted={pr['counted']}:opt_in={OPT_IN}:anticon={pr['anticon']['ok']}:"
        f"pool_held={POOL_HELD}:mint={MINT}:socket={SOCKET}:fetch={FETCH}:"
        f"layer_one={LAYER_ONE}:ue5_launch={UE5_LAUNCH}:bind={BIND}:rate={RATE}"
    )


def build_chain(texts, prev: str = GENESIS) -> list:
    out = []
    for text in texts:
        c = close(prev, PACK, text)
        out.append({"prev": prev, "text": text, "commit": c})
        prev = c
    return out


def verify_chain(chain, prev: str = GENESIS, pk: bytes = PACK) -> dict:
    for i, link in enumerate(chain):
        if link["prev"] != prev:
            return {"ok": False, "at": i, "reason": "prev"}
        if close(prev, pk, link["text"]) != link["commit"]:
            return {"ok": False, "at": i, "reason": "commit"}
        prev = link["commit"]
    return {"ok": True, "n": len(chain), "tip": prev}


def handshake_check(facts: dict | None = None) -> dict:
    pr = probe(facts)
    chain = build_chain(_text(p, pr) for p in PORTS)
    v = verify_chain(chain)
    return {
        "ok": v["ok"] and len(chain) == len(PORTS) and pr["counted"],
        "roadmap_item": ROADMAP_ITEM,
        "day": DAY,
        "ports": list(PORTS),
        "probe": pr,
        "chain": chain,
        "tip": v.get("tip"),
        "close": CLOSE,
    }


def self_check() -> dict:
    assert RATE == 0.05
    assert OPT_IN and ANTICON and POOL_HELD
    assert not (MINT or SOCKET or FETCH or LAYER_ONE or UE5_LAUNCH)
    assert not (MODEL_PULL or MLX_IMPORT)
    assert BIND == "127.0.0.1"
    assert "Asahi MLX" in ROADMAP_ITEM and "automations" in ROADMAP_ITEM
    assert "mlx" not in sys.modules or MLX_IMPORT is False
    assert unpack(PACK, len(TRIT_PACK)) == list(TRIT_PACK)
    for p, v in port_map().items():
        assert v["bind"] == BIND and v["socket"] is False and v["fetch"] is False
    c0 = close(GENESIS, PACK, "x")
    assert c0 == hashlib.sha256(GENESIS.encode() + PACK + b"x").hexdigest()[:16]
    hs = handshake_check()
    assert hs["ok"] and hs["ports"] == list(PORTS)
    assert all(f"rate={RATE}" in r["text"] for r in hs["chain"])
    assert all(f"bind={BIND}" in r["text"] for r in hs["chain"])
    assert all("pool_held=True" in r["text"] for r in hs["chain"])
    assert len(hs["tip"]) == 16
    live = probe()
    assert live["measured"] is True and live["counted"] is True
    assert live["system"] == platform.system() and live["machine"] == platform.machine()
    if live["system"] != "Linux" or live["machine"] != "aarch64":
        assert live["asahi"] is False and live["mlx_ready"] is False
    assert live["mlx_present"] == (importlib.util.find_spec("mlx") is not None)
    # manual (non-automation) probe is not counted
    assert probe({"origin": "manual"})["counted"] is False
    # AntiCon rejects widening attempts
    for k, v in (("socket", True), ("fetch", True), ("mint", True),
                 ("model_pull", True), ("ue5_launch", True), ("rate_poll", True),
                 ("rate", 0.5), ("bind", "0.0.0.0")):
        f = dict(DEFAULT_FACTS, **{k: v})
        assert anticon(f)["ok"] is False, k
        assert handshake_check(f)["ok"] is False, k
    # tamper detection
    bad = [dict(r) for r in hs["chain"]]
    bad[2]["text"] = bad[2]["text"].replace("FieldCore", "FieldC0re")
    assert verify_chain(bad) == {"ok": False, "at": 2, "reason": "commit"}
    assert verify_chain(hs["chain"], pk=pack((0,) * len(TRIT_PACK)))["ok"] is False
    return {
        "ok": True,
        "roadmap_item": ROADMAP_ITEM,
        "day": DAY,
        "rate": RATE,
        "close": CLOSE,
        "bind": BIND,
        "opt_in": OPT_IN,
        "anticon": ANTICON,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "fetch": FETCH,
        "layer_one": LAYER_ONE,
        "ue5_launch": UE5_LAUNCH,
        "ports": list(PORTS),
        "tip": hs["tip"],
    }


if __name__ == "__main__":
    try:
        print(self_check())
    except AssertionError as e:
        print({"ok": False, "error": repr(e)})
        sys.exit(1)
    sys.exit(0)
