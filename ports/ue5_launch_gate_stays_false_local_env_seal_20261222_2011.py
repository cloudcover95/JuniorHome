#!/usr/bin/env python3
"""UE5 launch gate stays false — ROADMAP #5.

Additive working module. Pure in-process. Declarative facts only.
Never opens a socket, never pulls a model, never fetches, never boots UE,
never launches, never reads watts hardware, never downloads.
Launch stays false. Default FrameForge2D. Local env seal.
Rejects docker.sock.

Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only.
Close rule: sha256(prev || pack || text)[:16].
"""
from __future__ import annotations

import argparse
import hashlib
import os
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
OS_ROUTE_LAUNCH = False
BIND = "127.0.0.1"
DEFAULT_ROUTE = "FrameForge2D"
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
CLOSE = "sha256(prev || pack || text)[:16]"
GENESIS = "0" * 16
ROADMAP_ITEM = "UE5 launched — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D. os_route.launch false until then."
DAY = "2026-12-22"
SEAL_ORIGIN = "automations"
ENV_FLAG = "JUNIOR_UE5"
ENV_WATTS = "JUNIOR_WATTS"

_ROLES = {
    "Home": "operator box / ue5 launch gate stays false",
    "OSai": "agent layer / ue5 reader",
    "FieldCore": "jsonl intent / ue5 record",
    "Flagstaff": "6-vote AND / ue5 gate",
    "JuniorLLM": "goldens / ue5 suite",
}
TRIT_PACK = (1, 0, -1, 1, 0, -1, 1, 1)

_ENC = {0: 0, 1: 1, -1: 2}
_DEC = {0: 0, 1: 1, 2: -1}

DEFAULT_FACTS = {
    "origin": SEAL_ORIGIN,
    "ue5_launch": False,
    "os_route_launch": False,
    "default_route": DEFAULT_ROUTE,
    "rejects_docker_sock": True,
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
    """AntiCon gate: reject anything that would widen the path, allow docker.sock, or set launch true."""
    bad = []
    if facts.get("origin") != SEAL_ORIGIN:
        bad.append("origin")
    for k in ("bind",):
        if k in facts and facts[k] != BIND:
            bad.append("bind")
    for k in ("socket", "fetch", "mint", "layer_one", "ue5_launch",
              "os_route_launch", "model_pull", "rate_poll", "download"):
        if facts.get(k):
            bad.append(k)
    if "rate" in facts and facts["rate"] != RATE:
        bad.append("rate")
    if facts.get("default_route") != DEFAULT_ROUTE:
        bad.append("default_route")
    if facts.get("rejects_docker_sock") is False:
        bad.append("rejects_docker_sock")
    if "docker.sock" in str(facts.get("path", "")).lower():
        bad.append("docker.sock")
    # Force launch stays false even if env says otherwise
    if facts.get("ue5_launch") is True or facts.get("os_route_launch") is True:
        bad.append("launch_true")
    return {"ok": not bad, "reject": bad}

def probe(facts: dict | None = None) -> dict:
    """Declarative UE5 launch gate that stays false. Reads injected facts only. Never boots."""
    f = dict(DEFAULT_FACTS if facts is None else facts)
    ac = anticon(f)
    # Always stays false
    launch_stays_false = not f.get("ue5_launch") and not f.get("os_route_launch")
    ready = bool(
        launch_stays_false
        and f.get("default_route") == DEFAULT_ROUTE
        and f.get("rejects_docker_sock")
        and f.get("origin") == SEAL_ORIGIN
    )
    return {
        "opt_in": OPT_IN,
        "anticon": ac,
        "counted": OPT_IN and ac["ok"],
        "origin": f.get("origin"),
        "ue5_launch": False,  # stays false
        "os_route_launch": False,  # stays false
        "default_route": DEFAULT_ROUTE,
        "launch_stays_false": ready and ac["ok"],
        "rejects_docker_sock": True,
        "model_pull": MODEL_PULL,
        "bind": BIND,
    }

def port_map() -> dict:
    """Conceptual loopback port map (never opened)."""
    return {
        p: {"role": _ROLES[p], "bind": BIND, "socket": SOCKET, "fetch": FETCH}
        for p in PORTS
    }

def _text(port: str, pr: dict) -> str:
    return (
        f"ue5-gate-stays-false:{DAY}:{port}:{_ROLES[port]}:origin={pr['origin']}:"
        f"counted={pr['counted']}:opt_in={OPT_IN}:anticon={pr['anticon']['ok']}:"
        f"pool_held={POOL_HELD}:mint={MINT}:socket={SOCKET}:fetch={FETCH}:"
        f"layer_one={LAYER_ONE}:ue5_launch={pr['ue5_launch']}:os_route_launch={pr['os_route_launch']}:"
        f"default_route={pr['default_route']}:bind={BIND}:rate={RATE}:"
        f"launch_stays_false={pr['launch_stays_false']}:rejects_docker_sock={pr['rejects_docker_sock']}"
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
        "ok": v["ok"] and len(chain) == len(PORTS) and pr["counted"] and pr["ue5_launch"] is False and pr["os_route_launch"] is False,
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
    assert not (MINT or SOCKET or FETCH or LAYER_ONE or UE5_LAUNCH or OS_ROUTE_LAUNCH)
    assert not MODEL_PULL
    assert BIND == "127.0.0.1"
    assert DEFAULT_ROUTE == "FrameForge2D"
    assert "UE5 launched" in ROADMAP_ITEM and "os_route.launch false" in ROADMAP_ITEM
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
    assert all("ue5_launch=False" in r["text"] for r in hs["chain"])
    assert all("os_route_launch=False" in r["text"] for r in hs["chain"])
    assert all(f"default_route={DEFAULT_ROUTE}" in r["text"] for r in hs["chain"])
    assert all("launch_stays_false=True" in r["text"] for r in hs["chain"])
    assert all("rejects_docker_sock=True" in r["text"] for r in hs["chain"])
    assert len(hs["tip"]) == 16
    # non-automations is not counted
    assert probe({"origin": "manual"})["counted"] is False
    # AntiCon rejects widening, docker.sock, and any launch true
    for k, v in (("socket", True), ("fetch", True), ("mint", True),
                 ("model_pull", True), ("ue5_launch", True), ("os_route_launch", True),
                 ("rate_poll", True), ("download", True), ("rate", 0.5), ("bind", "0.0.0.0"),
                 ("default_route", "UE5"), ("rejects_docker_sock", False)):
        f = dict(DEFAULT_FACTS, **{k: v})
        assert anticon(f)["ok"] is False, k
        assert handshake_check(f)["ok"] is False, k
    # docker.sock path reject
    assert anticon(dict(DEFAULT_FACTS, path="/var/run/docker.sock"))["ok"] is False
    # even if env would allow, launch stays false
    assert probe(dict(DEFAULT_FACTS, ue5_launch=True))["ue5_launch"] is False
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
        "default_route": DEFAULT_ROUTE,
        "ue5_launch": False,
        "os_route_launch": False,
        "opt_in": OPT_IN,
        "anticon": ANTICON,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "fetch": FETCH,
        "layer_one": LAYER_ONE,
        "ports": list(PORTS),
        "tip": hs["tip"],
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UE5 launch gate stays false local env seal")
    parser.add_argument("--selftest", action="store_true", help="Run self-check and exit")
    args = parser.parse_args(argv)
    if args.selftest or not argv:
        try:
            result = self_check()
            print(result)
            return 0 if result.get("ok") else 1
        except AssertionError as e:
            print({"ok": False, "error": repr(e)})
            return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
