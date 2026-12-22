#!/usr/bin/env python3
"""i2sd 127.0.0.1:8767 receipt that rejects docker.sock — ROADMAP #3.

Additive working module. Pure in-process. Declarative facts only.
Never opens a socket, never pulls a model, never fetches, never boots UE,
never downloads. Receipt only (userspace 127.0.0.1:8767 seal).
Rejects docker.sock.

Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Stdlib only.
Close rule: sha256(prev || pack || text)[:16].
"""
from __future__ import annotations

import argparse
import hashlib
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
BIND = "127.0.0.1"
PORT = 8767
I2SD = "userspace receipt rejects docker.sock"
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")
CLOSE = "sha256(prev || pack || text)[:16]"
GENESIS = "0" * 16
ROADMAP_ITEM = "i2sd userspace — 127.0.0.1:8767. No docker.sock."
DAY = "2026-12-22"
RECEIPT_ORIGIN = "operator"

_ROLES = {
    "Home": "operator box / i2sd receipt",
    "OSai": "agent layer / i2sd reader",
    "FieldCore": "jsonl intent / i2sd record",
    "Flagstaff": "6-vote AND / i2sd gate",
    "JuniorLLM": "goldens / i2sd suite",
}
TRIT_PACK = (1, 0, -1, 1, 0, -1, 1, 1)

_ENC = {0: 0, 1: 1, -1: 2}
_DEC = {0: 0, 1: 1, 2: -1}

DEFAULT_FACTS = {
    "origin": RECEIPT_ORIGIN,
    "i2sd_receipt": True,
    "rejects_docker_sock": True,
    "bind_ok": True,
    "port": PORT,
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
    """AntiCon gate: reject anything that would widen the path or allow docker.sock."""
    bad = []
    if facts.get("origin") != RECEIPT_ORIGIN:
        bad.append("origin")
    for k in ("bind",):
        if k in facts and facts[k] != BIND:
            bad.append("bind")
    if facts.get("port") not in (None, PORT):
        bad.append("port")
    for k in ("socket", "fetch", "mint", "layer_one", "ue5_launch",
              "model_pull", "rate_poll", "download"):
        if facts.get(k):
            bad.append(k)
    if "rate" in facts and facts["rate"] != RATE:
        bad.append("rate")
    if facts.get("i2sd_receipt") is False:
        bad.append("i2sd_receipt")
    if facts.get("rejects_docker_sock") is False:
        bad.append("rejects_docker_sock")
    if "docker.sock" in str(facts.get("path", "")).lower():
        bad.append("docker.sock")
    return {"ok": not bad, "reject": bad}


def receipt(facts: dict | None = None) -> dict:
    """Declarative i2sd receipt that rejects docker.sock. Reads injected facts only."""
    f = dict(DEFAULT_FACTS if facts is None else facts)
    ac = anticon(f)
    ready = bool(
        f.get("i2sd_receipt")
        and f.get("rejects_docker_sock")
        and f.get("bind_ok")
        and f.get("origin") == RECEIPT_ORIGIN
        and f.get("port") == PORT
    )
    return {
        "opt_in": OPT_IN,
        "anticon": ac,
        "counted": OPT_IN and ac["ok"],
        "origin": f.get("origin"),
        "i2sd_ready": ready and ac["ok"],
        "i2sd": I2SD,
        "rejects_docker_sock": True,
        "model_pull": MODEL_PULL,
        "bind": BIND,
        "port": PORT,
    }


def port_map() -> dict:
    """Conceptual loopback port map (never opened)."""
    return {
        p: {"role": _ROLES[p], "bind": BIND, "socket": SOCKET, "fetch": FETCH}
        for p in PORTS
    }


def _text(port: str, pr: dict) -> str:
    return (
        f"i2sd-receipt:{DAY}:{port}:{_ROLES[port]}:origin={pr['origin']}:"
        f"counted={pr['counted']}:opt_in={OPT_IN}:anticon={pr['anticon']['ok']}:"
        f"pool_held={POOL_HELD}:mint={MINT}:socket={SOCKET}:fetch={FETCH}:"
        f"layer_one={LAYER_ONE}:ue5_launch={UE5_LAUNCH}:bind={BIND}:port={PORT}:rate={RATE}:"
        f"i2sd={I2SD}:rejects_docker_sock={pr['rejects_docker_sock']}"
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
    pr = receipt(facts)
    chain = build_chain(_text(p, pr) for p in PORTS)
    v = verify_chain(chain)
    return {
        "ok": v["ok"] and len(chain) == len(PORTS) and pr["counted"],
        "roadmap_item": ROADMAP_ITEM,
        "day": DAY,
        "ports": list(PORTS),
        "receipt": pr,
        "chain": chain,
        "tip": v.get("tip"),
        "close": CLOSE,
    }


def self_check() -> dict:
    assert RATE == 0.05
    assert OPT_IN and ANTICON and POOL_HELD
    assert not (MINT or SOCKET or FETCH or LAYER_ONE or UE5_LAUNCH)
    assert not MODEL_PULL
    assert BIND == "127.0.0.1"
    assert PORT == 8767
    assert "i2sd" in ROADMAP_ITEM and "8767" in ROADMAP_ITEM and "docker.sock" in ROADMAP_ITEM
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
    assert all(f"i2sd={I2SD}" in r["text"] for r in hs["chain"])
    assert all("rejects_docker_sock=True" in r["text"] for r in hs["chain"])
    assert len(hs["tip"]) == 16
    # non-operator receipt is not counted
    assert receipt({"origin": "manual"})["counted"] is False
    # AntiCon rejects docker.sock and other widening
    for k, v in (("socket", True), ("fetch", True), ("mint", True),
                 ("model_pull", True), ("ue5_launch", True), ("rate_poll", True),
                 ("download", True), ("rate", 0.5), ("bind", "0.0.0.0"),
                 ("i2sd_receipt", False), ("rejects_docker_sock", False),
                 ("port", 9999)):
        f = dict(DEFAULT_FACTS, **{k: v})
        assert anticon(f)["ok"] is False, k
        assert handshake_check(f)["ok"] is False, k
    # docker.sock path reject
    assert anticon(dict(DEFAULT_FACTS, path="/var/run/docker.sock"))["ok"] is False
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
        "port": PORT,
        "i2sd": I2SD,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="i2sd 127.0.0.1:8767 receipt that rejects docker.sock")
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
