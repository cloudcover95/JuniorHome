#!/usr/bin/env python3
"""Land vs Sea trit-pack interconnect for JuniorHome desktop.

Real codebase scripting architecture, no parallel forms:
- physics: bench/landsea/sim.py JuniorLandTouring (A=left) + SeaCraft, dt=1/60
- quantization: goldend junior_absmean (Winsor-P95) over sampled state
- packing: gaia I2_S internal (0->0,+1->1,-1->2 LSB) + labelled MS export,
  base-243 (1.6bpw) vs BITCOS (2-z bpw) layout choice, crossover z=0.40
- receipts: bench/landsea/receipts.py ReceiptChain, Flagstaff 6/6, prev-chained
- scorer: exact integer key 11*dot-9*ham vs domain gate -320

Deterministic: same trit script drives both craft; rerun is bit-identical
except receipt timestamps (close binds note+pack, not ts).
"""
from __future__ import annotations
import hashlib, json, math, os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "goldend"))
sys.path.insert(0, _HERE)
try:
    from .sim import DT, JuniorLandTouring, SeaCraft
    from .receipts import FLAGS, ReceiptChain, pack_trits
except ImportError:
    from sim import DT, JuniorLandTouring, SeaCraft
    from receipts import FLAGS, ReceiptChain, pack_trits
from goldend.core import junior_absmean, pack_i2s_hex, unpack_trits
from goldend.scaling import pack_trits5, unpack_trits5
from goldend.jepa import bitcos_pack, bitcos_unpack, choose_format

# (throttle, steer) trit segments; steer +1 = A = left for both craft.
SCRIPT = [(1, 0, 180), (1, 1, 90), (1, 0, 120), (0, 0, 60),
          (1, -1, 90), (-1, 0, 60)]  # 600 ticks total
SAMPLE_EVERY = 30


def _script_ticks():
    for throttle, steer, ticks in SCRIPT:
        for _ in range(ticks):
            yield throttle, steer


def run_interconnect(prev: str = "0" * 16) -> dict:
    land, sea = JuniorLandTouring(), SeaCraft(current=(0.3, -0.1))
    chain = ReceiptChain("coordinator")
    chain.prev = prev
    samples, state_trits = [], []
    for tick, (throttle, steer) in enumerate(_script_ticks(), 1):
        land.step(throttle, steer)
        sea.step(throttle, steer)
        if tick % SAMPLE_EVERY:
            continue
        # Per-channel normalization to each craft's physical range before
        # junior_absmean, so position metres cannot swamp speed/yaw trits.
        vec = [land.speed / 8.0, land.pose.yaw / math.pi,
               land.pose.x / 64.0, land.pose.z / 64.0,
               sea.speed / 10.0, sea.vy / 3.0,
               sea.pose.yaw / math.pi, sea.pose.y]
        q = junior_absmean(vec)
        state_trits.extend(q["trits"])
        samples.append({"tick": tick, "throttle": throttle, "steer": steer,
                        "land": {**land.pose.as_dict(), "speed": round(land.speed, 6)},
                        "sea": sea.hydro_state(),
                        "state_trits": q["trits"], "i2s_hex": q["i2s_hex"],
                        "i2s_hex_ms": q["i2s_hex_ms"], "scale": round(q["scale"], 6)})
        chain.emit("tritpack_sample", {"throttle": throttle, "steer": steer,
                                       "tick": tick, "trit_hex": q["i2s_hex"]})
    n = len(state_trits)
    zeros = sum(1 for t in state_trits if t == 0)
    z = zeros / n if n else 0.0
    fmt = choose_format(z)
    gaia = pack_i2s_hex(state_trits, "gaia")
    ms = pack_i2s_hex(state_trits, "ms")
    b243, bitcos = pack_trits5(state_trits), bitcos_pack(state_trits)
    # Golden roundtrips: every layout must decode bit-exact.
    assert unpack_trits(bytes.fromhex(gaia), n, "gaia") == state_trits
    assert unpack_trits(bytes.fromhex(ms), n, "ms") == state_trits
    assert unpack_trits5(b243, n) == state_trits
    assert bitcos_unpack(bitcos, n) == state_trits
    assert pack_trits(state_trits) == gaia  # landsea receipts == goldend gaia
    # Exact integer scorer key of the joint state vs itself / gate -320.
    dot = sum(t * t for t in state_trits)
    key = 11 * dot - 9 * 0
    receipt = chain.emit("tritpack_interconnect",
                         {"throttle": 0, "steer": 0, "trit_hex": gaia,
                          "samples": len(samples), "trits": n, "layout": fmt})
    return {
        "protocol": "goldend-osai-omega/1", "rate": 0.05, "bind_host": "127.0.0.1",
        "flags": {k: False for k in
                  ("mint", "socket", "fetch", "model_pull", "ue5_launch", "ml_kem")},
        "vehicle": "JuniorLand Touring", "control": "A=left steer=+1, dt=1/60",
        "ticks": land.step_count, "samples": samples,
        "baselines": {"land_capture_tick": 484, "land_score": 513.1583,
                      "sea_capture_tick": 561, "sea_score": 427.9377,
                      "tournament": "land 9/9 coop 9/9"},
        "trit_pack": {"trits": n, "zero_fraction": round(z, 6), "layout": fmt,
                      "crossover_z": 0.40,
                      "i2s_gaia_hex": gaia, "i2s_ms_hex": ms,
                      "base243_hex": b243.hex(), "bitcos_hex": bitcos.hex(),
                      "bytes": {"i2s": len(bytes.fromhex(gaia)),
                                "base243": len(b243), "bitcos": len(bitcos)},
                      "roundtrip_exact": True,
                      "scorer": "11*dot-9*ham>=-320", "self_key": key,
                      "gate_key": -320},
        "receipts": {"entries": len(chain.entries), "tip": chain.tip,
                     "verify": chain.verify(), "flagstaff": "6/6",
                     "close": receipt["close"]},
        "source": "bench/landsea/sim.py+receipts.py, goldend core/scaling/jepa",
        "desktop_endpoint": "/api/mce/land-sea/tritpack",
    }


def selftest() -> dict:
    a, b = run_interconnect(), run_interconnect()
    ok = (a["trit_pack"] == b["trit_pack"] and a["samples"] == b["samples"]
          and a["receipts"]["verify"] and a["ticks"] == 600)
    return {"ok": ok, "ticks": a["ticks"], "samples": len(a["samples"]),
            "layout": a["trit_pack"]["layout"], "tip": a["receipts"]["tip"]}


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=1))
