#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorLand vs JuniorSea span bridge for JuniorHome (goldend-osai-omega/1).

JuniorLand = terrestrial edge: JuniorLandTouring over terrain/traction, bounded
local host, deterministic receipts, 127.0.0.1 only.
JuniorSea  = maritime stream: SeaCraft fluid drift/buoyancy, cross-plane
telemetry/SSE transport.

Rollouts use bench/landsea kernel_bridge: the C11 liblandsea_kernel.so when it
is compiled and loadable, otherwise the Python sim.py reference; the engine is
labelled honestly ("c11" or "python"). Terrain/traction is Python-only
(land_terrain.py); the C11 kernel has no terrain model.

Crossings between kingdoms are always mediated by this bridge (MCE span).
Pure stdlib, pure user-space, paper-only, no network.

CLI: --selftest | --span-check
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GENESIS = "0" * 16
FLAGS: Dict[str, bool] = {"binding": False, "custodial": False, "model_pull": False,
                          "mint": False, "socket": False, "paper": True}
LAND_SLOTS = {"JuniorMemSys-Suite": 5, "JuniorOmega": 7, "JuniorPython-Suite": 20}
SEA_SLOTS = {"JuniorStock": 10, "JuniorQuant": 11, "stocksnode": 12,
             "web3node": 13, "JuniorSOL": 14, "JuniorPoker": 19}
BENCH = Path(__file__).resolve().parents[1] / "bench" / "landsea"
# Deterministic mixed trit script: (throttle, steer).
SCRIPT: Tuple[Tuple[int, int], ...] = tuple(
    (1, 0) if i % 30 < 18 else (1, 1) if i % 30 < 24 else (0, -1) for i in range(120))

_mods: Dict[str, Any] = {}


def _bench(name: str) -> Any:
    if name not in _mods:
        if str(BENCH) not in sys.path:
            sys.path.insert(0, str(BENCH))
        spec = importlib.util.spec_from_file_location("jh_landsea_" + name, BENCH / (name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        _mods[name] = mod
    return _mods[name]


def pin(domain: str, name: str, relation: str) -> str:
    return hashlib.sha256(f"{domain}|{name}|{relation}".encode()).hexdigest()[:16]


def canonical_close(prev: str, pack: bytes, note: str) -> str:
    return hashlib.sha256(prev.encode() + pack + note.encode()).hexdigest()[:16]


def pack_trits(trits: Sequence[int]) -> str:
    """Gaia I2_S LSB-first: 0->00, +1->01, -1->10."""
    enc = {0: 0, 1: 1, -1: 2}
    vals = [int(t) for t in trits]
    if any(v not in enc for v in vals):
        raise ValueError("trit must be in {-1, 0, +1}")
    vals += [0] * ((4 - len(vals) % 4) % 4)
    out = bytearray(len(vals) // 4)
    for i, v in enumerate(vals):
        out[i >> 2] |= enc[v] << (2 * (i & 3))
    return bytes(out).hex()


def envelope() -> Dict[str, Any]:
    return {"protocol": PROTOCOL, "rate": RATE, "bind": BIND_HOST, "bind_host": BIND_HOST,
            "userspace_only": True, "paper_only": True, "flags": dict(FLAGS)}


def require_loopback(host: str) -> str:
    if host != BIND_HOST:
        raise ValueError(f"landsea bridge binds {BIND_HOST} only, refused host {host!r}")
    return host


def _script(throttle: Optional[Sequence[int]], steer: Optional[Sequence[int]],
            ticks: int) -> Tuple[List[int], List[int]]:
    if throttle is None and steer is None:
        pairs = [SCRIPT[i % len(SCRIPT)] for i in range(max(1, int(ticks)))]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    th, st = list(throttle or []), list(steer or [])
    if len(th) != len(st) or not th:
        raise ValueError("throttle and steer must be equal-length non-empty trit scripts")
    if any(v not in (-1, 0, 1) for v in th + st):
        raise ValueError("trit inputs only")
    return [int(v) for v in th], [int(v) for v in st]


def _round(state: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: round(float(state[k]), 6) for k in ("x", "y", "z", "yaw", "speed", "vy")}
    out["step_count"] = int(state["step_count"])
    return out


def _receipt(kingdom: str, body: Dict[str, Any], trits: Sequence[int], prev: str) -> Dict[str, Any]:
    i2s = pack_trits(trits)
    note = f"receipt: landsea_bridge {kingdom.lower()} " + json.dumps(body, sort_keys=True, separators=(",", ":"))
    return {**envelope(), "kingdom": kingdom, "prev": prev, "trits": list(trits), "i2s_hex": i2s,
            "note": note, "close": canonical_close(prev, bytes.fromhex(i2s), note),
            "pin": pin("landsea", kingdom.lower(), "span"), **body}


def land_step(throttle: Optional[Sequence[int]] = None, steer: Optional[Sequence[int]] = None,
              ticks: int = 120, prev: str = GENESIS) -> Dict[str, Any]:
    """JuniorLand: flat Touring rollout (C11 when available) + terrain/traction pass."""
    th, st = _script(throttle, steer, ticks)
    flat = _bench("kernel_bridge").rollout("land", th, st)
    lt = _bench("land_terrain")
    rover = lt.JuniorLandTouringTerrain()
    for t, s in zip(th, st):
        rover.step(t, s)
    sens = rover.sensors()
    mu = float(sens["traction_mu"])
    slip = int(rover.slip_ticks)
    trit = 1 if mu >= 0.7 and slip == 0 else 0 if mu >= 0.5 else -1
    body = {
        "vehicle": "JuniorLandTouring",
        "edge": "bounded_local_host",
        "engine": flat["engine"],
        "terrain_engine": "python",
        "flat_final": _round(flat),
        "terrain_final": {**rover.pose.as_dict(), "speed": round(rover.speed, 6),
                          "step_count": rover.step_count},
        "traction_mu": round(mu, 6),
        "grade": sens["grade"],
        "slip_ticks": slip,
        "obstacle_trit": int(sens["obstacle_trit"]),
        "slots": dict(LAND_SLOTS),
    }
    return _receipt("Land", body, [trit, -1 if sens["obstacle_trit"] else 1], prev)


def sea_step(throttle: Optional[Sequence[int]] = None, steer: Optional[Sequence[int]] = None,
             ticks: int = 120, current: Tuple[float, float] = (0.0, 0.0), y0: float = 0.8,
             prev: str = GENESIS) -> Dict[str, Any]:
    """JuniorSea: SeaCraft rollout with current drift and buoyancy (C11 when available)."""
    th, st = _script(throttle, steer, ticks)
    fin = _bench("kernel_bridge").rollout("sea", th, st, current=tuple(current), y0=float(y0))
    y, vy = float(fin["y"]), float(fin["vy"])
    buoy = 1 if abs(y) < 0.05 and abs(vy) < 0.05 else 0 if abs(y) < 0.5 else -1
    drift = (float(current[0]) ** 2 + float(current[1]) ** 2) ** 0.5
    drift_trit = 1 if drift == 0 else 0 if drift <= 0.5 else -1
    body = {
        "vessel": "SeaCraft",
        "transport": "telemetry_sse_stream",
        "engine": fin["engine"],
        "final": _round(fin),
        "current": [float(current[0]), float(current[1])],
        "y0": float(y0),
        "buoyancy_offset": round(y, 6),
        "buoyancy_trit": buoy,
        "drift_trit": drift_trit,
        "slots": dict(SEA_SLOTS),
    }
    return _receipt("Sea", body, [buoy, drift_trit], prev)


def span_receipt(prev: str = GENESIS) -> Dict[str, Any]:
    """Mediated JuniorLand <-> JuniorSea span receipt (goldend DomainSpanBridge shape)."""
    land = land_step(prev=prev)
    sea = sea_step(prev=land["close"])
    combined = bytes.fromhex(land["i2s_hex"]) + bytes.fromhex(sea["i2s_hex"])
    span_prev = canonical_close(land["close"], sea["close"].encode(), "land_sea_pair")
    note = (f"receipt: goldend_span shoreline_span land={land['close']} sea={sea['close']} "
            f"profile=muse-4b-b158-i2s rate={RATE}")
    lt, s_t = land["trits"][0], min(sea["trits"])
    span_trit = -1 if -1 in (lt, s_t) else 0 if 0 in (lt, s_t) else 1
    return {
        **envelope(),
        "schema": "juniorhome.landsea_span/1",
        "kingdom": "LandxSea/MCE",
        "mce_bridge_mediated": True,
        "land_tip": land["close"],
        "sea_tip": sea["close"],
        "land": land,
        "sea": sea,
        "land_slots": sorted(LAND_SLOTS),
        "sea_slots": sorted(SEA_SLOTS),
        "engines": {"rollout": land["engine"], "terrain": "python"},
        "trits": {"land": lt, "sea": s_t, "span": span_trit},
        "span_i2s_hex": pack_trits([lt, s_t, span_trit]),
        "note": note,
        "close": canonical_close(span_prev, combined, note),
        "pin": pin("landsea", "span", "land_x_sea"),
    }


def bridge_telemetry_frame() -> Dict[str, Any]:
    """Compact span health frame for ports/telemetry_rail.py."""
    try:
        span = span_receipt()
        trits = span["trits"]
        status = "critical" if trits["span"] == -1 else "degraded" if trits["span"] == 0 else "ok"
        return {**envelope(), "plane": "land_sea", "status": status, "trit": trits["span"],
                "trits": trits, "engine": span["engines"]["rollout"],
                "land_tip": span["land_tip"], "sea_tip": span["sea_tip"],
                "span_close": span["close"], "pin": span["pin"], "mce_bridge_mediated": True}
    except Exception as exc:  # honest failure, never raised into the rail
        return {**envelope(), "plane": "land_sea", "status": "degraded", "trit": 0,
                "error": type(exc).__name__}


def span_check() -> Dict[str, Any]:
    a, b = span_receipt(), span_receipt()
    kb = _bench("kernel_bridge")
    th, st = _script(None, None, 120)
    checks = {
        "deterministic": a == b,
        "close_len_16": len(a["close"]) == 16,
        "pin_formula": a["pin"] == hashlib.sha256(b"landsea|span|land_x_sea").hexdigest()[:16],
        "land_is_land": a["land"]["kingdom"] == "Land" and a["land"]["vehicle"] == "JuniorLandTouring",
        "sea_is_sea": a["sea"]["kingdom"] == "Sea" and a["sea"]["vessel"] == "SeaCraft",
        "mediated": a["mce_bridge_mediated"] is True,
        "loopback": a["bind"] == BIND_HOST,
        "flags_locked": a["flags"]["paper"] is True and not any(v for k, v in a["flags"].items() if k != "paper"),
        "engine_labelled": a["engines"]["rollout"] in ("c11", "python"),
        "land_chain": a["sea"]["prev"] == a["land"]["close"],
    }
    try:
        require_loopback("0.0.0.0")
        checks["rejects_0_0_0_0"] = False
    except ValueError:
        checks["rejects_0_0_0_0"] = True
    # C11 vs Python parity when the accelerator is loaded.
    if kb.lib() is not None:
        ref_l = _bench("sim").JuniorLandTouring()
        for t, s in zip(th, st):
            ref_l.step(t, s)
        c = kb.rollout("land", th, st)
        checks["c11_python_parity"] = c["engine"] == "c11" and max(
            abs(c[k] - getattr(ref_l.pose, k)) for k in ("x", "z", "yaw")) < 1e-9
    return {**envelope(), "ok": all(checks.values()), "checks": checks,
            "engine": a["engines"]["rollout"], "span_close": a["close"], "trits": a["trits"]}


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in args or "--span-check" in args or not args:
        res = span_check()
        res["mode"] = "selftest" if "--selftest" in args else "span-check"
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["ok"] else 1
    print(json.dumps({"ok": False, "error": "usage: --selftest | --span-check"}))
    return 2


if __name__ == "__main__":
    sys.exit(main())
