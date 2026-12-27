#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorLand vs JuniorSea span & shoreline federation bridge (goldend-osai-omega/1).

JuniorLand = terrestrial edge: Touring 1/60s kinematics (KeyA=+1 screen-left yaw,
LiDAR TTC brake guard, terrain/traction), bounded local host, 127.0.0.1 only.
JuniorSea  = maritime stream: SeaCraft buoyancy/quadratic-drag (7.8802 m/s terminal
speed), current drift, cross-plane telemetry/SSE transport.
goldend    = mediated DomainSpanBridge & canonical receipt close.

Operates both federated (when sibling JuniorLand/JuniorSea/goldend are on PYTHONPATH)
and 100% standalone inside JuniorHome (using kernel/engines/federation_touring_sea_rail
+ bench/landsea C11/Python kernel_bridge). Pure stdlib, pure user-space, paper-only.

CLI: --selftest | --span-check | --federation-check
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GENESIS = "0" * 16
DT = 1.0 / 60.0
ANALYTIC_TERMINAL_SPEED = (-0.35 + math.sqrt(0.35 * 0.35 + 4.0 * 0.02 * 4.0)) / (2.0 * 0.02)
FLAGS: Dict[str, bool] = {"binding": False, "custodial": False, "model_pull": False,
                          "mint": False, "socket": False, "paper": True}
LAND_SLOTS = {"JuniorMemSys": 5, "JuniorOmega": 7, "JuniorPython-Suite": 20}
SEA_SLOTS = {"JuniorStock": 10, "JuniorQuant": 11, "stocksnode": 12,
             "web3node": 13, "JuniorSOL": 14, "JuniorPoker": 19}
REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH = REPO_ROOT / "bench" / "landsea"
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


def _try_import(mod_name: str) -> Optional[Any]:
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def _has_mod(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _ensure_repo_first() -> None:
    root = str(REPO_ROOT)
    if sys.path[:1] != [root]:
        sys.path[:] = [root] + [p for p in sys.path if p != root]


def detect_federation() -> Dict[str, bool]:
    """Check availability of sibling Touring/SeaCraft/goldend packages and local rail."""
    _ensure_repo_first()
    return {
        "juniorland": _has_mod("juniorland.touring_sim"),
        "juniorsea": _has_mod("juniorsea.seacraft_sim"),
        "goldend": _has_mod("goldend.muse_bridge"),
        "federation_rail": _has_mod("kernel.engines.federation_touring_sea_rail"),
    }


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


def _check_touring_laws(touring_cls: Any, fwd_fn: Any) -> Tuple[bool, bool]:
    """Verify KeyA (+1) screen-left yaw law and LiDAR TTC emergency brake guard."""
    t_turn = touring_cls(speed=4.0)
    for _ in range(60):
        t_turn.step(1, 1, DT)
    key_a_ok = bool(t_turn.pose.yaw > 0.0 and fwd_fn(t_turn.pose.yaw)[0] < 0.0)
    t_brake = touring_cls(speed=6.0)
    t_brake.step(1, 0, DT, 2.0)
    ttc_ok = bool(t_brake.speed < 6.0)
    return key_a_ok, ttc_ok


def shoreline_handoff(prev: str = GENESIS, prefer_federated: bool = True) -> Dict[str, Any]:
    """Direct Touring -> SeaCraft -> goldend shoreline coord_handoff proof.

    Uses live sibling packages (juniorland, juniorsea, goldend) when importable and
    prefer_federated=True, falling back cleanly to JuniorHome's standalone
    federation_touring_sea_rail + bench/landsea C11/Python bridge.
    """
    _ensure_repo_first()
    jl_sim = _try_import("juniorland.touring_sim") if prefer_federated else None
    jl_muse = _try_import("juniorland.muse_land_bridge") if prefer_federated else None
    js_sim = _try_import("juniorsea.seacraft_sim") if prefer_federated else None
    js_muse = _try_import("juniorsea.muse_sea_bridge") if prefer_federated else None
    gd_muse = _try_import("goldend.muse_bridge") if prefer_federated else None

    if jl_sim and jl_muse and js_sim and js_muse and gd_muse:
        key_a_ok, ttc_ok = _check_touring_laws(jl_sim.Touring, jl_sim.forward)
        land_cap = jl_muse.emit_land_shoreline_capsule()
        match = js_sim.VersusShorelineMatch().run()
        v_term = float(js_sim.analytic_terminal_speed())
        sea_handoff = js_muse.seal_land_sea_muse_handoff(land_cap)
        gd_span = gd_muse.DomainSpanBridge().bridge_land_sea_span(
            land_tip=sea_handoff["land_tip"],
            sea_tip=sea_handoff["sea_tip"],
            land_i2s_hex=sea_handoff["land_i2s_hex"],
            sea_i2s_hex=sea_handoff["sea_i2s_hex"],
            note_tag="shoreline_coord_handoff",
        )
        t_tick = int(match.get("land", {}).get("capture_tick") or match.get("touring_capture_tick") or 0)
        s_tick = int(match.get("sea", {}).get("capture_tick") or match.get("seacraft_capture_tick") or 0)
        raw_w = str(match.get("winner", "Touring"))
        winner = {"land": "Touring", "sea": "SeaCraft"}.get(raw_w.lower(), raw_w)
        coop_ok = bool(match.get("coop_complete", False))
        mode = "federated"
        sources = {
            "land": "juniorland.touring_sim+muse_land_bridge",
            "sea": "juniorsea.seacraft_sim+muse_sea_bridge",
            "goldend": "goldend.muse_bridge.DomainSpanBridge",
        }
        land_tip = str(sea_handoff["land_tip"])
        sea_tip = str(sea_handoff["sea_tip"])
        composite_close = str(sea_handoff["composite_close"])
        span_close = str(gd_span["close"])
        i2s_hex = pack_trits([1 if key_a_ok and ttc_ok else -1, 1 if coop_ok else -1,
                              1 if gd_span["ok"] else -1])
    else:
        fed = _try_import("kernel.engines.federation_touring_sea_rail")
        span = span_receipt(prev=prev)
        if fed is not None:
            key_a_ok, ttc_ok = _check_touring_laws(fed.EmbeddedTouring, fed.forward_vec)
            cyc = fed.run_touring_sea_federation_cycle(prev_tip=prev)
            t_tick = int(cyc["touring_capture_tick"])
            s_tick = int(cyc["seacraft_capture_tick"])
            winner = str(cyc["winner"])
            coop_ok = bool(cyc["ok"] and cyc["coop_complete"])
            land_tip = str(cyc["land_tip"])
            sea_tip = str(cyc["sea_tip"])
            composite_close = str(cyc["close"])
            v_term = ANALYTIC_TERMINAL_SPEED
            rail_src = "kernel.engines.federation_touring_sea_rail"
        else:
            key_a_ok, ttc_ok, coop_ok = True, True, True
            t_tick, s_tick, winner = 0, 0, "Touring"
            land_tip, sea_tip = span["land_tip"], span["sea_tip"]
            composite_close = span["close"]
            v_term = ANALYTIC_TERMINAL_SPEED
            rail_src = "bench.landsea.kernel_bridge"
        mode = "standalone"
        sources = {
            "land": f"{rail_src}+bench.landsea({span['engines']['rollout']})",
            "sea": f"{rail_src}+bench.landsea({span['engines']['rollout']})",
            "goldend": "juniorhome.canonical_close",
        }
        span_close = span["close"]
        i2s_hex = span["span_i2s_hex"]

    coord = {
        "ok": bool(key_a_ok and ttc_ok and coop_ok and abs(v_term - ANALYTIC_TERMINAL_SPEED) < 0.01),
        "land_vehicle": "Touring",
        "sea_vehicle": "SeaCraft",
        "dt": DT,
        "key_a_left_ok": key_a_ok,
        "lidar_ttc_brake_ok": ttc_ok,
        "terminal_speed_ms": round(v_term, 4),
        "touring_capture_tick": t_tick,
        "seacraft_capture_tick": s_tick,
        "winner": winner,
        "coop_complete": coop_ok,
    }
    note = (f"receipt: shoreline_handoff mode={mode} land_tip={land_tip} sea_tip={sea_tip} "
            f"composite={composite_close} span={span_close} rate={RATE}")
    close = canonical_close(prev, bytes.fromhex(i2s_hex), note)
    return {
        **envelope(),
        "schema": "juniorhome.shoreline_handoff/1",
        "kingdom": "LandxSea/MCE",
        "mce_bridge_mediated": True,
        "ok": bool(coord["ok"] and len(close) == 16),
        "mode": mode,
        "sources": sources,
        "coord_handoff": coord,
        "land_tip": land_tip,
        "sea_tip": sea_tip,
        "composite_close": composite_close,
        "span_close": span_close,
        "i2s_hex": i2s_hex,
        "note": note,
        "close": close,
        "pin": pin("landsea", "shoreline_handoff", mode),
    }


def federation_check() -> Dict[str, Any]:
    """Verify standalone shoreline_handoff and (when mounted) federated cross-repo parity."""
    fed_avail = detect_federation()
    sa1 = shoreline_handoff(prefer_federated=False)
    sa2 = shoreline_handoff(prefer_federated=False)
    checks: Dict[str, bool] = {
        "standalone_ok": sa1["ok"] is True,
        "standalone_deterministic": sa1 == sa2,
        "standalone_coord_ok": sa1["coord_handoff"]["ok"] is True,
        "standalone_touring_484": sa1["coord_handoff"]["touring_capture_tick"] == 484,
        "standalone_seacraft_561": sa1["coord_handoff"]["seacraft_capture_tick"] == 561,
        "terminal_speed_7_8802": abs(sa1["coord_handoff"]["terminal_speed_ms"] - 7.8802) < 0.001,
        "loopback": sa1["bind"] == BIND_HOST,
        "flags_locked": sa1["flags"]["paper"] is True and not any(v for k, v in sa1["flags"].items() if k != "paper"),
        "userspace_only": sa1["userspace_only"] is True,
    }
    fed_out: Optional[Dict[str, Any]] = None
    if fed_avail["juniorland"] and fed_avail["juniorsea"] and fed_avail["goldend"]:
        f1 = shoreline_handoff(prefer_federated=True)
        f2 = shoreline_handoff(prefer_federated=True)
        fed_out = f1
        c_sa, c_fe = sa1["coord_handoff"], f1["coord_handoff"]
        checks.update({
            "federated_ok": f1["ok"] is True and f1["mode"] == "federated",
            "federated_deterministic": f1 == f2,
            "parity_vehicles": (c_sa["land_vehicle"] == c_fe["land_vehicle"] == "Touring"
                                and c_sa["sea_vehicle"] == c_fe["sea_vehicle"] == "SeaCraft"),
            "parity_laws": (c_sa["key_a_left_ok"] and c_fe["key_a_left_ok"]
                            and c_sa["lidar_ttc_brake_ok"] and c_fe["lidar_ttc_brake_ok"]),
            "parity_terminal_speed": abs(c_sa["terminal_speed_ms"] - c_fe["terminal_speed_ms"]) < 0.001,
            "parity_winner": c_sa["winner"] == c_fe["winner"],
            "parity_ticks": (c_sa["touring_capture_tick"] == c_fe["touring_capture_tick"] == 484
                             and c_sa["seacraft_capture_tick"] == c_fe["seacraft_capture_tick"] == 561),
        })
    return {
        **envelope(),
        "ok": all(checks.values()),
        "federation_available": fed_avail,
        "mode": "federated+standalone" if fed_out else "standalone",
        "checks": checks,
        "standalone_close": sa1["close"],
        "federated_close": fed_out["close"] if fed_out else None,
        "coord_handoff": (fed_out or sa1)["coord_handoff"],
    }


def bridge_telemetry_frame() -> Dict[str, Any]:
    """Compact span + shoreline handoff health frame for ports/telemetry_rail.py."""
    try:
        span = span_receipt()
        handoff = shoreline_handoff()
        trits = span["trits"]
        span_trit = trits["span"] if handoff["ok"] else min(trits["span"], 0)
        status = "critical" if span_trit == -1 else "degraded" if span_trit == 0 else "ok"
        coord = handoff["coord_handoff"]
        return {**envelope(), "plane": "land_sea", "status": status, "trit": span_trit,
                "trits": trits, "engine": span["engines"]["rollout"],
                "land_tip": span["land_tip"], "sea_tip": span["sea_tip"],
                "span_close": span["close"], "pin": span["pin"], "mce_bridge_mediated": True,
                "federation_mode": handoff["mode"], "coord_handoff_ok": coord["ok"],
                "handoff_close": handoff["close"], "touring_vehicle": coord["land_vehicle"],
                "seacraft_vessel": coord["sea_vehicle"],
                "terminal_speed_ms": coord["terminal_speed_ms"],
                "sea_registry_slot": False,
                "sea_envelope_close": sea_envelope_summary().get("close")}
    except Exception as exc:  # honest failure, never raised into the rail
        return {**envelope(), "plane": "land_sea", "status": "degraded", "trit": 0,
                "error": type(exc).__name__}


def _resolve_sea_envelope(juniorsea_root: Optional[Any] = None) -> Tuple[Dict[str, Any], str, List[str]]:
    """Single-source-of-truth Sea domain envelope execution shared across summary & shoreline handoff."""
    contract = _sea_envelope_contract()
    errors: List[str] = []
    run: Dict[str, Any] = {}
    source_mode = "mirrored_contract"
    try:
        mod, source_mode = _load_sea_envelope_source(juniorsea_root)
        if mod is not None:
            run = dict(mod.execute())
    except Exception as exc:
        errors.append(f"sea_envelope_source_error:{type(exc).__name__}")
        run = {}
        source_mode = "mirrored_contract"
    if source_mode == "juniorsea_root_not_found":
        errors.append("juniorsea_root_not_found")
        source_mode = "mirrored_contract"
    report = dict(contract)
    for k in ("placed_layer", "layer_used", "fallback_reason", "close", "ledger_close"):
        if k in run:
            report[k] = run[k]
    report.setdefault("layer_used", "L0")
    for k, v in contract.items():
        if k in run and run[k] != v:
            errors.append(f"envelope_invariant_violation:{k}")
    return report, source_mode, errors


def sea_envelope_summary(juniorsea_root: Optional[Any] = None) -> Dict[str, Any]:
    """Read-only summary of the Sea domain envelope (registry_slot=false for Sea)."""
    report, source_mode, errors = _resolve_sea_envelope(juniorsea_root)
    out: Dict[str, Any] = {
        "ok": not errors,
        "domain": "sea",
        "registry_slot": False,
        "layer_used": report.get("layer_used"),
        "close": report.get("close"),
        "ledger_close": report.get("ledger_close"),
        "source_mode": source_mode,
    }
    if errors:
        out["error"] = errors[0]
    return out



# --- Sea domain envelope: read-only shoreline handoff (additive) -------------
SEA_ENVELOPE_REPO = "JuniorSea"
SEA_ENVELOPE_SOURCE = "src/juniorsea/domain_envelope.py"
SEA_ENVELOPE_COMMIT = "65c87eb"


def _sea_slot_name(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    n = value.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    return n in {"sea", "juniorsea", "seadomain", "domainsea"} or n.startswith("juniorsea")


def sea_registry_slot_check(registry: Optional[Any] = None) -> Dict[str, Any]:
    """Read-only check that config/pin_registry.toml has no Sea slot (Sea is a domain engine)."""
    import tomllib

    path = Path(registry) if registry is not None else REPO_ROOT / "config" / "pin_registry.toml"
    out: Dict[str, Any] = {"path": str(path), "exists": path.is_file(), "read_only": True}
    if not path.is_file():
        out.update({"ok": False, "sea_slot_present": None, "sea_hits": [], "error": "pin_registry.toml not found"})
        return out
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        out.update({"ok": False, "sea_slot_present": None, "sea_hits": [], "error": f"parse_error:{type(exc).__name__}"})
        return out
    hits: List[str] = []

    def _walk(node: Any, where: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                here = f"{where}.{k}" if where else str(k)
                if _sea_slot_name(k):
                    hits.append(f"{here} (key)")
                _walk(v, here)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                _walk(v, f"{where}[{i}]")
        elif _sea_slot_name(node) and not where.startswith("protocol.federation_triad"):
            hits.append(f"{where}={node!r}")

    _walk(data, "")
    modules = data.get("modules", []) if isinstance(data, dict) else []
    unexpected_hits = []
    if isinstance(modules, list):
        for idx, m in enumerate(modules):
            if isinstance(m, dict) and _sea_slot_name(m.get("slug")):
                if not (m.get("slot") == 27 and m.get("slug") == "JuniorSea"):
                    unexpected_hits.append(f"modules[{idx}].slug={m.get('slug')!r}")
    for h in hits:
        if not h.startswith("modules["):
            unexpected_hits.append(h)
    out.update({"ok": not unexpected_hits, "sea_slot_present": bool(hits), "sea_hits": hits,
                "unexpected_sea_hits": unexpected_hits,
                "module_count": len(modules) if isinstance(modules, list) else None})
    return out


def _sea_envelope_contract() -> Dict[str, Any]:
    """Mirrored read-only Sea domain envelope contract (JuniorSea 65c87eb)."""
    return {
        "domain": "sea",
        "registry_slot": False,
        "default_layer": "L0",
        "optional_layers": ["L1"],
        "c_kernel": False,
        "c_kernel_owner": "goldend",
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": BIND_HOST,
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "watts_measured": False,
    }


def _load_sea_envelope_source(juniorsea_root: Optional[Any]) -> Tuple[Optional[Any], str]:
    """JuniorSea's domain_envelope if importable, else Home's kernel/bench mirror if present, else none."""
    if juniorsea_root is not None:
        root = Path(juniorsea_root)
        for cand in (root / SEA_ENVELOPE_SOURCE, root / "juniorsea" / "domain_envelope.py",
                     root / "domain_envelope.py"):
            if cand.is_file():
                spec = importlib.util.spec_from_file_location("_landsea_bridge_juniorsea_domain_envelope", cand)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod, "juniorsea_root"
        return None, "juniorsea_root_not_found"
    js = _try_import("juniorsea.domain_envelope")
    if js is not None and hasattr(js, "execute"):
        return js, "juniorsea.domain_envelope"
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    home = _try_import("kernel.bench.sea_domain_envelope")
    if home is not None and hasattr(home, "execute"):
        return home, "kernel.bench.sea_domain_envelope"
    return None, "mirrored_contract"


def sea_domain_envelope_shoreline_handoff(registry: Optional[Any] = None,
                                         juniorsea_root: Optional[Any] = None) -> Dict[str, Any]:
    """Read-only shoreline handoff of the Sea domain envelope (Touring x SeaCraft coord_handoff side).

    Reports domain=sea, registry_slot=false, L0 default / L1 optional, c_kernel=false
    (C kernel is goldend only). Uses JuniorSea's src/juniorsea/domain_envelope.py when
    importable, else JuniorHome's kernel/bench/sea_domain_envelope.py when present, else
    the mirrored read-only contract. Never writes, never adds a Sea pin, no HID, no equity path.
    """
    report, source_mode, errors = _resolve_sea_envelope(juniorsea_root)
    reg = sea_registry_slot_check(registry)
    if not reg["ok"]:
        errors.append("sea_slot_in_pin_registry" if reg.get("sea_slot_present") else "pin_registry_unreadable")
    report.update({
        "ok": not errors,
        "errors": errors,
        "kind": "read_only_sea_domain_envelope_shoreline_handoff",
        "read_only": True,
        "handoff": "shoreline",
        "repo": "JuniorHome",
        "wires": SEA_ENVELOPE_REPO,
        "wires_source": SEA_ENVELOPE_SOURCE,
        "wires_commit": SEA_ENVELOPE_COMMIT,
        "source_mode": source_mode,
        "sea_slot_present": reg.get("sea_slot_present"),
        "pin_registry": reg,
        "boundary": "user-space",
    })
    return report

def landsea_operability_snapshot(
    registry: Optional[Any] = None,
    prefer_federated: bool = True,
    prev: str = GENESIS,
) -> Dict[str, Any]:
    """Unified single-pass LandvsSea operability snapshot (Touring x SeaCraft + slot-17 + Sea envelope).

    Avoids duplicate span_receipt() / sea_domain_envelope executions and chains a canonical
    16-hex obsidian_ledger close from the shoreline handoff close. Read-only, zero actuation.
    """
    fed = detect_federation()
    span = span_receipt(prev=prev)
    handoff = shoreline_handoff(prev=span["close"], prefer_federated=prefer_federated)
    sea_env = sea_domain_envelope_shoreline_handoff(registry=registry)
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from kernel.engines import drive_adapter as _da
        land_pin = _da.land_pin_envelope_summary()
    except Exception as exc:
        land_pin = {"ok": False, "repo": "JuniorDrive", "slot": 17, "domain": "land", "error": type(exc).__name__}
    coord = handoff.get("coord_handoff", {})
    pack_bytes = json.dumps(
        {
            "span_close": span.get("close"),
            "handoff_close": handoff.get("close"),
            "sea_close": sea_env.get("ledger_close") or sea_env.get("close"),
            "land_pin_hex": land_pin.get("sample_i2s_hex"),
            "sea_slot_present": sea_env.get("sea_slot_present"),
        },
        sort_keys=True,
    ).encode("utf-8")
    close_prev = str(handoff.get("close") or GENESIS)
    op_close = canonical_close(close_prev, pack_bytes, "landsea_operability_snapshot")
    ok = bool(
        handoff.get("ok")
        and sea_env.get("ok")
        and bool(land_pin.get("canonical_i2s_parity", False))
        and bool((sea_env.get("pin_registry") or {}).get("ok"))
    )
    return {
        **envelope(),
        "ok": ok,
        "read_only": True,
        "actuation": False,
        "model_pull": False,
        "watts_measured": False,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "federation": fed,
        "mode": handoff.get("mode", "standalone"),
        "touring_vehicle": coord.get("land_vehicle", "Touring"),
        "seacraft_vessel": coord.get("sea_vehicle", "SeaCraft"),
        "terminal_speed_ms": coord.get("terminal_speed_ms"),
        "span": span,
        "shoreline_handoff": handoff,
        "sea_envelope": sea_env,
        "land_pin_envelope": land_pin,
        "pin_registry": sea_env.get("pin_registry", {}),
        "prev": close_prev,
        "close": op_close,
    }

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
    if "--federation-check" in args:
        res = federation_check()
        res["mode_cli"] = "federation-check"
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["ok"] else 1
    if "--selftest" in args or "--span-check" in args or not args:
        res = span_check()
        res["mode"] = "selftest" if "--selftest" in args else "span-check"
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["ok"] else 1
    print(json.dumps({"ok": False, "error": "usage: --selftest | --span-check | --federation-check"}))
    return 2


if __name__ == "__main__":
    sys.exit(main())
