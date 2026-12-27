#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Compressed JuniorOmega Spatial Job Validator & Dry-Run G-Code Toolpath Rail.

Distills JuniorOmega (omega_orchestrator.py, cad/interop_engine.py, fabrication/gcode_generator.py)
into a pure stdlib offline junior://omega/job rail.
Hard Invariants: launch=False (never spawns Blender/UE5), no network, loopback only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from typing import Any, Dict, List, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
ALLOWED_OMEGA_JOBS = ("dash-viewport", "gaia-spine", "terrain-obj", "agi-capsule")
LAUNCH_ALLOWED = False


def validate_omega_job(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a junior://omega/job payload strictly offline."""
    errors: List[str] = []
    job_kind = str(spec.get("kind", ""))
    if job_kind not in ALLOWED_OMEGA_JOBS:
        errors.append(f"invalid_job_kind:{job_kind}")
    if spec.get("schema") not in (None, "junior://omega/job"):
        errors.append("invalid_schema")
    if spec.get("launch", False) is not False:
        errors.append("launch_must_be_false")
    if spec.get("ue5_launch", False) is not False:
        errors.append("ue5_launch_must_be_false")
    verts = spec.get("vertices") or []
    if verts and (not isinstance(verts, list) or len(verts) < 3):
        errors.append("vertices_requires_at_least_3_points")
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "schema": "junior://omega/job",
        "kind": job_kind,
        "launch": LAUNCH_ALLOWED,
    }


def plan_dryrun_gcode(
    vertices: Sequence[Tuple[float, float, float]],
    safe_z: float = 5.0,
    feed_mm_min: int = 600,
) -> Dict[str, Any]:
    """Produce deterministic dry-run G-code toolpath lines without writing or driving hardware."""
    if not vertices:
        return {"ok": False, "error": "empty_vertices", "lines": [], "bounds": {}}
    xs = [float(v[0]) for v in vertices]
    ys = [float(v[1]) for v in vertices]
    zs = [float(v[2]) for v in vertices]
    bounds = {
        "min": [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)],
        "max": [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)],
    }
    lines = [
        "; JuniorOmega Dry-Run G-Code (goldend-osai-omega/1, hardware=off)",
        "G21 ; mm",
        "G90 ; absolute",
        f"G0 Z{safe_z:.2f}",
    ]
    for idx, (x, y, z) in enumerate(vertices[:64]):
        cmd = "G0" if idx == 0 else f"G1 F{int(feed_mm_min)}"
        lines.append(f"{cmd} X{float(x):.3f} Y{float(y):.3f} Z{float(z):.3f}")
    lines.append(f"G0 Z{safe_z:.2f}")
    lines.append("M2 ; dry-run end")
    gcode_bytes = "\n".join(lines).encode("utf-8")
    return {
        "ok": True,
        "launch": LAUNCH_ALLOWED,
        "line_count": len(lines),
        "bounds": bounds,
        "gcode_sha256": hashlib.sha256(gcode_bytes).hexdigest(),
        "lines": lines,
    }


def run_job(spec: Dict[str, Any], prev_tip: str = "037a6f0") -> Dict[str, Any]:
    val = validate_omega_job(spec)
    if not val["ok"]:
        return {"protocol": PROTOCOL, "ok": False, "validation": val, "close": ""}
    verts = spec.get("vertices") or [(0.0, 0.0, 0.0), (12.0, 0.0, 0.5), (12.0, 8.0, 1.0), (0.0, 8.0, 0.2)]
    gc = plan_dryrun_gcode(verts)
    note = (
        f"receipt: omega_spatial_rail | kind={val['kind']} | lines={gc['line_count']} "
        f"| gcode_sha={gc['gcode_sha256'][:12]} | launch=false | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(gc["gcode_sha256"][:16]))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "ok": True,
        "validation": val,
        "gcode": {k: v for k, v in gc.items() if k != "lines"},
        "sample_lines": gc["lines"][:6],
        "note": note,
        "close": h.hexdigest()[:16],
    }


def selftest() -> Dict[str, Any]:
    ok_res = run_job(
        {
            "schema": "junior://omega/job",
            "kind": "terrain-obj",
            "launch": False,
            "vertices": [(0.0, 0.0, 0.0), (10.0, 0.0, 1.2), (10.0, 10.0, 2.4), (0.0, 10.0, 0.6)],
        }
    )
    assert ok_res["ok"] and ok_res["validation"]["launch"] is False
    bad_res = run_job({"schema": "junior://omega/job", "kind": "unknown-job"})
    assert bad_res["ok"] is False
    bad_launch = run_job({"schema": "junior://omega/job", "kind": "agi-capsule", "launch": True})
    assert bad_launch["ok"] is False
    ok_res["selftest"] = "PASS"
    return ok_res


def gaia_receipt(signal: str = "omega_spatial_rail JuniorOmega spatial dry-run job rail",
                 prev: str = "0" * 16) -> Dict[str, Any]:
    """Canonical Gaia bridge receipt (additive; no existing behavior changed).

    Deterministic pass per ports/workflows/tri_pack_bridge.py:
    text_to_fieldcore_vec -> Winsor-P95 junior_absmean I2_S pack ->
    canonical_close(prev, pack_hex, structured note). Protocol
    goldend-osai-omega/1, rate 0.05, loopback only; flags
    mint/socket/fetch/model_pull/ue5_launch stay False (hash-seal only,
    no network, no model pull, no UE5 launch).
    """
    from pathlib import Path as _Path

    _root = str(_Path(__file__).resolve().parents[2])
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from brain.gaia_bus import (  # noqa: E402
        BIND_HOST as _BIND_HOST,
        FLAGS as _FLAGS,
        PROTOCOL as _PROTOCOL,
        RATE as _RATE,
        canonical_close,
        junior_absmean,
        text_to_fieldcore_vec,
    )

    assert _PROTOCOL == "goldend-osai-omega/1" and _RATE == 0.05
    assert _BIND_HOST == "127.0.0.1"
    pack = junior_absmean(text_to_fieldcore_vec(signal))
    note = (f"gaia_receipt omega_spatial_rail i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "omega_spatial_rail",
        "rate": _RATE,
        "bind_host": _BIND_HOST,
        "flags": flags,
        "pack": {"i2s_hex": pack["i2s_hex"], "scale": pack["scale"],
                 "energy": pack["energy"], "active": pack["active"],
                 "n": pack["n"], "tier": pack["tier"]},
        "prev": prev,
        "note": note,
        "close": canonical_close(prev, pack["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
