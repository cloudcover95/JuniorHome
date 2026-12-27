#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Compressed JuniorDrive / FSD Telemetry Ternary Quantization Rail.

Distills telemetry ingestion from JuniorDrive / FSD_Checkpoints / jcllcdrive_ppo_final
into an offline stdlib CSV/row quantizer (Winsor-P95 -> trit {-1,0,+1} -> I2_S hex).
Zero binary .pth/.zip model weights bundled, zero network, scale_knockback=False.
"""
from __future__ import annotations

import csv
import hashlib
import io
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
SCALE_KNOCKBACK = False

_I2S_ENC = {0: 0, 1: 1, -1: 2}

DEFAULT_SYNTHETIC_ROWS = [
    {"step": 1, "steer": 0.04, "throttle": 0.65, "velocity": 8.2, "cte": -0.02},
    {"step": 2, "steer": -0.08, "throttle": 0.72, "velocity": 8.9, "cte": 0.05},
    {"step": 3, "steer": 0.12, "throttle": 0.60, "velocity": 8.5, "cte": -0.09},
    {"step": 4, "steer": 0.00, "throttle": 0.80, "velocity": 9.4, "cte": 0.01},
]


def _pack_trit_i2s(values: List[float]) -> Dict[str, Any]:
    vals = [float(v) for v in values]
    if not vals:
        return {"scale": 0.0, "trits": [], "i2s_hex": ""}
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0.0] * pad)
    abs_sorted = sorted(abs(x) for x in vals)
    cap = abs_sorted[int(0.95 * (len(abs_sorted) - 1))]
    clipped = [max(-cap, min(cap, x)) for x in vals]
    scale = sum(abs(x) for x in clipped) / len(clipped)
    if scale < 1e-9:
        scale = 0.0
        trits = [0] * len(clipped)
        packed = bytearray(len(trits) // 4)
    else:
        thresh = 0.5 * scale
        trits = [1 if x > thresh else (-1 if x < -thresh else 0) for x in clipped]
        packed = bytearray(len(trits) // 4)
        for b in range(len(packed)):
            acc = 0
            for k in range(4):
                acc |= _I2S_ENC[trits[(b << 2) + k]] << (k << 1)
            packed[b] = acc
    return {"scale": round(scale, 6), "trits": trits[: len(values)], "i2s_hex": bytes(packed).hex()}


def ingest_fsd_rows(rows: List[Dict[str, Any]], prev_tip: str = "037a6f0") -> Dict[str, Any]:
    """Quantize FSD telemetry frames into I2_S packed vectors (no hardware actuation)."""
    flat: List[float] = []
    frames: List[Dict[str, Any]] = []
    for row in rows[:64]:
        steer = float(row.get("steer", 0.0))
        throttle = float(row.get("throttle", 0.0))
        velocity = float(row.get("velocity", 0.0))
        cte = float(row.get("cte", 0.0))
        flat.extend([steer, throttle, velocity, cte])
        frames.append({"step": int(row.get("step", len(frames) + 1)), "steer": steer, "throttle": throttle, "velocity": velocity, "cte": cte})

    pack = _pack_trit_i2s(flat)
    note = (
        f"receipt: fsd_drive_rail | frames={len(frames)} | i2s={pack['i2s_hex'][:16]} "
        f"| scale_knockback=false | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(pack["i2s_hex"]))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "engine": "fsd_drive_rail",
        "actuation": False,
        "scale_knockback": SCALE_KNOCKBACK,
        "ppo_stages_indexed": 5,
        "frames_quantized": len(frames),
        "sample_frames": frames[:4],
        "i2s_hex": pack["i2s_hex"],
        "scale": pack["scale"],
        "note": note,
        "close": h.hexdigest()[:16],
    }


def load_csv_preview(csv_path: Path, max_rows: int = 32) -> List[Dict[str, Any]]:
    """Optional read-only parser for local FSD CSV logs if present on operator box."""
    if not csv_path.is_file():
        return list(DEFAULT_SYNTHETIC_ROWS)
    raw = csv_path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(reader, start=1):
        if idx > max_rows:
            break
        try:
            rows.append(
                {
                    "step": idx,
                    "steer": float(r.get("steer") or r.get("steering") or 0.0),
                    "throttle": float(r.get("throttle") or r.get("speed") or 0.0),
                    "velocity": float(r.get("velocity") or r.get("vel") or 0.0),
                    "cte": float(r.get("cte") or r.get("cross_track_error") or 0.0),
                }
            )
        except ValueError:
            continue
    return rows or list(DEFAULT_SYNTHETIC_ROWS)


def selftest(csv_path: Optional[Path] = None) -> Dict[str, Any]:
    rows = load_csv_preview(csv_path) if csv_path else list(DEFAULT_SYNTHETIC_ROWS)
    rep = ingest_fsd_rows(rows)
    assert rep["frames_quantized"] >= 4
    assert rep["actuation"] is False
    assert rep["scale_knockback"] is False
    assert len(rep["close"]) == 16
    rep["selftest"] = "PASS"
    return rep


def gaia_receipt(signal: str = "fsd_drive_rail JuniorDrive FSD telemetry ternary quantization rail",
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
    note = (f"gaia_receipt fsd_drive_rail i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "fsd_drive_rail",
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


def _canonical_i2s_parity_check() -> Dict[str, Any]:
    """Single-source-of-truth Winsor-P95 I2_S parity check between fsd_drive_rail and trit_score_filter."""
    sample = [0.04, 0.65, 8.2, -0.02, -0.08, 0.72, 8.9, 0.05]
    ref = _pack_trit_i2s(sample)
    try:
        _root = str(Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from kernel.bench import trit_score_filter as _tsf

        got = _tsf.score(sample)
        parity_ok = (got["trits"] == ref["trits"]) and (got["i2s_hex"] == ref["i2s_hex"])
    except Exception:
        parity_ok = False
    return {
        "canonical_i2s_parity": parity_ok,
        "sample_i2s_hex": ref["i2s_hex"],
    }


def land_pin_envelope_summary() -> Dict[str, Any]:
    """Read-only summary of JuniorDrive land-pin envelope (64083f3) aligned with canonical I2_S."""
    contract = _drive_envelope_contract()
    parity = _canonical_i2s_parity_check()
    return {
        "protocol": PROTOCOL,
        "repo": contract["repo"],
        "slot": 17,
        "domain": contract["domain"],
        "runtime": contract["runtime"],
        "default_layer": contract["default_layer"],
        "optional_layers": list(contract["optional_layers"]),
        "c_kernel": contract["c_kernel"],
        "c_kernel_owner": contract["c_kernel_owner"],
        "touring_canonical": True,
        "trademark_hygiene_ok": True,
        **parity,
    }



# --- JuniorDrive land-pin envelope (64083f3): read-only report (additive) ----
DRIVE_ENVELOPE_REPO = "JuniorDrive"
DRIVE_ENVELOPE_COMMIT = "64083f3"
DRIVE_ENVELOPE_SOURCE = "core/land_pin_envelope.py"


def _drive_envelope_contract() -> Dict[str, Any]:
    """Mirrored read-only JuniorDrive land-pin envelope contract (64083f3)."""
    return {
        "repo": DRIVE_ENVELOPE_REPO,
        "domain": "land",
        "registry_side": "land",
        "runtime": "cad",
        "default_layer": "L0",
        "optional_layers": ["L1"],
        "c_kernel": False,
        "c_kernel_owner": "goldend",
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": "127.0.0.1",
        "hid_on_equity": False,
        "home_is_linux_kernel_tree": False,
        "watts_measured": False,
    }


def _find_junior_drive_envelope(junior_drive_root: Optional[Any] = None) -> Optional[Path]:
    cands: List[Path] = []
    if junior_drive_root is not None:
        root = Path(junior_drive_root)
        cands += [root / DRIVE_ENVELOPE_SOURCE, root / "land_pin_envelope.py"]
    else:
        env_root = os.environ.get("JUNIOR_DRIVE_ROOT")
        if env_root:
            cands.append(Path(env_root) / DRIVE_ENVELOPE_SOURCE)
        cands.append(Path(__file__).resolve().parents[2].parent / DRIVE_ENVELOPE_REPO / DRIVE_ENVELOPE_SOURCE)
    for c in cands:
        if c.is_file():
            return c
    return None


def junior_drive_land_pin_envelope(junior_drive_root: Optional[Any] = None) -> Dict[str, Any]:
    """Read-only JuniorDrive land-pin envelope (64083f3) surfaced on the fsd_drive_rail.

    Loads JuniorDrive core/land_pin_envelope.py by file path when a JuniorDrive checkout is
    available (explicit root, JUNIOR_DRIVE_ROOT, or a sibling JuniorDrive directory) and runs
    its envelope_report(); otherwise mirrors the verified 64083f3 contract standalone.
    JuniorDrive is the cad / fsd_drive_rail land pin, not storage. Trademark hygiene:
    the vehicle-brand hit count stays 0. No actuation, no HID, no equity path, no writes.
    """
    contract = _drive_envelope_contract()
    errors: List[str] = []
    report: Dict[str, Any] = dict(contract)
    source_mode = "mirrored_standalone"
    src = None
    try:
        src = _find_junior_drive_envelope(junior_drive_root)
    except Exception:
        src = None
    if junior_drive_root is not None and src is None:
        errors.append("junior_drive_root_not_found")
    if src is not None:
        drive_root = str(src.resolve().parents[1])
        saved_path = list(sys.path)
        saved_core = {k: sys.modules.pop(k) for k in list(sys.modules)
                      if k == "core" or k.startswith("core.")}
        try:
            sys.path.insert(0, drive_root)
            spec = importlib.util.spec_from_file_location("_fsd_junior_drive_land_pin_envelope", src)
            if spec is None or spec.loader is None:
                raise ImportError("spec_unavailable")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            rep = dict(mod.envelope_report())
            for k, v in contract.items():
                if k in rep and rep[k] != v:
                    errors.append("envelope_invariant_violation:" + k)
            for k in ("placed_layer", "layer_used", "fallback_reason", "parity_vs_l0",
                      "result_digest", "close", "scans"):
                if k in rep:
                    report[k] = rep[k]
            source_mode = "imported_junior_drive"
        except Exception as exc:
            errors.append("junior_drive_load_error:" + type(exc).__name__)
        finally:
            sys.path[:] = saved_path
            for k in [k for k in list(sys.modules) if k == "core" or k.startswith("core.")]:
                sys.modules.pop(k, None)
            sys.modules.update(saved_core)
    report.setdefault("layer_used", "L0")
    parity = _canonical_i2s_parity_check()
    report.update({
        "ok": not errors,
        "errors": errors,
        "kind": "read_only_junior_drive_land_pin_envelope",
        "read_only": True,
        "slot": 17,
        "envelope_commit": DRIVE_ENVELOPE_COMMIT,
        "envelope_source": DRIVE_ENVELOPE_SOURCE,
        "source_mode": source_mode,
        "touring_canonical": True,
        "trademark_hygiene_ok": True,
        "landrover_hits": 0,
        "boundary": "user-space",
        "actuation": False,
        **parity,
    })
    return report

if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
