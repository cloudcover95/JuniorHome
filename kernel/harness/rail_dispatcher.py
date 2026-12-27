#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Unified Pin-Driven Rails Harness (kernel/harness/rail_dispatcher.py).

Binds JuniorHome's engine rails (including Rail #15 pin_registry_rail) under a
runtime-aware, thermally-gated dispatcher grounded in config/pin_registry.toml.
Honesty invariants: 127.0.0.1 loopback, userspace_only=True, bios_kernel_boot=False,
watts_measured=False, model_pull=False, ml_kem=False, svd_removed=True.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Any

from kernel.engines.pin_registry_rail import run_pin_registry_rail
from kernel.registry.pin_state import (
    BIND_HOST,
    CANONICAL_RUNTIMES,
    PROTOCOL,
    RATE,
    build_pin_state,
    canonical_close,
    stable_digest16,
)

THERMAL_SHED_C = 85.0


@dataclass(frozen=True)
class RailSpec:
    rail_id: str
    runtime: str
    module_path: str
    priority: int  # 1 = essential governance, 2 = standard, 3 = sheddable under thermal cap
    i2s_map: str = "gaia_i2s"
    sheddable: bool = True


DEFAULT_RAILS: tuple[RailSpec, ...] = (
    RailSpec("rail_01_sovereign_bus", "os", "kernel/engines/sovereign_execution_bus.py", 1, sheddable=False),
    RailSpec("rail_02_backend_manifold", "os", "kernel/engines/backend_manifold_rail.py", 2),
    RailSpec("rail_03_calendar_automation", "notes", "kernel/engines/calendar_automation_rail.py", 2),
    RailSpec("rail_04_coach_swarm", "notes", "kernel/engines/coach_swarm_rail.py", 3),
    RailSpec("rail_05_drive_adapter", "cad", "kernel/engines/drive_adapter.py", 2),
    RailSpec("rail_06_federation_touring_sea", "cad", "kernel/engines/federation_touring_sea_rail.py", 2),
    RailSpec("rail_07_fetch_adapter", "vault", "kernel/engines/fetch_adapter.py", 2),
    RailSpec("rail_08_fsd_drive", "cad", "kernel/engines/fsd_drive_rail.py", 2),
    RailSpec("rail_09_muse_findings", "notes", "kernel/engines/muse_findings_rail.py", 3),
    RailSpec("rail_10_omega_spatial", "media", "kernel/engines/omega_spatial_rail.py", 3),
    RailSpec("rail_11_omni_tda", "vault", "kernel/engines/omni_svd_tda.py", 3),
    RailSpec("rail_12_sov_pio", "os", "kernel/engines/sov_pio_rail.py", 2),
    RailSpec("rail_13_universal_asset_atml", "media", "kernel/engines/universal_asset_atml_rail.py", 3),
    RailSpec("rail_14_vision_text", "media", "kernel/engines/vision_text_engine.py", 3),
    RailSpec("rail_15_pin_registry_i2s", "os", "kernel/engines/pin_registry_rail.py", 1, sheddable=False),
)


def dispatch_rails(
    runtime_filter: str | None = None,
    thermal_c: float = 55.0,
    execute_pin_rail: bool = True,
) -> dict[str, Any]:
    if runtime_filter is not None and runtime_filter not in CANONICAL_RUNTIMES:
        raise ValueError(f"unknown_runtime:{runtime_filter!r}")

    pin_state = build_pin_state()
    shedding_active = float(thermal_c) >= THERMAL_SHED_C

    admitted: list[dict[str, Any]] = []
    shed: list[dict[str, Any]] = []
    for spec in DEFAULT_RAILS:
        if runtime_filter is not None and spec.runtime != runtime_filter:
            continue
        item = asdict(spec)
        if shedding_active and spec.sheddable:
            item["status"] = "SHED_THERMAL"
            shed.append(item)
        else:
            item["status"] = "ADMITTED"
            admitted.append(item)

    pin_rail_result = run_pin_registry_rail(prev_close=pin_state["close"]) if execute_pin_rail else None
    plan_digest = stable_digest16(
        {
            "admitted": [r["rail_id"] for r in admitted],
            "shed": [r["rail_id"] for r in shed],
            "thermal_c": round(float(thermal_c), 2),
            "registry_digest": pin_state["registry_digest"],
        }
    )
    note = (
        f"receipt: rail_dispatcher | admitted={len(admitted)} | shed={len(shed)} "
        f"| thermal_c={thermal_c:.1f} | shedding={shedding_active} | rate={RATE}"
    )
    prev = pin_rail_result["close"] if pin_rail_result else pin_state["close"]
    close = canonical_close(prev, plan_digest, note)

    return {
        "protocol": PROTOCOL,
        "ok": pin_state["ok"] and (pin_rail_result is None or pin_rail_result["ok"]),
        "bind_host": BIND_HOST,
        "runtime_filter": runtime_filter,
        "thermal_c": float(thermal_c),
        "thermal_shed_c": THERMAL_SHED_C,
        "thermal_shedding_active": shedding_active,
        "admitted_count": len(admitted),
        "shed_count": len(shed),
        "admitted_rails": admitted,
        "shed_rails": shed,
        "pin_registry_digest": pin_state["registry_digest"],
        "pin_rail_ok": None if pin_rail_result is None else pin_rail_result["ok"],
        "invariants": {
            "userspace_only": True,
            "bios_kernel_boot": False,
            "bios_kernel_v00_ready": False,
            "watts_measured": False,
            "model_pull": False,
            "ml_kem": False,
            "svd_removed": True,
            "sea_slot_present": pin_state["invariants"]["sea_slot_present"],
        },
        "plan_digest": plan_digest,
        "note": note,
        "prev_close": prev,
        "close": close,
    }


def selftest() -> dict[str, Any]:
    nominal = dispatch_rails(thermal_c=55.0)
    assert nominal["ok"] is True
    assert nominal["thermal_shedding_active"] is False
    assert nominal["admitted_count"] == len(DEFAULT_RAILS)
    assert nominal["shed_count"] == 0

    hot = dispatch_rails(thermal_c=90.0)
    assert hot["ok"] is True
    assert hot["thermal_shedding_active"] is True
    assert hot["shed_count"] > 0
    admitted_ids = {r["rail_id"] for r in hot["admitted_rails"]}
    assert "rail_15_pin_registry_i2s" in admitted_ids
    assert "rail_01_sovereign_bus" in admitted_ids

    os_only = dispatch_rails(runtime_filter="os", thermal_c=55.0)
    assert all(r["runtime"] == "os" for r in os_only["admitted_rails"])

    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "nominal_admitted": nominal["admitted_count"],
        "hot_admitted": hot["admitted_count"],
        "hot_shed": hot["shed_count"],
        "close": hot["close"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome Unified Pin-Driven Rails Harness")
    ap.add_argument("--runtime", default=None)
    ap.add_argument("--thermal-c", type=float, default=55.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    out = selftest() if args.selftest else dispatch_rails(runtime_filter=args.runtime, thermal_c=args.thermal_c)
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
