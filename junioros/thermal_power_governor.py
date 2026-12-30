# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Hardware Thermal & Off-Grid 48V Power Envelope Governor + Wired Peripheral Bridge.

States: NOMINAL -> THERMAL_GUARD -> LOW_POWER_SURVIVAL
Inputs: Linux /sys/class/thermal, POSIX loadavg, wired VE.Direct 48V BMS frames,
        JuniorDeck / Crispy Mouse HID packets. Zero RF/cloud calls, svd_removed=True.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import (  # noqa: E402
    DEFAULT_MESH,
    HOME_ROOT,
    HOT_CACHE,
    N_DIM,
    PROTOCOL,
    RATE,
    append_jsonl,
    canonical_close,
    junior_absmean,
    seal_hashlib,
)

_FORBIDDEN_SOCKS = tuple(p + ".sock" for p in ("docker", "containerd", "podman"))
_FORBIDDEN_DEV_SUBSTRINGS = _FORBIDDEN_SOCKS + ("01_legal", "02_assets", "financial")

ENVELOPE_PROFILES: Dict[str, Dict[str, Any]] = {
    "NOMINAL": {
        "max_workers": 4,
        "max_mem_mb": 2048,
        "num_ctx": 8192,
        "allowed_heads": [
            "bitnet_mlx_t2",
            "i2sd_packer",
            "bitnetd_4b",
            "ollama_loopback",
            "web3node_viewports",
            "cad_headless",
            "temporal_durable",
            "activepieces_flows",
        ],
        "cad_blender_allowed": True,
    },
    "THERMAL_GUARD": {
        "max_workers": 2,
        "max_mem_mb": 768,
        "num_ctx": 4096,
        "allowed_heads": [
            "bitnet_mlx_t2",
            "i2sd_packer",
            "bitnetd_4b",
            "web3node_viewports",
            "temporal_durable",
            "activepieces_flows",
        ],
        "cad_blender_allowed": False,
    },
    "LOW_POWER_SURVIVAL": {
        "max_workers": 1,
        "max_mem_mb": 256,
        "num_ctx": 2048,
        "allowed_heads": ["bitnet_mlx_t2", "i2sd_packer", "temporal_durable", "activepieces_flows"],
        "cad_blender_allowed": False,
    },
}


def read_host_thermal_c() -> Optional[float]:
    t_root = Path("/sys/class/thermal")
    if not t_root.is_dir():
        return None
    temps = []
    for z in sorted(t_root.glob("thermal_zone*/temp")):
        try:
            raw = int(z.read_text(encoding="utf-8").strip())
            c = raw / 1000.0 if raw > 200 else float(raw)
            if -20.0 <= c <= 130.0:
                temps.append(c)
        except Exception:
            continue
    return round(max(temps), 2) if temps else None


def read_host_load_ratio() -> float:
    cpus = max(1, os.cpu_count() or 1)
    if hasattr(os, "getloadavg"):
        try:
            return round(os.getloadavg()[0] / float(cpus), 4)
        except OSError:
            pass
    return 0.0


def assert_safe_wired_device(device_ref: str) -> str:
    low = device_ref.strip().lower()
    for bad in _FORBIDDEN_DEV_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"chronus_veto: forbidden device path rejected: {device_ref}")
    return device_ref.strip()


def parse_vedirect_text_frame(raw_frame: str) -> Dict[str, Any]:
    """Parse tab-delimited VE.Direct telemetry (mV, mA, 0.1% SoC, W, C)."""
    kv: Dict[str, str] = {}
    for line in raw_frame.splitlines():
        ln = line.strip()
        if not ln:
            continue
        parts = ln.split("\t") if "\t" in ln else ln.split(None, 1)
        if len(parts) == 2:
            kv[parts[0].strip().upper()] = parts[1].strip()
    voltage_v = float(kv.get("V", "51200")) / 1000.0
    current_a = float(kv.get("I", "0")) / 1000.0
    soc_pct = float(kv.get("SOC", "1000")) / 10.0
    watts = float(kv.get("P", str(round(abs(voltage_v * current_a), 2))))
    temp_c = float(kv["T"]) if "T" in kv and kv["T"] != "---" else None
    return {
        "protocol_bus": "ve_direct_wired",
        "bus_voltage_v": round(voltage_v, 3),
        "current_a": round(current_a, 3),
        "soc_pct": round(max(0.0, min(100.0, soc_pct)), 2),
        "load_watts": round(abs(watts), 2),
        "battery_temp_c": temp_c,
        "raw_fields": len(kv),
    }


def evaluate_thermal_power_envelope(
    temp_c_override: Optional[float] = None,
    soc_pct: float = 100.0,
    bus_voltage_v: float = 51.2,
    load_watts: float = 25.0,
    mesh_dir: Optional[Path] = None,
    write_ledger: bool = False,
    load_ratio_override: Optional[float] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    temp_c = temp_c_override if temp_c_override is not None else read_host_thermal_c()
    eff_temp = float(temp_c) if temp_c is not None else 45.0
    if load_ratio_override is None:
        load_ratio = read_host_load_ratio()
    else:
        load_ratio = round(max(0.0, float(load_ratio_override)), 4)

    if eff_temp >= 84.0 or soc_pct < 20.0 or bus_voltage_v < 46.0:
        state = "LOW_POWER_SURVIVAL"
    elif eff_temp >= 72.0 or soc_pct < 35.0 or load_ratio >= 0.90:
        state = "THERMAL_GUARD"
    else:
        state = "NOMINAL"

    envelope = dict(ENVELOPE_PROFILES[state])
    vec = [
        eff_temp / 100.0,
        soc_pct / 100.0,
        bus_voltage_v / 56.0,
        load_watts / 250.0,
        load_ratio,
        float(envelope["max_workers"]) / 4.0,
        float(envelope["num_ctx"]) / 8192.0,
        1.0 if state == "NOMINAL" else (0.0 if state == "THERMAL_GUARD" else -1.0),
    ] * 4
    pk = junior_absmean(vec[:N_DIM])
    rec: Dict[str, Any] = {
        "ledger": "compute_envelope",
        "op": "thermal_power_governor",
        "protocol": PROTOCOL,
        "host": {"os": platform.system(), "arch": platform.machine(), "cpus": os.cpu_count() or 1},
        "telemetry": {
            "temp_c": temp_c,
            "effective_temp_c": round(eff_temp, 2),
            "load_ratio": load_ratio,
            "soc_pct": round(soc_pct, 2),
            "bus_voltage_v": round(bus_voltage_v, 2),
            "load_watts": round(load_watts, 2),
        },
        "governor_state": state,
        "envelope": envelope,
        "svd_removed": True,
        "state_i2s_hex": pk["i2s_hex"],
        "bench_pipe_ms_per_note": round((time.perf_counter() - t0) * 1000.0, 4),
    }
    rec["receipt"] = seal_hashlib(rec)
    if write_ledger:
        append_jsonl((mesh_dir or DEFAULT_MESH) / "compute_envelope_ledger.jsonl", rec)
    return rec


def ingest_bms_to_governor(
    raw_vedirect: str,
    device_ref: str = "/dev/ttyACM0",
    mesh_dir: Optional[Path] = None,
    write_ledger: bool = False,
    load_ratio_override: Optional[float] = None,
) -> Dict[str, Any]:
    safe_dev = assert_safe_wired_device(device_ref)
    bms = parse_vedirect_text_frame(raw_vedirect)
    gov = evaluate_thermal_power_envelope(
        temp_c_override=bms["battery_temp_c"],
        soc_pct=bms["soc_pct"],
        bus_voltage_v=bms["bus_voltage_v"],
        load_watts=bms["load_watts"],
        mesh_dir=mesh_dir,
        write_ledger=write_ledger,
        load_ratio_override=load_ratio_override,
    )
    return {
        "ok": True,
        "protocol": PROTOCOL,
        "device": safe_dev,
        "rf_mode": "wired_low_rf_only",
        "bms": bms,
        "governor": gov,
    }


def ingest_hid_peripheral(
    source: str,
    imu_xyz: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    pressure_kpa: float = 101.325,
    pico_pio_hz: float = 125_000_000.0,
    button_mask: int = 0,
    device_ref: str = "usb:juniordeck",
    mesh_dir: Optional[Path] = None,
    write_ledger: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    safe_dev = assert_safe_wired_device(device_ref)
    ax, ay, az = float(imu_xyz[0]), float(imu_xyz[1]), float(imu_xyz[2])
    vec = [
        ax,
        ay,
        az,
        (pressure_kpa - 101.325) / 10.0,
        pico_pio_hz / 125_000_000.0,
        float((button_mask & 0xFF) - 128) / 128.0,
    ]
    for i in range(N_DIM - len(vec)):
        vec.append(math.sin((i + 1) * (ax + ay + az + 0.17)))
    pk = junior_absmean(vec[:N_DIM])
    rec: Dict[str, Any] = {
        "ledger": "brain_activity",
        "op": "hw_peripheral_frame",
        "protocol": PROTOCOL,
        "source": source,
        "device": safe_dev,
        "rf_mode": "wired_low_rf_only",
        "deck_specs_present": {
            "deck_port_toml": (HOME_ROOT / "config" / "deck_port.toml").is_file(),
            "deck_board_toml": (HOME_ROOT / "config" / "deck_board.toml").is_file(),
        },
        "i2s_hex": pk["i2s_hex"],
        "energy": pk["energy"],
        "gaia_zoom": HOT_CACHE.gaia_tick(),
        "svd_removed": True,
        "bench_pipe_ms_per_note": round((time.perf_counter() - t0) * 1000.0, 4),
    }
    rec["receipt"] = seal_hashlib(rec)
    rec["ham_pq_drift"] = HOT_CACHE.put(f"periph:{source}", pk, rec["receipt"])
    if write_ledger:
        append_jsonl((mesh_dir or DEFAULT_MESH) / "brain_activity_ledger.jsonl", rec)
    return rec


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        md = Path(td)
        nom = ingest_bms_to_governor(
            "V\t51400\nI\t-1250\nSOC\t840\nP\t64\nT\t29\n",
            mesh_dir=md,
            write_ledger=True,
            load_ratio_override=0.10,
        )
        low = ingest_bms_to_governor(
            "V\t45200\nI\t-4500\nSOC\t150\nP\t203\nT\t34\n",
            mesh_dir=md,
            write_ledger=True,
            load_ratio_override=0.10,
        )
        hid = ingest_hid_peripheral("juniordeck_hid", (0.12, -0.05, 0.99), 101.2, mesh_dir=md, write_ledger=True)
        assert nom["governor"]["governor_state"] == "NOMINAL"
        assert nom["governor"]["telemetry"]["load_ratio"] == 0.10
        assert low["governor"]["governor_state"] == "LOW_POWER_SURVIVAL"
        assert len(hid["i2s_hex"]) == 16
        rejected = False
        try:
            assert_safe_wired_device(f"/var/run/{_FORBIDDEN_SOCKS[0]}")
        except ValueError:
            rejected = True
        assert rejected is True

    note = (
        f"receipt: thermal_power_governor selftest | nom=NOMINAL "
        f"| low=LOW_POWER_SURVIVAL | hid_i2s={hid['i2s_hex']} | rate={RATE}"
    )
    cl = canonical_close("cd6846b", hid["i2s_hex"], note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "nominal_state": nom["governor"]["governor_state"],
        "low_power_state": low["governor"]["governor_state"],
        "hid_i2s_hex": hid["i2s_hex"],
        "bad_device_rejected": rejected,
        "note": note,
        "close": cl,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="JuniorOS Thermal & Power Envelope Governor")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
