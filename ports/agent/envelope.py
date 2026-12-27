#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""45 W thermal/power envelope and strict single-cursor serial window scheduler.

Locks the JuniorHome agentic observe-act specifications:
  - Narrow serial window: 0.5-3.0 s per observe-act cycle (0.3-1.0 Hz sustainable)
  - Timing profile: capture ~tens ms; 2-3 B 4-bit MLX/Metal VLM encode ~100-200 ms
    (300-500 ms dense Calc sheets); total wall-clock typically 0.7-2.5 s (larger 3-5 s)
  - Power: agent peaks 10-20 W shared inside the 45 W JuniorHome envelope
  - Single cursor: strictly sequential via POSIX fcntl.flock + threading.Lock
  - Routing: prefer Calc UNO/Python/OOXML fast path (<100 ms, 0 vision tokens) over GUI
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"

ENVELOPE_WATTS = 45.0
AGENT_PEAK_WATTS_RANGE: Tuple[float, float] = (10.0, 20.0)
CYCLE_WINDOW_S: Tuple[float, float] = (0.5, 3.0)
DENSE_VLM_MAX_S = 5.0
SUSTAINABLE_HZ: Tuple[float, float] = (0.3, 1.0)
CALC_FAST_BUDGET_MS = 100.0
DEFAULT_TARGET_HZ = 0.5

_PROCESS_CURSOR_LOCK = threading.Lock()
_DEFAULT_LOCK_DIR = Path(tempfile.gettempdir()) / "juniorhome_agent_locks"


class SingleCursorLock:
    """Non-blocking POSIX-first single-cursor lock (in-process + cross-process flock).

    Strictly prevents concurrent observe-act pointer exploration or multi-window parallel
    mutation. Fails closed immediately if the pointer is already held.
    """

    def __init__(self, lock_dir: Optional[Path] = None, name: str = "single_cursor.lock") -> None:
        self.lock_dir = Path(lock_dir) if lock_dir is not None else _DEFAULT_LOCK_DIR
        self.lock_path = self.lock_dir / name
        self._fd: Optional[int] = None
        self._held = False

    def acquire(self) -> Dict[str, Any]:
        if not _PROCESS_CURSOR_LOCK.acquire(blocking=False):
            return {
                "ok": False,
                "error": "serial_single_cursor_busy",
                "scope": "thread",
                "concurrent_allowed": False,
                "lock_path": str(self.lock_path),
            }
        try:
            self.lock_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                _PROCESS_CURSOR_LOCK.release()
                return {
                    "ok": False,
                    "error": "serial_single_cursor_busy",
                    "scope": "process",
                    "concurrent_allowed": False,
                    "lock_path": str(self.lock_path),
                }
            os.ftruncate(fd, 0)
            os.write(fd, f"pid={os.getpid()} ts={time.time():.3f}\n".encode("utf-8"))
            self._fd = fd
            self._held = True
            return {"ok": True, "concurrent_allowed": False, "lock_path": str(self.lock_path)}
        except OSError as exc:
            _PROCESS_CURSOR_LOCK.release()
            return {"ok": False, "error": f"cursor_lock_os_error:{exc}", "concurrent_allowed": False}

    def release(self) -> None:
        if not self._held:
            return
        try:
            if self._fd is not None:
                try:
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
                finally:
                    os.close(self._fd)
                    self._fd = None
        finally:
            self._held = False
            _PROCESS_CURSOR_LOCK.release()

    def __enter__(self) -> "SingleCursorLock":
        res = self.acquire()
        if not res["ok"]:
            raise RuntimeError(res["error"])
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def route_workload(
    kind: str,
    cell_count: int = 1,
    has_api: bool = True,
    interactive: bool = True,
) -> Dict[str, Any]:
    """Route spreadsheet / UI chores to fast API path or duty-cycled GUI fallback."""
    k = (kind or "gui").strip().lower()
    is_sheet = any(tok in k for tok in ("calc", "sheet", "xlsx", "ods", "csv", "excel", "table", "formula"))
    if is_sheet and has_api:
        return {
            "protocol": PROTOCOL,
            "route": "calc_uno_ooxml_fast_path",
            "vision_tokens": 0,
            "budget_ms": CALC_FAST_BUDGET_MS,
            "envelope_watts": ENVELOPE_WATTS,
            "reason": "Direct UNO/openpyxl/OOXML path (<100 ms, zero vision tokens) preferred over GUI cursor.",
            "duty_cycle_required": False,
            "status": "ok",
        }
    if has_api and not is_sheet:
        return {
            "protocol": PROTOCOL,
            "route": "calc_uno_ooxml_fast_path",
            "vision_tokens": 0,
            "budget_ms": CALC_FAST_BUDGET_MS,
            "envelope_watts": ENVELOPE_WATTS,
            "reason": "API surface available; bypassing GUI cursor loop.",
            "duty_cycle_required": False,
            "status": "ok",
        }
    if cell_count > 10 and not has_api:
        return {
            "protocol": PROTOCOL,
            "route": "exceeds_interactive_45w_window",
            "vision_tokens": cell_count * 128,
            "budget_s_range": CYCLE_WINDOW_S,
            "envelope_watts": ENVELOPE_WATTS,
            "recommendation": "Expose UNO/Python or file API, or defer to overnight duty-cycled batch (0.3-0.5 Hz).",
            "duty_cycle_required": True,
            "interactive_ok": not interactive,
            "status": "deferred",
        }
    return {
        "protocol": PROTOCOL,
        "route": "serial_gui_cursor_fallback",
        "vision_tokens": None,
        "cycle_window_s": CYCLE_WINDOW_S,
        "dense_vlm_max_s": DENSE_VLM_MAX_S,
        "sustainable_hz": SUSTAINABLE_HZ,
        "envelope_watts": ENVELOPE_WATTS,
        "agent_peak_watts_range": AGENT_PEAK_WATTS_RANGE,
        "reason": "No API surface exposed; using single-cursor sequential fallback (0.3-1.0 Hz).",
        "duty_cycle_required": True,
        "status": "ok",
    }


@dataclass
class StepTiming:
    capture_ms: float = 0.0
    vision_encode_ms: float = 0.0
    action_decode_ms: float = 0.0
    inject_ms: float = 0.0
    total_ms: float = 0.0
    vision_tokens: int = 0
    dense_sheet: bool = False


@dataclass
class DutyCycleGovernor:
    """Tracks real observe-act step timings and computes cooldown to hold 0.3-1.0 Hz."""

    target_hz: float = DEFAULT_TARGET_HZ
    history: List[StepTiming] = field(default_factory=list)

    def __post_init__(self) -> None:
        lo, hi = SUSTAINABLE_HZ
        self.target_hz = max(lo, min(hi, float(self.target_hz)))

    @property
    def target_period_s(self) -> float:
        return round(1.0 / self.target_hz, 4)

    def record(self, timing: StepTiming) -> Dict[str, Any]:
        self.history.append(timing)
        if len(self.history) > 128:
            self.history = self.history[-128:]
        total_s = max(0.0, timing.total_ms / 1000.0)
        cooldown_s = round(max(0.0, self.target_period_s - total_s), 4)
        effective_hz = round(1.0 / max(total_s + cooldown_s, 1e-6), 3)
        within_serial_window = total_s <= DENSE_VLM_MAX_S
        within_typical_window = CYCLE_WINDOW_S[0] <= total_s <= CYCLE_WINDOW_S[1] or total_s < CYCLE_WINDOW_S[0]
        return {
            "protocol": PROTOCOL,
            "target_hz": self.target_hz,
            "target_period_s": self.target_period_s,
            "observed_total_ms": round(timing.total_ms, 3),
            "cooldown_s": cooldown_s,
            "effective_hz": effective_hz,
            "within_45w_serial_cap": within_serial_window,
            "within_typical_0p5_3s_band": within_typical_window,
            "envelope_watts": ENVELOPE_WATTS,
            "agent_peak_watts_range": list(AGENT_PEAK_WATTS_RANGE),
            "vision_note": "Vision encoder dominates cost on dense sheets; ternary/BitNet accelerates reasoning half.",
        }

    def spec(self) -> Dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "envelope_watts": ENVELOPE_WATTS,
            "agent_peak_watts_range": list(AGENT_PEAK_WATTS_RANGE),
            "cycle_window_s": list(CYCLE_WINDOW_S),
            "dense_vlm_max_s": DENSE_VLM_MAX_S,
            "sustainable_hz": list(SUSTAINABLE_HZ),
            "target_hz": self.target_hz,
            "calc_fast_budget_ms": CALC_FAST_BUDGET_MS,
            "samples": len(self.history),
        }


def _close(prev: str, pack: bytes, note: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack)
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        l1 = SingleCursorLock(lock_dir=Path(td))
        l2 = SingleCursorLock(lock_dir=Path(td))
        r1 = l1.acquire()
        assert r1["ok"] is True
        r2 = l2.acquire()
        assert r2["ok"] is False and r2["error"] == "serial_single_cursor_busy"
        l1.release()
        r3 = l2.acquire()
        assert r3["ok"] is True
        l2.release()

    fast = route_workload("calc_sheet", cell_count=50, has_api=True)
    assert fast["route"] == "calc_uno_ooxml_fast_path" and fast["vision_tokens"] == 0
    gui = route_workload("dialog_no_api", cell_count=1, has_api=False)
    assert gui["route"] == "serial_gui_cursor_fallback"
    heavy = route_workload("gui_table", cell_count=40, has_api=False)
    assert heavy["route"] == "exceeds_interactive_45w_window"

    gov = DutyCycleGovernor(target_hz=0.5)
    cad = gov.record(StepTiming(capture_ms=22.0, vision_encode_ms=160.0, action_decode_ms=420.0, inject_ms=18.0, total_ms=620.0))
    assert cad["within_45w_serial_cap"] is True and cad["cooldown_s"] > 0.0

    note = f"receipt: ports/agent/envelope selftest | hz={gov.target_hz} | envelope_w={ENVELOPE_WATTS} | rate={RATE}"
    close = _close("9d43d1f", b"\x01\x01\x00\x02", note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "single_cursor_mutex": True,
        "routes": {"calc": fast["route"], "gui": gui["route"], "heavy_gui": heavy["route"]},
        "governor_sample": cad,
        "note": note,
        "close": close,
    }


def gaia_receipt(signal: str = "envelope 45W thermal power serial window scheduler",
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
    note = (f"gaia_receipt envelope i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "envelope",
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
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        print(json.dumps(DutyCycleGovernor().spec(), indent=2))
