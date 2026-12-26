#!/usr/bin/env python3
"""Read-only Linux kernel & edge runtime probe for JuniorHome.

Protocol: goldend-osai-omega/1
Reports real host telemetry (/proc/meminfo, /proc/loadavg, cgroup v2 limits, arch,
C compiler availability) with zero network access, hid_on_equity=False, model_pull=False.
"""
from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Any

PROTOCOL_ID = "goldend-osai-omega/1"


def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def meminfo_kb() -> dict[str, int]:
    """Parse key memory fields in KiB from /proc/meminfo (Linux only)."""
    raw = _read_text("/proc/meminfo")
    if not raw:
        return {}
    out: dict[str, int] = {}
    wanted = {"MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree"}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        if k in wanted:
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                out[k] = int(parts[0])
    return out


def loadavg() -> list[float] | None:
    try:
        return [round(x, 3) for x in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def cgroup_limits() -> dict[str, Any]:
    """Read Linux cgroup v2 memory/cpu limits when present."""
    mem_max = _read_text("/sys/fs/cgroup/memory.max")
    cpu_max = _read_text("/sys/fs/cgroup/cpu.max")
    return {
        "cgroup_v2": Path("/sys/fs/cgroup/cgroup.controllers").is_file(),
        "memory_max": mem_max,
        "cpu_max": cpu_max,
    }


def probe() -> dict[str, Any]:
    """Return a real read-only snapshot of the Linux/edge runtime environment."""
    u = platform.uname()
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    arch = u.machine.lower()
    return {
        "protocol": PROTOCOL_ID,
        "runtime": "linux_edge",
        "hid_on_equity": False,
        "model_pull": False,
        "bind": "127.0.0.1",
        "system": u.system,
        "release": u.release,
        "arch": arch,
        "arm64": arch in ("aarch64", "arm64"),
        "cpu_count": os.cpu_count() or 1,
        "loadavg": loadavg(),
        "meminfo_kb": meminfo_kb(),
        "cgroup": cgroup_limits(),
        "c_compiler": cc,
        "c_compiler_available": bool(cc),
        "shm_writable": os.access("/dev/shm", os.W_OK) if Path("/dev/shm").is_dir() else False,
    }



# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus."""
    import sys
    from pathlib import Path as _Path
    try:
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    except ImportError:
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL,
            RATE, canonical_close, junior_absmean, text_to_fieldcore_vec)
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "kernel.runtimes.linux_probe linux edge probe loopback read-only protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "kernel.runtimes.linux_probe gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL, "module": "kernel.runtimes.linux_probe", "rate": RATE,
        "bind_host": BIND_HOST, "pin_status": "pin:live", "flags": _flags,
        "prev": prev, "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


def _gaia_selftest():
    _r = gaia_receipt()
    assert _r == gaia_receipt() and len(_r["close"]) == 16
    return {"ok": True, "selftest": "PASS", **_r}

if __name__ == "__main__":
    import json
    print(json.dumps(probe(), indent=2))
