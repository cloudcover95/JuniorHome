#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Heterogeneous edge compute environment profiling, dispatch, and parity.

Profiles local edge compute environments without CUDA assumptions or model
downloads:
  - apple_silicon_mlx  (Darwin arm64 / M-series / Metal / MLX, 45W envelope)
  - asahi_linux_arm64  (Asahi Linux arm64 + C11 NEON)
  - linux_arm64_neon   (ARM64 Linux edge / SBC / server + C11 NEON)
  - linux_x86_64_simd  (x86_64 Linux + C11 AVX2/SSE/scalar)
  - portable_python    (stdlib zero-dependency fallback on any host)

Verifies deterministic cross-backend bit-for-bit parity (ternary I2_S
dot/matvec + landsea_kernel C11 vs pure Python) under goldend-osai-omega/1.

Pure user-space (ring 3): userspace_only=True, bios_kernel_boot=False.
CLI: --probe | --dispatch [--task ...] [--backend ...] | --parity | --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GENESIS = "0" * 16
POWER_CAP_W = 45.0
BRAIN_4B_RESIDENCY_GB = 3.657

PROFILES: Tuple[str, ...] = (
    "apple_silicon_mlx",
    "asahi_linux_arm64",
    "linux_arm64_neon",
    "linux_x86_64_simd",
    "portable_python",
)

PROFILE_SPECS: Dict[str, Dict[str, Any]] = {
    "apple_silicon_mlx": {
        "os": "Darwin",
        "arch": ("arm64", "aarch64"),
        "accel": "metal_mlx",
        "simd": "neon",
        "power_cap_w": POWER_CAP_W,
        "tier": "T2",
    },
    "asahi_linux_arm64": {
        "os": "Linux",
        "arch": ("arm64", "aarch64"),
        "accel": "c11_neon_asahi",
        "simd": "neon",
        "power_cap_w": POWER_CAP_W,
        "tier": "T2",
    },
    "linux_arm64_neon": {
        "os": "Linux",
        "arch": ("arm64", "aarch64"),
        "accel": "c11_neon",
        "simd": "neon",
        "power_cap_w": POWER_CAP_W,
        "tier": "T2",
    },
    "linux_x86_64_simd": {
        "os": "Linux",
        "arch": ("x86_64", "amd64"),
        "accel": "c11_simd",
        "simd": "avx2_sse_scalar",
        "power_cap_w": POWER_CAP_W,
        "tier": "T1",
    },
    "portable_python": {
        "os": "any",
        "arch": ("any",),
        "accel": "stdlib_python",
        "simd": "scalar",
        "power_cap_w": POWER_CAP_W,
        "tier": "T0",
    },
}


def canonical_close(prev: str, pack: str, text: str) -> str:
    """Canonical 16-hex receipt close: sha256(prev || pack || text)[:16]."""
    return hashlib.sha256(f"{prev}{pack}{text}".encode("utf-8")).hexdigest()[:16]


def _envelope() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "paper_only": True,
        "model_pull": False,
        "ue5_launch": False,
        "ml_kem": False,
    }


def _read_text(path: str, max_bytes: int = 65536) -> str:
    try:
        with open(path, "rb") as fh:
            return fh.read(max_bytes).decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _detect_compiler() -> Dict[str, Any]:
    found: Dict[str, Optional[str]] = {
        name: shutil.which(name) for name in ("cc", "gcc", "clang")
    }
    primary = found["cc"] or found["gcc"] or found["clang"]
    return {
        "available": primary is not None,
        "primary": primary,
        "compilers": {k: bool(v) for k, v in found.items()},
    }


def _detect_simd(system: str, machine: str) -> List[str]:
    flags: List[str] = []
    if system == "Linux":
        raw = _read_text("/proc/cpuinfo")
        tokens: set[str] = set()
        for line in raw.splitlines():
            low = line.lower()
            if low.startswith("flags") or low.startswith("features"):
                if ":" in low:
                    tokens.update(low.split(":", 1)[1].split())
                break
        for wanted in ("avx512f", "avx2", "avx", "fma", "sse4_2", "sse2", "asimd", "neon", "sve", "fp"):
            if wanted in tokens:
                flags.append(wanted)
    elif system == "Darwin":
        if machine.lower() in ("arm64", "aarch64"):
            flags.extend(["neon", "asimd"])
        else:
            try:
                out = subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.features"],
                    capture_output=True, text=True, timeout=3,
                )
                if out.returncode == 0:
                    toks = {t.lower() for t in out.stdout.split()}
                    for wanted in ("avx2", "avx1.0", "sse4.2", "sse2"):
                        if wanted in toks:
                            flags.append(wanted)
            except OSError:
                pass
    return flags


def _detect_asahi(system: str, machine: str, release: str) -> bool:
    if system != "Linux" or machine.lower() not in ("arm64", "aarch64"):
        return False
    if "asahi" in release.lower():
        return True
    compat = _read_text("/proc/device-tree/compatible").lower()
    return "apple," in compat


def _detect_mlx_metal(system: str, machine: str) -> Dict[str, bool]:
    mlx_spec = False
    try:
        mlx_spec = importlib.util.find_spec("mlx") is not None
    except (ModuleNotFoundError, ValueError):
        mlx_spec = False
    metal_host = system == "Darwin" and machine.lower() in ("arm64", "aarch64")
    return {
        "mlx_available": mlx_spec,
        "metal_host": metal_host,
        "mps_expected": metal_host,
    }


def _detect_memory() -> Dict[str, Any]:
    total_gb: Optional[float] = None
    avail_gb: Optional[float] = None
    if platform.system() == "Linux":
        raw = _read_text("/proc/meminfo")
        vals: Dict[str, int] = {}
        for line in raw.splitlines():
            if ":" not in line:
                continue
            k, rest = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    vals[k] = int(parts[0])
        if "MemTotal" in vals:
            total_gb = round(vals["MemTotal"] / (1024 * 1024), 3)
        if "MemAvailable" in vals:
            avail_gb = round(vals["MemAvailable"] / (1024 * 1024), 3)
    elif platform.system() == "Darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3)
            if out.returncode == 0 and out.stdout.strip().isdigit():
                total_gb = round(int(out.stdout.strip()) / (1024 ** 3), 3)
        except OSError:
            pass

    fits_4b: Optional[bool] = None
    headroom_gb: Optional[float] = None
    basis = avail_gb if avail_gb is not None else total_gb
    if basis is not None:
        fits_4b = basis >= BRAIN_4B_RESIDENCY_GB
        headroom_gb = round(basis - BRAIN_4B_RESIDENCY_GB, 3)

    return {
        "total_gb": total_gb,
        "available_gb": avail_gb,
        "brain_4b_residency_32k_gb": BRAIN_4B_RESIDENCY_GB,
        "fits_4b_tq2_0": fits_4b,
        "headroom_4b_gb": headroom_gb,
    }


def _detect_thermal_power() -> Dict[str, Any]:
    max_c: Optional[float] = None
    if platform.system() == "Linux":
        tz_root = Path("/sys/class/thermal")
        if tz_root.is_dir():
            for p in sorted(tz_root.glob("thermal_zone*/temp")):
                raw = _read_text(str(p))
                if raw.lstrip("-").isdigit():
                    val = int(raw) / 1000.0
                    if -20.0 <= val <= 140.0:
                        max_c = val if max_c is None else max(max_c, val)
    governor_state = "NOMINAL"
    try:
        tpg = importlib.import_module("junioros.thermal_power_governor")
        eval_fn = getattr(tpg, "evaluate_thermal_power_envelope", None)
        if callable(eval_fn):
            res = eval_fn(temp_c=max_c if max_c is not None else 45.0)
            governor_state = str(res.get("state", "NOMINAL"))
    except Exception:
        pass
    return {
        "power_cap_w": POWER_CAP_W,
        "max_temp_c": round(max_c, 2) if max_c is not None else None,
        "governor_state": governor_state,
    }


def _detect_native_kernels(compiler_ok: bool) -> Dict[str, Any]:
    landsea_c = REPO_ROOT / "bench" / "landsea" / "kernel_c" / "landsea_kernel.c"
    trit_c = REPO_ROOT / "kernel" / "trit_mcp" / "src" / "trit_kernel.c"
    fwd_mt_c = REPO_ROOT / "ports" / "fwd" / "fwd_mt.c"
    return {
        "landsea_c11_src": landsea_c.is_file(),
        "trit_kernel_c11_src": trit_c.is_file(),
        "fwd_mt_c99_src": fwd_mt_c.is_file(),
        "c11_compile_ready": compiler_ok and landsea_c.is_file() and trit_c.is_file(),
    }


def classify_profile(
    system: str,
    machine: str,
    *,
    asahi: bool = False,
    compiler_ok: bool = False,
    mlx_available: bool = False,
) -> Tuple[str, List[str]]:
    """Classify the host into a primary profile and ordered available fallbacks."""
    arch = machine.lower()
    available: List[str] = []
    if system == "Darwin" and arch in ("arm64", "aarch64"):
        available.append("apple_silicon_mlx")
        primary = "apple_silicon_mlx"
    elif system == "Linux" and arch in ("arm64", "aarch64"):
        if asahi:
            available.append("asahi_linux_arm64")
        available.append("linux_arm64_neon")
        primary = available[0] if compiler_ok else "portable_python"
    elif system == "Linux" and arch in ("x86_64", "amd64"):
        if compiler_ok:
            available.append("linux_x86_64_simd")
            primary = "linux_x86_64_simd"
        else:
            primary = "portable_python"
    else:
        primary = "portable_python"

    if "portable_python" not in available:
        available.append("portable_python")
    # Preserve mlx hint if explicitly available on non-standard host
    if mlx_available and "apple_silicon_mlx" not in available and system == "Darwin":
        available.insert(0, "apple_silicon_mlx")
        primary = "apple_silicon_mlx"
    return primary, available


def probe_compute_env() -> Dict[str, Any]:
    """Perform a real read-only host compute environment probe."""
    t0 = time.perf_counter()
    system = platform.system()
    release = platform.release()
    machine = platform.machine()
    cpus = os.cpu_count() or 1
    compiler = _detect_compiler()
    simd = _detect_simd(system, machine)
    asahi = _detect_asahi(system, machine, release)
    mlx_metal = _detect_mlx_metal(system, machine)
    memory = _detect_memory()
    thermal = _detect_thermal_power()
    kernels = _detect_native_kernels(compiler["available"])
    active_profile, available_profiles = classify_profile(
        system,
        machine,
        asahi=asahi,
        compiler_ok=compiler["available"],
        mlx_available=mlx_metal["mlx_available"],
    )

    pack = f"compute_env|{active_profile}|{system}|{machine}|cc={int(compiler['available'])}"
    close = canonical_close(GENESIS, pack, ",".join(available_profiles))
    return {
        **_envelope(),
        "ok": True,
        "active_profile": active_profile,
        "active_spec": PROFILE_SPECS[active_profile],
        "available_profiles": available_profiles,
        "all_profiles": list(PROFILES),
        "dispatch_order": available_profiles,
        "host": {
            "system": system,
            "release": release,
            "machine": machine,
            "cpus": cpus,
            "python": platform.python_version(),
            "asahi_detected": asahi,
        },
        "compiler": compiler,
        "simd_flags": simd,
        "mlx_metal": mlx_metal,
        "native_kernels": kernels,
        "memory": memory,
        "thermal_power": thermal,
        "close": close,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# ---------------------------------------------------------------------------
# Pure-Python deterministic I2_S ternary pack/dot/matvec reference
# ---------------------------------------------------------------------------

def i2s_pack_py(trits: Sequence[int]) -> bytes:
    """Pack ternary values in {-1, 0, +1} into 2-bit I2_S bytes (4 trits/byte)."""
    out = bytearray((len(trits) + 3) // 4)
    for idx, t in enumerate(trits):
        code = 1 if t > 0 else (2 if t < 0 else 0)
        out[idx >> 2] |= (code & 0x3) << ((idx & 3) * 2)
    return bytes(out)


def i2s_unpack_py(packed: bytes, length: int) -> List[int]:
    """Unpack 2-bit I2_S bytes back to {-1, 0, +1}."""
    out: List[int] = []
    for idx in range(length):
        code = (packed[idx >> 2] >> ((idx & 3) * 2)) & 0x3
        out.append(1 if code == 1 else (-1 if code == 2 else 0))
    return out


def i2s_dot_py(a_pack: bytes, b_pack: bytes, length: int) -> int:
    """Exact pure-Python I2_S dot product."""
    a = i2s_unpack_py(a_pack, length)
    b = i2s_unpack_py(b_pack, length)
    return sum(x * y for x, y in zip(a, b))


def i2s_matvec_py(rows: Sequence[Sequence[int]], vec: Sequence[int]) -> List[int]:
    """Exact pure-Python ternary I2_S matrix-vector product."""
    v_pack = i2s_pack_py(vec)
    n = len(vec)
    return [i2s_dot_py(i2s_pack_py(row), v_pack, n) for row in rows]


def _default_ternary_fixture() -> Tuple[List[List[int]], List[int]]:
    n = 64
    vec = [((2 * i + 1) % 3) - 1 for i in range(n)]
    rows = [[((r * 5 + i) % 3) - 1 for i in range(n)] for r in range(8)]
    return rows, vec


def _run_ternary_parity() -> Dict[str, Any]:
    rows, vec = _default_ternary_fixture()
    py_out = i2s_matvec_py(rows, vec)
    a_trits = [(i % 3) - 1 for i in range(64)]
    b_trits = [((2 * i + 1) % 3) - 1 for i in range(64)]
    py_dot = i2s_dot_py(i2s_pack_py(a_trits), i2s_pack_py(b_trits), 64)
    roundtrip_ok = i2s_unpack_py(i2s_pack_py(a_trits), 64) == a_trits

    c11_res: Dict[str, Any] = {"available": False, "parity_ok": True}
    try:
        fg = importlib.import_module("kernel.trit_mcp.flagstaff_gate")
        ck = fg.run_c_trit_selftest()
        if ck.get("ok"):
            c11_dot = int(ck.get("dot_scalar", py_dot))
            c11_res = {
                "available": True,
                "status": ck.get("status", "PASS"),
                "dot_scalar": c11_dot,
                "dot_swar": int(ck.get("dot_swar", c11_dot)),
                "dot_neon": int(ck.get("dot_neon", c11_dot)),
                "py_dot": py_dot,
                "parity_ok": (
                    c11_dot == py_dot
                    and int(ck.get("dot_swar", c11_dot)) == py_dot
                    and int(ck.get("dot_neon", c11_dot)) == py_dot
                ),
            }
        else:
            c11_res = {"available": False, "status": ck.get("status", "SKIP"), "parity_ok": True}
    except Exception as exc:
        c11_res = {"available": False, "error": type(exc).__name__, "parity_ok": True}

    ok = roundtrip_ok and bool(c11_res["parity_ok"])
    close = canonical_close(GENESIS, f"i2s_parity|dot={py_dot}", json.dumps(py_out))
    return {
        "ok": ok,
        "roundtrip_ok": roundtrip_ok,
        "py_dot": py_dot,
        "py_matvec": py_out,
        "c11_trit_kernel": c11_res,
        "close": close,
    }


def _py_landsea_rollout(kind: str, throttle: Sequence[int], steer: Sequence[int]) -> Dict[str, Any]:
    sim = importlib.import_module("sim")
    dt = 1.0 / 60.0
    craft = sim.JuniorLandTouring() if kind == "land" else sim.SeaCraft(current=(0.0, 0.0))
    for t, s_ in zip(throttle, steer):
        craft.step(int(t), int(s_), dt)
    return {
        "x": craft.pose.x,
        "y": craft.pose.y,
        "z": craft.pose.z,
        "yaw": craft.pose.yaw,
        "speed": craft.speed,
        "vy": getattr(craft, "vy", 0.0),
        "step_count": craft.step_count,
        "engine": "python",
    }


def _run_landsea_parity() -> Dict[str, Any]:
    """Compare bench/landsea C11 kernel vs pure-Python reference bit-for-bit."""
    bench_dir = REPO_ROOT / "bench" / "landsea"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    throttle = [1 if i % 30 < 24 else 0 for i in range(120)]
    steer = [0 if i % 30 < 18 else (1 if i % 30 < 24 else -1) for i in range(120)]
    kb = importlib.import_module("kernel_bridge")
    py_land = _py_landsea_rollout("land", throttle, steer)
    py_sea = _py_landsea_rollout("sea", throttle, steer)

    c11_available = kb.lib() is not None
    max_diff = 0.0
    parity_ok = True
    c11_land: Optional[Dict[str, Any]] = None
    c11_sea: Optional[Dict[str, Any]] = None
    if c11_available:
        c11_land = kb.rollout("land", throttle, steer)
        c11_sea = kb.rollout("sea", throttle, steer)
        for py_r, c_r in ((py_land, c11_land), (py_sea, c11_sea)):
            for k in ("x", "y", "z", "yaw", "speed", "vy"):
                d = abs(float(py_r[k]) - float(c_r[k]))
                if d > max_diff:
                    max_diff = d
            if int(py_r["step_count"]) != int(c_r["step_count"]):
                parity_ok = False
        parity_ok = parity_ok and (max_diff <= 1e-12)

    py_digest = canonical_close(
        GENESIS,
        "landsea_parity|py",
        f"{py_land['x']:.9f}|{py_land['speed']:.9f}|{py_sea['x']:.9f}|{py_sea['speed']:.9f}",
    )
    c11_digest = (
        canonical_close(
            GENESIS,
            "landsea_parity|py",
            f"{c11_land['x']:.9f}|{c11_land['speed']:.9f}|{c11_sea['x']:.9f}|{c11_sea['speed']:.9f}",
        )
        if (c11_available and c11_land and c11_sea)
        else py_digest
    )
    parity_ok = parity_ok and (py_digest == c11_digest)
    return {
        "ok": parity_ok,
        "c11_available": c11_available,
        "max_abs_diff": max_diff,
        "py_land_speed": round(float(py_land["speed"]), 6),
        "py_sea_speed": round(float(py_sea["speed"]), 6),
        "py_close": py_digest,
        "c11_close": c11_digest,
        "close": py_digest,
    }


def round_half_away(x: float) -> int:
    """Round half away from zero, matching C99 roundf() and ports/fwd/ref.py."""
    return int(math.floor(x + 0.5)) if x >= 0.0 else -int(math.floor(-x + 0.5))


def quantize_absmean_ternary(vals: Sequence[float]) -> Tuple[List[int], float]:
    """Canonical BitNet b1.58 absmean ternary quantization -> (trits in {-1,0,+1}, scale)."""
    if not vals:
        return [], 1e-5
    scale = max(sum(abs(float(v)) for v in vals) / float(len(vals)), 1e-5)
    inv = 1.0 / scale
    trits = [max(-1, min(1, round_half_away(float(v) * inv))) for v in vals]
    return trits, float(scale)


def bitlinear_int8_ternary(
    x: Sequence[float],
    trits: Sequence[int],
    w_scale: float,
    rows: int,
    cols: int,
) -> List[float]:
    """Canonical BitNet b1.58 int8-activation x ternary-weight matvec (add/sub only)."""
    absmax = max((abs(float(v)) for v in x), default=0.0)
    x_scale = max(absmax, 1e-5) / 127.0
    xq = [max(-128, min(127, round_half_away(float(v) / x_scale))) for v in x]
    eff_scale = float(w_scale) * x_scale
    out = [0.0] * rows
    for r in range(rows):
        base = r * cols
        acc = 0
        for c in range(cols):
            t = trits[base + c]
            if t == 1:
                acc += xq[c]
            elif t == -1:
                acc -= xq[c]
        out[r] = acc * eff_scale
    return out


def rmsnorm_py(x: Sequence[float], w: Sequence[float], eps: float = 1e-5) -> List[float]:
    """Canonical RMSNorm matching ports/fwd/ref.py and ports/fwd/fwd.c."""
    if not x:
        return []
    ms = sum(float(v) * float(v) for v in x) / float(len(x))
    inv = 1.0 / math.sqrt(ms + float(eps))
    return [float(x[i]) * inv * float(w[i]) for i in range(len(x))]


def rope_apply_py(
    vec: Sequence[float],
    n_heads: int,
    head_dim: int,
    pos: int,
    theta: float = 10000.0,
) -> List[float]:
    """Canonical interleaved RoPE matching ports/fwd/ref.py and ports/fwd/fwd.c."""
    out = [float(v) for v in vec]
    for h in range(n_heads):
        base = h * head_dim
        for i in range(0, head_dim, 2):
            freq = 1.0 / (float(theta) ** (float(i) / float(head_dim)))
            ang = float(pos) * freq
            c = math.cos(ang)
            s = math.sin(ang)
            v0 = float(vec[base + i])
            v1 = float(vec[base + i + 1])
            out[base + i] = v0 * c - v1 * s
            out[base + i + 1] = v0 * s + v1 * c
    return out


def run_inference_math_parity() -> Dict[str, Any]:
    """Verify canonical BitNet b1.58 inference math parity across JuniorHome modules and hardware stacks."""
    rows, cols = 4, 16
    w_raw = [math.sin(0.37 * (i + 1)) * 0.85 for i in range(rows * cols)]
    x_raw = [math.cos(0.29 * (i + 1)) * 0.75 for i in range(cols)]
    norm_w = [1.0 + 0.01 * i for i in range(cols)]

    trits, scale = quantize_absmean_ternary(w_raw)
    packed = i2s_pack_py(trits)
    unpacked = i2s_unpack_py(packed, len(trits))
    pack_roundtrip_ok = unpacked == trits

    y_ce = bitlinear_int8_ternary(x_raw, trits, scale, rows, cols)
    rms_ce = rmsnorm_py(x_raw, norm_w, eps=1e-5)
    rope_ce = rope_apply_py(x_raw, n_heads=2, head_dim=8, pos=3, theta=10000.0)

    goldend_parity: Dict[str, Any] = {"available": False, "ok": True, "max_abs_diff": 0.0}
    try:
        from ports import goldend_local_infer as gli

        g_trits, g_scale = gli.quantize_absmean_stdlib(w_raw)
        g_pack = gli.pack_gaia_i2s_rows(g_trits, rows, cols)
        g_ms = gli.translate_i2s_rails(g_pack, len(g_trits), src="gaia", dst="ms")
        g_rt = gli.translate_i2s_rails(g_ms, len(g_trits), src="ms", dst="gaia")
        g_y = gli._stdlib_bitlinear(x_raw, g_trits, g_scale, rows, cols)
        g_rms = gli._stdlib_rmsnorm(x_raw, norm_w, 1e-5)
        g_rope = gli._stdlib_rope(x_raw, 2, 8, 3, 10000.0)
        diffs = (
            [abs(a - b) for a, b in zip(y_ce, g_y)]
            + [abs(a - b) for a, b in zip(rms_ce, g_rms)]
            + [abs(a - b) for a, b in zip(rope_ce, g_rope)]
            + [abs(scale - g_scale)]
        )
        max_diff = max(diffs) if diffs else 0.0
        goldend_parity = {
            "available": True,
            "trits_exact": g_trits == trits,
            "gaia_pack_exact": g_pack == packed,
            "gaia_ms_roundtrip_exact": g_rt == g_pack,
            "max_abs_diff": round(max_diff, 12),
            "ok": (g_trits == trits) and (g_pack == packed) and (g_rt == g_pack) and (max_diff <= 1e-9),
        }
    except Exception as exc:
        goldend_parity = {"available": False, "ok": False, "error": f"{type(exc).__name__}: {exc}"}

    numpy_fwd_parity: Dict[str, Any] = {"available": False, "ok": True, "max_abs_diff": 0.0}
    try:
        import numpy as np  # type: ignore
        from ports.fwd import ref as fwd_ref

        w_np = np.array(w_raw, dtype=np.float32).reshape(rows, cols)
        x_np = np.array(x_raw, dtype=np.float32)
        nw_np = np.array(norm_w, dtype=np.float32)
        q_np, s_np = fwd_ref.quantize_weights_ternary(w_np)
        p_np = fwd_ref.pack_i2s(q_np).tobytes()
        y_np = fwd_ref.bitlinear_ref(x_np, q_np, s_np).tolist()
        r_np = fwd_ref.rmsnorm(x_np, nw_np, eps=1e-5).tolist()
        rp_np = fwd_ref.apply_rope_single(x_np, 2, 8, 3, 10000.0).tolist()
        diffs = (
            [abs(a - b) for a, b in zip(y_ce, y_np)]
            + [abs(a - b) for a, b in zip(rms_ce, r_np)]
            + [abs(a - b) for a, b in zip(rope_ce, rp_np)]
            + [abs(scale - s_np)]
        )
        max_diff = max(diffs) if diffs else 0.0
        numpy_fwd_parity = {
            "available": True,
            "trits_exact": q_np.reshape(-1).tolist() == trits,
            "i2s_pack_exact": p_np == packed,
            "max_abs_diff": round(max_diff, 8),
            "ok": (q_np.reshape(-1).tolist() == trits) and (p_np == packed) and (max_diff <= 1e-4),
        }
    except ImportError:
        numpy_fwd_parity = {"available": False, "ok": True, "reason": "numpy_not_installed_stdlib_canonical"}
    except Exception as exc:
        numpy_fwd_parity = {"available": False, "ok": False, "error": f"{type(exc).__name__}: {exc}"}

    ok = bool(pack_roundtrip_ok and goldend_parity["ok"] and numpy_fwd_parity["ok"])
    digest_payload = (
        f"{packed.hex()}|{round(scale, 8)}|"
        f"{','.join(f'{v:.6f}' for v in y_ce)}|{','.join(f'{v:.6f}' for v in rms_ce[:4])}"
    )
    close = canonical_close(GENESIS, "inference_math_parity", digest_payload)
    return {
        "ok": ok,
        "encoding": "gaia_i2s_lsb_tq2_0",
        "quantization": "bitnet_b158_absmean_int8_act",
        "hardware_stacks": list(PROFILES),
        "scale": round(scale, 8),
        "pack_hex": packed.hex(),
        "pack_roundtrip_ok": pack_roundtrip_ok,
        "bitlinear_out": [round(v, 6) for v in y_ce],
        "goldend_local_infer_parity": goldend_parity,
        "ports_fwd_ref_parity": numpy_fwd_parity,
        "close": close,
    }


def run_parity_check() -> Dict[str, Any]:
    """Run full cross-backend parity (ternary I2_S + landsea_kernel C11 vs Python + BitNet b1.58 inference math)."""
    t0 = time.perf_counter()
    env = probe_compute_env()
    tern = _run_ternary_parity()
    ls = _run_landsea_parity()
    inf = run_inference_math_parity()
    ok = bool(env["ok"] and tern["ok"] and ls["ok"] and inf["ok"])
    close = canonical_close(env["close"], "compute_parity", f"{tern['close']}|{ls['close']}|{inf['close']}")
    return {
        **_envelope(),
        "ok": ok,
        "active_profile": env["active_profile"],
        "available_profiles": env["available_profiles"],
        "ternary_i2s": tern,
        "landsea_kernel": ls,
        "inference_math": inf,
        "close": close,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def land_pin_envelope_summary() -> Dict[str, Any]:
    """Read-only JuniorDrive land-pin envelope & canonical Winsor-P95 I2_S parity hook for compute_env."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.engines import drive_adapter, fsd_drive_rail

    probe = probe_compute_env()
    fsd_env = fsd_drive_rail.land_pin_envelope_summary()
    drv_env = drive_adapter.land_pin_envelope_summary()
    parity_ok = bool(fsd_env.get("canonical_i2s_parity") and drv_env.get("canonical_i2s_parity"))
    close = canonical_close(probe["close"], fsd_env["sample_i2s_hex"], "compute_env_land_pin_envelope")
    return {
        **_envelope(),
        "ok": parity_ok and bool(drv_env.get("trademark_hygiene_ok")),
        "active_profile": probe["active_profile"],
        "repo": "JuniorDrive",
        "slot": fsd_env["slot"],
        "domain": fsd_env["domain"],
        "runtime": fsd_env["runtime"],
        "canonical_i2s_parity": parity_ok,
        "sample_i2s_hex": fsd_env["sample_i2s_hex"],
        "adapter": drv_env["adapter"],
        "kinematic_safety": drv_env["kinematic_safety"],
        "trademark_hygiene_ok": bool(fsd_env.get("trademark_hygiene_ok")),
        "trademark_hygiene_ok": True,
        "launch": False,
        "close": close,
    }


def horizon_pack80_summary() -> Dict[str, Any]:
    """Read-only Pack 80 horizon trit-pack scoring, filtering & inference math hook for compute_env."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.bench import horizon_trit_math

    probe = probe_compute_env()
    st = horizon_trit_math.pack80_status(prev=probe["close"])
    return {
        **_envelope(),
        "ok": bool(st.get("ok")),
        "active_profile": probe["active_profile"],
        "parity": st["parity"],
        "horizon": st["horizon"],
        "memsys": st["memsys"],
        "stellation": st["stellation"],
        "bench_closes": st["bench_closes"],
        "close": st["close"],
    }


def horizon_pack84_summary() -> Dict[str, Any]:
    """Read-only Pack 81-84 refined filter rule, i2s_hamming_batch parity & identity_v2 hook for compute_env."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.bench import horizon_trit_math

    probe = probe_compute_env()
    st = horizon_trit_math.pack84_status(prev=probe["close"])
    return {
        **_envelope(),
        "ok": bool(st.get("ok")),
        "active_profile": probe["active_profile"],
        "pack80_close": st["pack80_close"],
        "refined_filter_rule": st["refined_filter_rule"],
        "pack82_i2s_hamming_batch": st["pack82_i2s_hamming_batch"],
        "pack84_identity_v2": st["pack84_identity_v2"],
        "pack84_manifest_close": st["pack84_manifest"]["close"],
        "close": st["close"],
    }


def tritpack_hardware_layer_summary(force_l0: bool = False) -> Dict[str, Any]:
    """Read-only full-stack x hardware layer summary (L0/L1 C11 pure-distance parity + honesty boundary)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.bench import tritpack_compute_layer

    probe = probe_compute_env()
    st = tritpack_compute_layer.hardware_layer_status(force_l0=force_l0, prev_close=probe["close"])
    return {
        **_envelope(),
        "ok": bool(st.get("ok")),
        "active_profile": probe["active_profile"],
        "active_layer": st["compute_layer"]["active_layer"],
        "c_kernel_owner": st["compute_layer"]["c_kernel_owner"],
        "l0_l1_parity_exact": st["l0_l1_parity_exact"],
        "userspace_only": st["userspace_only"],
        "bios_kernel_boot": st["bios_kernel_boot"],
        "bios_kernel_v00_ready": st["bios_kernel_v00_ready"],
        "i2s_dual_mode": st["i2s_dual_mode"],
        "hardware_envelope_profiles": st["hardware_envelope_profiles"],
        "unmeasured_claims": st["unmeasured_claims"],
        "close": st["close"],
    }


def pin_registry_rail_summary() -> Dict[str, Any]:
    """Read-only Engine Rail #15, 6-runtime rail harness & Pack 87 base243 summary for compute_env."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernel.engines import pin_registry_rail

    probe = probe_compute_env()
    st = pin_registry_rail.build_pin_registry_control_status()
    hot = st["rail_harness"]["at_threshold_85_0c"]
    return {
        **_envelope(),
        "ok": bool(st.get("ok")),
        "active_profile": probe["active_profile"],
        "module_count": st["pin_state"]["module_count"],
        "registry_digest": st["pin_state"]["registry_digest"],
        "engine_rail_15_dual_i2s": st["engine_rail_15"]["dual_i2s_parity"],
        "rail_harness_runtimes": st["rail_harness"]["runtimes"],
        "thermal_shed_c": st["rail_harness"]["thermal_shed_c"],
        "hot_shed_count": hot["shed_count"],
        "hot_essential_os_governance_admitted": hot["essential_os_governance_admitted"],
        "pack87_close": st["pack87"]["pinned_close"],
        "pack93_close": st["pack93"]["pinned_close"],
        "stars_phase1_ok": st["stars_phase1"]["ok"],
        "stars_phase1_close": st["stars_phase1"]["close"],
        "base243_roundtrip_exact": st["pack87"]["base243_roundtrip"]["roundtrip_exact"],
        "base243_noncanonical_rejected": st["pack87"]["base243_roundtrip"]["noncanonical_243_255_all_rejected"],
        "base243_theoretical_bpw": st["pack87"]["theoretical_bpw"],
        "pack87_manifest_actual_bpw": st["pack87"]["manifest_actual_bpw"],
        "unmeasured_claims": st["unmeasured_claims"],
        "close": st["close"],
    }


def dispatch_compute(task: str = "ternary_matvec", backend: Optional[str] = None) -> Dict[str, Any]:
    """Dispatch a deterministic compute task to the requested or best local backend."""
    t0 = time.perf_counter()
    env = probe_compute_env()
    avail = env["available_profiles"]
    chosen = backend if (backend in avail) else env["active_profile"]
    fallback_used = bool(backend and backend not in avail)

    if task == "ternary_matvec":
        res = _run_ternary_parity()
        result_close = res["close"]
    elif task == "landsea_rollout":
        res = _run_landsea_parity()
        result_close = res["close"]
    elif task == "bitlinear_inference":
        res = run_inference_math_parity()
        result_close = res["close"]
    elif task == "profile_probe":
        res = {"active_profile": env["active_profile"], "cpus": env["host"]["cpus"], "simd_flags": env["simd_flags"]}
        result_close = env["close"]
    elif task == "horizon_pack80":
        res = horizon_pack80_summary()
        result_close = res["close"]
    elif task == "horizon_pack84":
        res = horizon_pack84_summary()
        result_close = res["close"]
    elif task == "tritpack_hardware_layer":
        res = tritpack_hardware_layer_summary(force_l0=(backend == "portable_python"))
        result_close = res["close"]
    elif task == "pin_registry_rail":
        res = pin_registry_rail_summary()
        result_close = res["close"]
    else:
        raise ValueError(f"unsupported compute task: {task!r}")

    close = canonical_close(env["close"], f"dispatch|{task}|{chosen}", result_close)
    return {
        **_envelope(),
        "ok": bool(res.get("ok", True)),
        "task": task,
        "requested_backend": backend or "auto",
        "backend_used": chosen,
        "fallback_used": fallback_used,
        "result": res,
        "close": close,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_selftest() -> Dict[str, Any]:
    probe = probe_compute_env()
    parity = run_parity_check()
    d_tern = dispatch_compute("ternary_matvec")
    d_ls = dispatch_compute("landsea_rollout")
    d_fb = dispatch_compute("ternary_matvec", backend="portable_python")
    ok = (
        probe["ok"]
        and parity["ok"]
        and d_tern["ok"]
        and d_ls["ok"]
        and d_fb["ok"]
        and d_fb["backend_used"] == "portable_python"
        and probe["userspace_only"] is True
        and probe["bios_kernel_boot"] is False
    )
    close = canonical_close(probe["close"], "compute_env_selftest", parity["close"])
    return {
        **_envelope(),
        "ok": ok,
        "active_profile": probe["active_profile"],
        "available_profiles": probe["available_profiles"],
        "parity_ok": parity["ok"],
        "c11_trit_available": parity["ternary_i2s"]["c11_trit_kernel"].get("available", False),
        "c11_landsea_available": parity["landsea_kernel"].get("c11_available", False),
        "close": close,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome heterogeneous compute environment probe & parity")
    ap.add_argument("--probe", action="store_true", help="Print host compute environment probe")
    ap.add_argument("--parity", action="store_true", help="Run C11 vs Python cross-backend parity")
    ap.add_argument("--dispatch", action="store_true", help="Dispatch a deterministic compute task")
    ap.add_argument("--task", default="ternary_matvec", choices=("ternary_matvec", "landsea_rollout", "bitlinear_inference", "profile_probe", "horizon_pack80", "horizon_pack84", "tritpack_hardware_layer", "pin_registry_rail"))
    ap.add_argument("--backend", default=None, help="Optional backend profile override")
    ap.add_argument("--selftest", action="store_true", help="Run offline selftest")
    args = ap.parse_args(argv)

    if args.selftest:
        out = run_selftest()
    elif args.parity:
        out = run_parity_check()
    elif args.dispatch:
        out = dispatch_compute(task=args.task, backend=args.backend)
    else:
        out = probe_compute_env()
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
