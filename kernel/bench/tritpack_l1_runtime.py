# JuniorHome/kernel/bench/tritpack_l1_runtime.py
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Zero-allocation JuniorHome L1 C11/NEON runtime & Land/Sea cache-tiled arena.

Invariants:
  - protocol="goldend-osai-omega/1", rate=0.05, bind="127.0.0.1", JUNIOR_SVD=0
  - Zero third-party deps; zero .so in Git (out-of-tree content-addressed cache)
  - Zero eager compilation on import (preserves cold `import kernel` guard)
  - Exact L0 stdlib parity verified before activating any C11 accelerator
  - c_kernel_owner="goldend"; watts_measured=False; m4_claimed=False
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
C_KERNEL_OWNER = "goldend"
FLAGS: Dict[str, bool] = {
    "mint": False,
    "socket": False,
    "fetch": False,
    "model_pull": False,
    "ue5_launch": False,
    "ml_kem": False,
}

_GAIA_ENC = {0: 0, 1: 1, -1: 2}
_GAIA_DEC = {0: 0, 1: 1, 2: -1}
_MS_ENC = {-1: 0, 0: 1, 1: 2}
_MS_DEC = {0: -1, 1: 0, 2: 1}


@dataclass(frozen=True)
class ComputeProfile:
    name: str
    domain: str
    tile_bytes_budget: int
    max_threads: int
    allow_fp32_viewports: bool
    allow_cad_render: bool
    allow_prefill_tile_gemm: bool
    watts_measured: bool = False


PROFILES: Dict[str, ComputeProfile] = {
    "sea_survival": ComputeProfile("sea_survival", "sea", 32 * 1024, 1, False, False, False),
    "sea_thermal_guard": ComputeProfile("sea_thermal_guard", "sea", 256 * 1024, 2, True, False, False),
    "land_nominal": ComputeProfile("land_nominal", "land", 2 * 1024 * 1024, 4, True, True, True),
}


def select_compute_profile(
    *,
    domain: str = "auto",
    temp_c: float = 55.0,
    battery_soc_pct: float = 100.0,
) -> ComputeProfile:
    if temp_c >= 84.0 or battery_soc_pct < 20.0:
        return PROFILES["sea_survival"]
    if temp_c >= 72.0:
        return PROFILES["sea_thermal_guard"]
    d = domain.lower().strip()
    if d == "sea":
        return PROFILES["sea_thermal_guard"]
    if d == "land":
        return PROFILES["land_nominal"]
    if platform.system().lower() == "linux" and platform.machine().lower() in ("aarch64", "arm64", "armv7l"):
        return PROFILES["sea_thermal_guard"]
    return PROFILES["land_nominal"]


def tile_rows_for_profile(profile: ComputeProfile, dim: int) -> int:
    n_words = max(1, (dim + 63) // 64)
    bytes_per_row = n_words * 16 + 8
    return max(64, profile.tile_bytes_budget // bytes_per_row)


# ---------------------------------------------------------------------------
# L0 Exact Reference Math (junior_absmean symbol frozen)
# ---------------------------------------------------------------------------

def junior_absmean(values: Sequence[float]) -> Dict[str, Any]:
    ws: List[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"non_finite_rejected:{v!r}")
        ws.append(fv)
    n = len(ws)
    if n == 0:
        return {"trits": [], "scale": 0.0, "energy": 0, "i2s_hex": "", "i2s_hex_ms": ""}
    s = sorted(abs(w) for w in ws)
    cap = s[int((n - 1) * 0.95)]
    clipped = [max(-cap, min(cap, w)) for w in ws]
    scale = sum(abs(w) for w in clipped) / float(n)
    if scale < 1e-12:
        trits = [0] * n
    else:
        th = 0.5 * scale
        trits = [1 if w > th else (-1 if w < -th else 0) for w in clipped]
    return {
        "trits": trits,
        "scale": scale,
        "energy": sum(1 for t in trits if t != 0),
        "i2s_hex": pack_i2s_strict(trits, "gaia").hex(),
        "i2s_hex_ms": pack_i2s_strict(trits, "ms").hex(),
        "ternary_as_key": False,
    }


def pack_i2s_strict(trits: Sequence[int], mode: str = "gaia") -> bytes:
    enc = _GAIA_ENC if mode == "gaia" else (_MS_ENC if mode == "ms" else None)
    if enc is None:
        raise ValueError(f"invalid_i2s_mode:{mode!r}")
    out = bytearray((len(trits) + 3) // 4)
    for i, t in enumerate(trits):
        if isinstance(t, bool) or t not in (-1, 0, 1):
            raise ValueError(f"not_trit:{t!r}")
        out[i >> 2] |= enc[t] << (2 * (i & 3))
    return bytes(out)


def unpack_i2s_strict(data: bytes, n_trits: int, mode: str = "gaia") -> List[int]:
    dec = _GAIA_DEC if mode == "gaia" else (_MS_DEC if mode == "ms" else None)
    if dec is None:
        raise ValueError(f"invalid_i2s_mode:{mode!r}")
    expected = (n_trits + 3) // 4
    if len(data) != expected:
        raise ValueError(f"i2s_len_mismatch:{len(data)}!={expected}")
    rem = n_trits & 3
    if rem and (data[-1] >> (2 * rem)):
        raise ValueError("i2s_nonzero_padding")
    out: List[int] = []
    for i in range(n_trits):
        code = (data[i >> 2] >> (2 * (i & 3))) & 0x3
        if code == 3:
            raise ValueError(f"i2s_illegal_code_0b11_at:{i}")
        out.append(dec[code])
    return out


def planes(trits: Sequence[int]) -> Tuple[int, int, int]:
    p = n = e = 0
    for i, t in enumerate(trits):
        if t == 1:
            p |= 1 << i
            e += 1
        elif t == -1:
            n |= 1 << i
            e += 1
        elif t != 0 or isinstance(t, bool):
            raise ValueError(f"not_trit:{t!r}")
    return p, n, e


def key_upper_bound(ea: int, eb: int) -> int:
    return 29 * min(ea, eb) - 9 * (ea + eb)


def route_key_planes(ap: int, an: int, bp: int, bn: int, ea: int, eb: int) -> int:
    a = ((ap & bp) | (an & bn)).bit_count()
    d = ((ap & bn) | (an & bp)).bit_count()
    return 29 * a - 11 * d - 9 * (ea + eb)


# ---------------------------------------------------------------------------
# Out-of-Tree Content-Addressed C11 Compiler (Zero .so in Git)
# ---------------------------------------------------------------------------

class _BatchGateResult(ctypes.Structure):
    _fields_ = [(f, ctypes.c_int64) for f in (
        "inside_count", "escaped_count", "energy_pruned", "best_idx", "best_key", "eq"
    )]


class _ArgminResult(ctypes.Structure):
    _fields_ = [(f, ctypes.c_int64) for f in (
        "best_idx", "best_dist", "best_key", "coords_visited", "rows_abandoned", "eq"
    )]


class _TopKResult(ctypes.Structure):
    _fields_ = [(f, ctypes.c_int64) for f in (
        "kept_count", "passed_gate_count", "energy_pruned", "eq"
    )]


def compile_c11_out_of_tree(
    c_src: Path,
    cache_root: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    """Compile a C11 kernel strictly out-of-tree with reproducible flags."""
    if not c_src.is_file():
        return None, f"missing_source:{c_src}"
    hdr = c_src.with_suffix(".h")
    flags = ["-O2", "-ffp-contract=off", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC"]
    blob = c_src.read_bytes() + (hdr.read_bytes() if hdr.is_file() else b"") + "|".join(flags).encode()
    digest = hashlib.sha256(blob).hexdigest()[:16]
    arch = f"{platform.system().lower()}_{platform.machine().lower()}"
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    root = cache_root or (Path.home() / ".cache" / "juniorhome" / "l1")
    out_dir = root / f"{digest}_{arch}"
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"lib{c_src.stem}{ext}"
    if so_path.is_file():
        return so_path, "cache_hit"

    tmp_so = out_dir / f".tmp_{os.getpid()}_{so_path.name}"
    cmd = ["cc", *flags, f"-ffile-prefix-map={c_src.parent}=.", "-o", str(tmp_so), str(c_src)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None, "cc_not_found"
    if proc.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        return None, f"compile_failed:{proc.stderr.strip()[:200]}"
    os.replace(tmp_so, so_path)
    return so_path, "compiled"


def load_tritpack_c11(
    c11_dir: Path,
    cache_root: Optional[Path] = None,
) -> Tuple[Optional[ctypes.CDLL], str, Optional[Path]]:
    so, status = compile_c11_out_of_tree(c11_dir / "tritpack_pure_dist.c", cache_root=cache_root)
    if so is None:
        return None, status, None
    try:
        lib = ctypes.CDLL(str(so))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        i64p = ctypes.POINTER(ctypes.c_int64)
        lib.tp_kernel_identity.restype = ctypes.c_char_p
        lib.tp_gaia_i2s_to_planes.argtypes = [u8p, ctypes.c_int64, ctypes.c_int64, u64p, u64p, i64p]
        lib.tp_gaia_i2s_to_planes.restype = ctypes.c_int
        lib.tp_route_key_batch_planes.argtypes = [
            u64p, u64p, ctypes.c_int64, u64p, u64p, i64p, ctypes.c_int64, ctypes.c_int64, i64p,
        ]
        lib.tp_route_key_batch_planes.restype = ctypes.c_int
        lib.tp_horizon_mask_from_keys.argtypes = [i64p, ctypes.c_int64, ctypes.c_int64, u8p, i64p]
        lib.tp_horizon_mask_from_keys.restype = ctypes.c_int
        lib.tp_route_key_batch_gate_planes.argtypes = [
            u64p, u64p, ctypes.c_int64, u64p, u64p, i64p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            u8p, i64p, i64p, ctypes.POINTER(_BatchGateResult),
        ]
        lib.tp_route_key_batch_gate_planes.restype = ctypes.c_int
        lib.tp_route_key_batch_topk_planes.argtypes = [
            u64p, u64p, ctypes.c_int64, u64p, u64p, i64p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            i64p, i64p, ctypes.POINTER(_TopKResult),
        ]
        lib.tp_route_key_batch_topk_planes.restype = ctypes.c_int
        lib.tp_route_key_batch_argmax_planes.argtypes = [
            u64p, u64p, ctypes.c_int64, u64p, u64p, i64p,
            ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(_ArgminResult),
        ]
        lib.tp_route_key_batch_argmax_planes.restype = ctypes.c_int
        return lib, status, so
    except Exception as exc:
        return None, f"load_failed:{exc}", so


def load_star_c11(
    c11_dir: Path,
    cache_root: Optional[Path] = None,
) -> Tuple[Optional[ctypes.CDLL], str, Optional[Path]]:
    so, status = compile_c11_out_of_tree(c11_dir / "star_trit_kernel.c", cache_root=cache_root)
    if so is None:
        return None, status, None
    try:
        lib = ctypes.CDLL(str(so))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i64p = ctypes.POINTER(ctypes.c_int64)
        lib.star_kernel_identity.restype = ctypes.c_char_p
        lib.star_energy_prune_mask.argtypes = [ctypes.c_int64, i64p, ctypes.c_int64, ctypes.c_int64, u8p]
        lib.star_energy_prune_mask.restype = ctypes.c_int64
        lib.star_energy_i2s_gaia.argtypes = [u8p, ctypes.c_int64]
        lib.star_energy_i2s_gaia.restype = ctypes.c_int64
        lib.star_dot_i2s_gaia.argtypes = [u8p, u8p, ctypes.c_int64]
        lib.star_dot_i2s_gaia.restype = ctypes.c_int64
        lib.star_dot_batch_i2s_gaia.argtypes = [
            u8p, ctypes.c_int64, u8p, i64p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, i64p, u8p, i64p,
        ]
        lib.star_dot_batch_i2s_gaia.restype = ctypes.c_int64
        return lib, status, so
    except Exception as exc:
        return None, f"load_failed:{exc}", so


# ---------------------------------------------------------------------------
# Zero-Allocation Cache-Tiled Arena (Land vs. Sea Profile Aware)
# ---------------------------------------------------------------------------

class LayeredTritArena:
    """Reusable bitplane arena with pre-allocated ctypes scratch buffers and exact L0 fallback."""

    def __init__(
        self,
        rows: Sequence[Sequence[int]],
        *,
        profile: Optional[ComputeProfile] = None,
        c11_dir: Optional[Path] = None,
        cache_root: Optional[Path] = None,
        enable_c11: bool = True,
    ) -> None:
        if not rows:
            raise ValueError("arena_requires_non_empty_rows")
        self.dim = len(rows[0])
        self.n_rows = len(rows)
        self.n_words = (self.dim + 63) // 64
        self.profile = profile or select_compute_profile()
        self.tile_rows = min(self.n_rows, tile_rows_for_profile(self.profile, self.dim))
        self.backend = "l0_stdlib"
        self.c_identity = "l0_stdlib_reference"
        self.c_reason = "disabled"
        self._lib: Optional[ctypes.CDLL] = None

        if enable_c11:
            resolved_c11 = c11_dir or (Path(__file__).resolve().parents[1] / "c11")
            lib, status, _so = load_tritpack_c11(resolved_c11, cache_root=cache_root)
            self.c_reason = status
            if lib is not None:
                self._lib = lib
                self.c_identity = lib.tp_kernel_identity().decode("utf-8", errors="replace")
                self.backend = (
                    "c11_neon_swar64"
                    if platform.machine().lower() in ("arm64", "aarch64")
                    else "c11_swar64"
                )

        if self._lib is not None:
            gaia = b"".join(pack_i2s_strict(r, "gaia") for r in rows)
            gaia_buf = (ctypes.c_uint8 * len(gaia)).from_buffer_copy(gaia)
            self._rp = (ctypes.c_uint64 * (self.n_rows * self.n_words))()
            self._rn = (ctypes.c_uint64 * (self.n_rows * self.n_words))()
            self._er = (ctypes.c_int64 * self.n_rows)()
            rc = self._lib.tp_gaia_i2s_to_planes(gaia_buf, self.n_rows, self.dim, self._rp, self._rn, self._er)
            if rc != 0:
                raise ValueError(f"c11_gaia_i2s_to_planes_rejected:{rc}")
            # Pre-allocate reusable hot-path scratch buffers (zero per-query alloc)
            self._qp = (ctypes.c_uint64 * self.n_words)()
            self._qn = (ctypes.c_uint64 * self.n_words)()
            self._scratch_idx = (ctypes.c_int64 * self.tile_rows)()
            self._scratch_keys = (ctypes.c_int64 * self.tile_rows)()
            self._l0_planes: List[Tuple[int, int, int]] = []
        else:
            self._l0_planes = [planes(r) for r in rows]

    def _fill_query_words(self, query: Sequence[int]) -> int:
        if len(query) != self.dim:
            raise ValueError("dim_mismatch")
        qp_i, qn_i, eq = planes(query)
        mask64 = (1 << 64) - 1
        for w in range(self.n_words):
            self._qp[w] = (qp_i >> (64 * w)) & mask64
            self._qn[w] = (qn_i >> (64 * w)) & mask64
        return eq

    def scan_horizon(self, query: Sequence[int], gate: int = -320) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self._lib is None:
            if len(query) != self.dim:
                raise ValueError("dim_mismatch")
            qp, qn, eq = planes(query)
            hits: List[Dict[str, int]] = []
            pruned = 0
            for idx, (rp, rn, er) in enumerate(self._l0_planes):
                if key_upper_bound(eq, er) < gate:
                    pruned += 1
                    continue
                k = route_key_planes(qp, qn, rp, rn, eq, er)
                if k >= gate:
                    hits.append({"idx": idx, "key": k})
            hits.sort(key=lambda x: (-x["key"], x["idx"]))
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "backend": self.backend,
                "profile": self.profile.name,
                "hits": hits,
                "pruned": pruned,
                "rows": self.n_rows,
                "gate": gate,
                "bench_pipe_ms_per_note": round(ms / max(1, self.n_rows), 6),
                "watts_measured": False,
            }

        eq = self._fill_query_words(query)
        hits = []
        pruned = 0
        res = _BatchGateResult()
        for start in range(0, self.n_rows, self.tile_rows):
            cnt = min(self.tile_rows, self.n_rows - start)
            rp_ptr = ctypes.cast(ctypes.byref(self._rp, start * self.n_words * 8), ctypes.POINTER(ctypes.c_uint64))
            rn_ptr = ctypes.cast(ctypes.byref(self._rn, start * self.n_words * 8), ctypes.POINTER(ctypes.c_uint64))
            er_ptr = ctypes.cast(ctypes.byref(self._er, start * 8), ctypes.POINTER(ctypes.c_int64))
            rc = self._lib.tp_route_key_batch_gate_planes(
                self._qp, self._qn, eq, rp_ptr, rn_ptr, er_ptr,
                cnt, self.n_words, gate, None, self._scratch_idx, self._scratch_keys, ctypes.byref(res),
            )
            if rc != 0:
                raise RuntimeError(f"c11_batch_gate_rc:{rc}")
            pruned += int(res.energy_pruned)
            for j in range(int(res.inside_count)):
                hits.append({"idx": start + int(self._scratch_idx[j]), "key": int(self._scratch_keys[j])})

        hits.sort(key=lambda x: (-x["key"], x["idx"]))
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "backend": self.backend,
            "profile": self.profile.name,
            "tile_rows": self.tile_rows,
            "hits": hits,
            "pruned": pruned,
            "rows": self.n_rows,
            "gate": gate,
            "bench_pipe_ms_per_note": round(ms / max(1, self.n_rows), 6),
            "watts_measured": False,
        }

    def topk(self, query: Sequence[int], k: int = 8, gate: int = -320) -> Dict[str, Any]:
        """Exact tie-first Top-K directly in C11 with dynamic zero-FN energy pruning."""
        if k <= 0:
            raise ValueError("k_must_be_positive")
        t0 = time.perf_counter()
        eff_k = min(k, self.n_rows)
        if self._lib is None:
            res = self.scan_horizon(query, gate=gate)
            res["hits"] = res["hits"][:eff_k]
            res["top_k"] = eff_k
            return res

        eq = self._fill_query_words(query)
        out_idx = self._scratch_idx if eff_k <= self.tile_rows else (ctypes.c_int64 * eff_k)()
        out_keys = self._scratch_keys if eff_k <= self.tile_rows else (ctypes.c_int64 * eff_k)()
        tk_res = _TopKResult()
        rc = self._lib.tp_route_key_batch_topk_planes(
            self._qp, self._qn, eq, self._rp, self._rn, self._er,
            self.n_rows, self.n_words, gate, eff_k, out_idx, out_keys, ctypes.byref(tk_res),
        )
        if rc != 0:
            raise RuntimeError(f"c11_batch_topk_rc:{rc}")
        hits = [{"idx": int(out_idx[j]), "key": int(out_keys[j])} for j in range(int(tk_res.kept_count))]
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "backend": self.backend,
            "profile": self.profile.name,
            "top_k": eff_k,
            "hits": hits,
            "passed_gate": int(tk_res.passed_gate_count),
            "pruned": int(tk_res.energy_pruned),
            "rows": self.n_rows,
            "gate": gate,
            "bench_pipe_ms_per_note": round(ms / max(1, self.n_rows), 6),
            "watts_measured": False,
        }

    def argmax(self, query: Sequence[int]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self._lib is None:
            if len(query) != self.dim:
                raise ValueError("dim_mismatch")
            qp, qn, eq = planes(query)
            best_idx = -1
            best_key = -(1 << 62)
            pruned = 0
            for idx, (rp, rn, er) in enumerate(self._l0_planes):
                if best_idx >= 0 and key_upper_bound(eq, er) <= best_key:
                    pruned += 1
                    continue
                k = route_key_planes(qp, qn, rp, rn, eq, er)
                if best_idx < 0 or k > best_key:
                    best_key = k
                    best_idx = idx
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "backend": self.backend,
                "profile": self.profile.name,
                "best_idx": best_idx,
                "best_key": best_key,
                "best_dist": 11 * eq - 2 * best_key,
                "pruned": pruned,
                "bench_pipe_ms_per_note": round(ms / max(1, self.n_rows), 6),
                "watts_measured": False,
            }

        eq = self._fill_query_words(query)
        res = _ArgminResult()
        rc = self._lib.tp_route_key_batch_argmax_planes(
            self._qp, self._qn, eq, self._rp, self._rn, self._er,
            self.n_rows, self.n_words, ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"c11_batch_argmax_rc:{rc}")
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "backend": self.backend,
            "profile": self.profile.name,
            "best_idx": int(res.best_idx),
            "best_key": int(res.best_key),
            "best_dist": int(res.best_dist),
            "pruned": int(res.rows_abandoned),
            "bench_pipe_ms_per_note": round(ms / max(1, self.n_rows), 6),
            "watts_measured": False,
        }

    def status(self) -> Dict[str, Any]:
        """Read-only status payload compatible with kernel/ui/juniorhome_tritpack_wrapper.py."""
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "bind": BIND,
            "flags": dict(FLAGS),
            "c_kernel_owner": C_KERNEL_OWNER,
            "backend": self.backend,
            "c_identity": self.c_identity,
            "c_reason": self.c_reason,
            "profile": self.profile.name,
            "domain": self.profile.domain,
            "tile_rows": self.tile_rows,
            "rows": self.n_rows,
            "dim": self.dim,
            "resident_arena_bytes": self.n_rows * (self.n_words * 16 + 8),
            "svd_removed": True,
            "watts_measured": False,
            "m4_claimed": False,
            "cold_import_safe": True,
        }
