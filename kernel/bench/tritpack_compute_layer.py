#!/usr/bin/env python3
"""kernel/bench/tritpack_compute_layer.py
SPDX-License-Identifier: MIT
Protocol: goldend-osai-omega/1
Layered compute & hardware-abstraction runtime (L0 Python reference -> L1 optional C11 -> L3 goldend boundary)
codifying Packs 70-84 maths and Packs 85-90 full-stack x hardware layer design:
  - Frozen junior_absmean (Winsor-P95, 0.5*scale, 1e-9 zero-gamma floor, non-finite rejected)
  - Dual-mode I2_S codec (gaia_i2s internal [0,1,-1,0]->'24', ms_i2s boundary export ->'49')
  - Pack 76 2-bit_count route key: 29*a - 11*d - 9*(eq + er)
  - Pack 77 pure distance D = 11*eq - 2*key + query-nonzero-first early-abandon scan
  - Pack 79 across-matrix asymmetry D(q,r)-D(r,q)=11*(eq-er), event horizon & meteor curriculum
  - Pack 81/83 refined filter rule: native dim64 identity + soft all-row weights + horizon abstention
  - Slice #1 (soft meteor-weighted native centroids) & Slice #3 (F5 diversity vs ham<=20 separation)
  - Honest kernel/hardware boundary: userspace_only=True, bios_kernel_boot=False,
    bios_kernel_v00_ready=False, watts_measured=False, model_pull=False, svd=False.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import platform
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GAIA_MAP = "gaia_i2s"   # internal: 0->00, +1->01, -1->10 (LSB-first; [0,1,-1,0] -> "24")
MS_MAP = "ms_i2s"       # boundary export: -1->00, 0->01, +1->10 (LSB-first; [0,1,-1,0] -> "49")
ZERO_GAMMA_FLOOR = 1e-9
PACK84_PREV_CLOSE = "3ec0929443d5f03b"

_GAIA_ENC = {0: 0, 1: 1, -1: 2}
_GAIA_DEC = {0: 0, 1: 1, 2: -1}
_MS_ENC = {-1: 0, 0: 1, 1: 2}
_MS_DEC = {0: -1, 1: 0, 2: 1}

UNMEASURED_HARDWARE_CLAIMS: Tuple[str, ...] = (
    "32x_at_4b_efficiency_unmeasured_on_x86_host",
    "arm64_neon_87_81x_unmeasured_on_x86_host",
    "fasttouring_1_27x_unmeasured_on_x86_host",
    "apple_silicon_m4_tok_s_and_wall_watts_unmeasured",
    "bios_uefi_bare_metal_boot_not_implemented_userspace_only",
    "sqlite3_h_trit_mcpd_and_blender_glb_unmeasured_on_host",
)

HARDWARE_ENVELOPE_PROFILES: Dict[str, Dict[str, Any]] = {
    "apple_silicon_edge_primary": {
        "target_arch": "arm64",
        "backend": "mlx_metal",
        "power_envelope_w": 45,
        "cuda_required": False,
        "measured_on_this_host": False,
    },
    "arm64_linux_edge": {
        "target_arch": "aarch64",
        "backend": "c11_neon_optional",
        "power_envelope_w": 45,
        "cuda_required": False,
        "measured_on_this_host": False,
    },
    "x86_64_linux_userspace_bench": {
        "target_arch": "x86_64",
        "backend": "python_l0_optional_c11_l1",
        "power_envelope_w": None,
        "watts_measured": False,
        "cuda_required": False,
        "measured_on_this_host": True,
    },
}


def _validate_trits(vec: Sequence[int]) -> Tuple[int, ...]:
    out: List[int] = []
    for x in vec:
        if isinstance(x, bool) or x not in (-1, 0, 1):
            raise ValueError(f"non_trit_rejected:{x!r}")
        out.append(int(x))
    return tuple(out)


def junior_absmean(values: Sequence[float]) -> Tuple[int, ...]:
    """Frozen name: Winsor-P95 -> threshold 0.5*scale (1e-9 zero-gamma floor) -> trit {-1,0,1}.
    Non-finite values are rejected, never silently zeroed.
    """
    if not values:
        raise ValueError("empty_vector_rejected")
    floats: List[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"non_finite_rejected:{v!r}")
        floats.append(fv)

    abs_sorted = sorted(abs(x) for x in floats)
    n = len(abs_sorted)
    pos = 0.95 * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    p95 = abs_sorted[lo] + frac * (abs_sorted[hi] - abs_sorted[lo])

    clipped = [max(-p95, min(p95, x)) for x in floats]
    scale = sum(abs(x) for x in clipped) / n
    if scale < ZERO_GAMMA_FLOOR:
        return (0,) * n
    thresh = 0.5 * scale
    return tuple(1 if x > thresh else (-1 if x < -thresh else 0) for x in clipped)


def pack_i2s(trits: Sequence[int], i2s_map: str = GAIA_MAP) -> bytes:
    """Pack trits LSB-first (4 trits/byte, padded to multiple of 4) under explicit gaia_i2s or ms_i2s map."""
    tv = _validate_trits(trits)
    enc = _GAIA_ENC if i2s_map == GAIA_MAP else (_MS_ENC if i2s_map == MS_MAP else None)
    if enc is None:
        raise ValueError(f"unknown_i2s_map:{i2s_map}")
    pad = (-len(tv)) % 4
    padded = list(tv) + [0] * pad
    out = bytearray(len(padded) // 4)
    for bi in range(len(out)):
        b = 0
        base = bi * 4
        for j in range(4):
            b |= (enc[padded[base + j]] & 0x3) << (2 * j)
        out[bi] = b
    return bytes(out)


def unpack_i2s(raw: bytes, dim: int, i2s_map: str = GAIA_MAP) -> Tuple[int, ...]:
    """Unpack LSB-first I2_S bytes; strictly rejects invalid 0b11 trit code."""
    dec = _GAIA_DEC if i2s_map == GAIA_MAP else (_MS_DEC if i2s_map == MS_MAP else None)
    if dec is None:
        raise ValueError(f"unknown_i2s_map:{i2s_map}")
    if len(raw) * 4 < dim:
        raise ValueError("truncated_i2s_payload")
    out: List[int] = []
    for i in range(dim):
        code = (raw[i >> 2] >> ((i & 3) << 1)) & 0x3
        if code not in dec:
            raise ValueError(f"invalid_i2s_code_0b11_at:{i}")
        out.append(dec[code])
    return tuple(out)


def translate_i2s(raw: bytes, dim: int, src_map: str, dst_map: str) -> bytes:
    """Lossless labelled boundary translation (gaia_i2s <-> ms_i2s); never implicit."""
    return pack_i2s(unpack_i2s(raw, dim, src_map), dst_map)


# --- Pack 76: Bitplane representation & 2-bit_count exact key ---

def to_bitplanes(trits: Sequence[int]) -> Tuple[int, int, int]:
    """Return (pos_mask, neg_mask, energy) as Python big-ints."""
    tv = _validate_trits(trits)
    pos = 0
    neg = 0
    for i, t in enumerate(tv):
        if t == 1:
            pos |= 1 << i
        elif t == -1:
            neg |= 1 << i
    return pos, neg, pos.bit_count() + neg.bit_count()


def route_key_2bitcount(qp: int, qn: int, eq: int, rp: int, rn: int, er: int) -> int:
    """Pack 76 exact integer key: 29*a - 11*d - 9*(eq + er) using 2 bit_counts."""
    a = ((qp & rp) | (qn & rn)).bit_count()
    d = ((qp & rn) | (qn & rp)).bit_count()
    return 29 * a - 11 * d - 9 * (eq + er)


def route_key_reference(q: Sequence[int], r: Sequence[int]) -> int:
    """Exact definition: key = 11*dot - 9*L1 (for trits, ham = L1(q,r))."""
    qv = _validate_trits(q)
    rv = _validate_trits(r)
    if len(qv) != len(rv):
        raise ValueError("dim_mismatch")
    dot = sum(a * b for a, b in zip(qv, rv))
    l1 = sum(abs(a - b) for a, b in zip(qv, rv))
    return 11 * dot - 9 * l1


# --- Pack 77 & Pack 79: Pure distance, asymmetry, event horizon & meteor weights ---

def pure_distance_l0(q: Sequence[int], r: Sequence[int]) -> int:
    """Pack 77 linear per-coordinate distance D(q,r) = 11*eq - 2*key(q,r)."""
    qv = _validate_trits(q)
    rv = _validate_trits(r)
    if len(qv) != len(rv):
        raise ValueError("dim_mismatch")
    total = 0
    for a, b in zip(qv, rv):
        if a == 0:
            total += 0 if b == 0 else 18
        elif b == 0:
            total += 29
        else:
            total += -11 if a == b else 69
    return total


def event_horizon_partition(
    q: Sequence[int],
    rows: Sequence[Sequence[int]],
    gate_key: int = -320,
    photon_band_width: int = 88,
) -> Dict[str, Any]:
    """Pack 79 partition: inside / photon-band / escaped via D_h = 11*eq - 2*gate."""
    qv = _validate_trits(q)
    eq = sum(1 for x in qv if x != 0)
    d_h = 11 * eq - 2 * gate_key
    inside: List[int] = []
    photon: List[int] = []
    escaped: List[int] = []
    for idx, row in enumerate(rows):
        d = pure_distance_l0(qv, row)
        if d <= d_h:
            inside.append(idx)
            if d >= d_h - photon_band_width:
                photon.append(idx)
        else:
            escaped.append(idx)
    return {
        "eq": eq,
        "gate_key": gate_key,
        "d_h": d_h,
        "inside": inside,
        "photon_band": photon,
        "escaped": escaped,
        "abstain": len(inside) == 0,
    }


def meteor_soft_weights(
    centroid_trits: Sequence[int],
    rows: Sequence[Sequence[int]],
    gate_key: int = -320,
    photon_band_width: int = 88,
) -> List[float]:
    """Pack 79/83 soft all-row meteor weights: photon 1.0, late-capture 0.5-1.0, inside 0.25, outside 0.1.
    Never drops rows (forbids photon_first boundary-only diet).
    """
    part = event_horizon_partition(centroid_trits, rows, gate_key, photon_band_width)
    d_h = part["d_h"]
    photon_set = set(part["photon_band"])
    inside_set = set(part["inside"])
    weights: List[float] = []
    for idx, row in enumerate(rows):
        if idx in photon_set:
            weights.append(1.0)
        elif idx in inside_set:
            d = pure_distance_l0(centroid_trits, row)
            margin = max(0.0, float(d_h - d))
            span = max(1.0, float(photon_band_width * 2))
            if margin <= span:
                w = 0.5 + 0.5 * (1.0 - margin / span)
            else:
                w = 0.25
            weights.append(round(w, 6))
        else:
            weights.append(0.1)
    return weights


def soft_meteor_native_centroids(
    domain_rows: Dict[str, List[Tuple[int, ...]]],
    gate_key: int = -320,
) -> Dict[str, Tuple[int, ...]]:
    """Slice #1 (Pack 85-86): Soft meteor-weighted native dim64 centroids.
    Uses identity transform at native dim64 (no stellation folding, no per-row key selection).
    """
    centroids: Dict[str, Tuple[int, ...]] = {}
    for domain, rows in domain_rows.items():
        if not rows:
            continue
        dim = len(rows[0])
        base_sum = [0.0] * dim
        for r in rows:
            for j, t in enumerate(r):
                base_sum[j] += t
        base_c = junior_absmean([v / len(rows) for v in base_sum])

        ws = meteor_soft_weights(base_c, rows, gate_key=gate_key)
        w_total = sum(ws) or 1.0
        acc = [0.0] * dim
        for r, w in zip(rows, ws):
            for j, t in enumerate(r):
                acc[j] += w * t
        centroids[domain] = junior_absmean([v / w_total for v in acc])
    return centroids


def curate_training_dedupe_f5(
    records: Sequence[Tuple[str, Tuple[int, ...]]],
    ham_threshold: int = 20,
) -> Dict[str, Any]:
    """Slice #3 (Pack 88): Separate curated training set (ham>threshold) from full retrieval index.
    Caller invariant: NEVER serve retrieval context from curated_indices.
    """
    kept_indices: List[int] = []
    kept_planes: List[Tuple[int, int, int]] = []
    for idx, (_domain, vec) in enumerate(records):
        qp, qn, eq = to_bitplanes(vec)
        dup = False
        for rp, rn, _er in kept_planes:
            l1 = (qp ^ rp).bit_count() + (qn ^ rn).bit_count()
            if l1 <= ham_threshold:
                dup = True
                break
        if not dup:
            kept_indices.append(idx)
            kept_planes.append((qp, qn, eq))
    return {
        "purpose": "training_diversity_only",
        "retrieval_index_forbidden": True,
        "ham_threshold": ham_threshold,
        "total": len(records),
        "kept": len(kept_indices),
        "curated_indices": kept_indices,
    }


# --- Layered Compute Dispatcher (L0 -> optional C11 L1 -> L3 goldend boundary) ---

class _TpArgminResult(ctypes.Structure):
    _fields_ = [
        ("best_idx", ctypes.c_int64),
        ("best_dist", ctypes.c_int64),
        ("best_key", ctypes.c_int64),
        ("coords_visited", ctypes.c_int64),
        ("rows_abandoned", ctypes.c_int64),
        ("eq", ctypes.c_int64),
    ]


class _TpHorizonResult(ctypes.Structure):
    _fields_ = [
        ("inside_count", ctypes.c_int64),
        ("escaped_count", ctypes.c_int64),
        ("coords_visited", ctypes.c_int64),
        ("horizon_d", ctypes.c_int64),
        ("eq", ctypes.c_int64),
    ]


@dataclass
class PackedMatrix:
    """Dual-view packed matrix for L0/L1 parity dispatch."""
    dim: int
    n_rows: int
    i2s_map: str
    rows_i2s: bytes
    n_words: int
    rp_words: List[int]
    rn_words: List[int]
    energies: List[int]
    py_planes: List[Tuple[int, int, int]]
    _c_rp_arr: Any = None
    _c_rn_arr: Any = None
    _c_er_arr: Any = None
    _c_rows_i2s: Any = None

    def ensure_ctypes(self) -> None:
        if self._c_rp_arr is None:
            self._c_rp_arr = (ctypes.c_uint64 * len(self.rp_words))(*self.rp_words)
            self._c_rn_arr = (ctypes.c_uint64 * len(self.rn_words))(*self.rn_words)
            self._c_er_arr = (ctypes.c_int64 * self.n_rows)(*self.energies)
            self._c_rows_i2s = (ctypes.c_uint8 * len(self.rows_i2s)).from_buffer_copy(self.rows_i2s)


def build_packed_matrix(rows: Sequence[Sequence[int]]) -> PackedMatrix:
    if not rows:
        raise ValueError("empty_matrix")
    dim = len(rows[0])
    n_words = (dim + 63) // 64
    i2s_buf = bytearray()
    rp_words: List[int] = []
    rn_words: List[int] = []
    energies: List[int] = []
    py_planes: List[Tuple[int, int, int]] = []
    mask64 = (1 << 64) - 1

    for row in rows:
        tv = _validate_trits(row)
        if len(tv) != dim:
            raise ValueError("ragged_matrix")
        i2s_buf.extend(pack_i2s(tv, GAIA_MAP))
        p, n, e = to_bitplanes(tv)
        py_planes.append((p, n, e))
        energies.append(e)
        for w in range(n_words):
            shift = 64 * w
            rp_words.append((p >> shift) & mask64)
            rn_words.append((n >> shift) & mask64)

    return PackedMatrix(
        dim=dim,
        n_rows=len(rows),
        i2s_map=GAIA_MAP,
        rows_i2s=bytes(i2s_buf),
        n_words=n_words,
        rp_words=rp_words,
        rn_words=rn_words,
        energies=energies,
        py_planes=py_planes,
    )


class LayeredComputeRuntime:
    """Thread-safe L0/L1 compute dispatcher compiling C11 strictly outside the repo tree."""

    def __init__(self, c_src: Optional[Path] = None, force_l0: bool = False) -> None:
        self._lock = threading.Lock()
        self._c_src = c_src or (Path(__file__).resolve().parents[1] / "c11" / "tritpack_pure_dist.c")
        self._tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._lib: Optional[ctypes.CDLL] = None
        self._layer = "L0"
        self._reason = "force_l0" if force_l0 else "uninitialized"
        if not force_l0:
            self._try_compile_l1()

    @property
    def active_layer(self) -> str:
        return self._layer

    @property
    def status(self) -> Dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "active_layer": self._layer,
            "c_kernel_owner": "goldend",
            "optional_l1_accelerator": True,
            "compiled_outside_repo": True,
            "reason": self._reason,
            "host_arch": platform.machine(),
            "userspace_only": True,
            "bios_kernel_boot": False,
            "bios_kernel_v00_ready": False,
            "watts_measured": False,
            "model_pull": False,
            "svd": False,
            "identity": (
                self._lib.tp_kernel_identity().decode("utf-8", "replace")
                if self._lib is not None else "python-l0-reference"
            ),
        }

    def close(self) -> None:
        with self._lock:
            self._lib = None
            if self._tmpdir is not None:
                self._tmpdir.cleanup()
                self._tmpdir = None

    def _try_compile_l1(self) -> None:
        if not self._c_src.is_file():
            self._reason = "c_source_missing"
            return
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            self._reason = "no_c_compiler"
            return
        td = tempfile.TemporaryDirectory(prefix="jc-tritpack-l1-")
        so = Path(td.name) / "libtritpack_pure_dist.so"
        cp = subprocess.run(
            [
                cc, "-O2", "-ffp-contract=off", "-std=c11",
                "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                "-o", str(so), str(self._c_src),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if cp.returncode != 0:
            td.cleanup()
            self._reason = f"compile_failed:{cp.stderr.strip()[:200]}"
            return

        lib = ctypes.CDLL(str(so))
        lib.tp_kernel_identity.restype = ctypes.c_char_p
        lib.tp_kernel_identity.argtypes = []
        lib.tp_route_key_batch_planes.restype = ctypes.c_int
        lib.tp_route_key_batch_planes.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.tp_pure_dist_argmin_i2s.restype = ctypes.c_int
        lib.tp_pure_dist_argmin_i2s.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(_TpArgminResult),
        ]
        lib.tp_pure_dist_horizon_i2s.restype = ctypes.c_int
        lib.tp_pure_dist_horizon_i2s.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(_TpHorizonResult),
        ]
        self._tmpdir = td
        self._lib = lib
        self._layer = "L1"
        self._reason = "compiled_outside_repo_ok"

    def batch_route_keys(self, query: Sequence[int], mat: PackedMatrix, force_l0: bool = False) -> List[int]:
        qp, qn, eq = to_bitplanes(query)
        if force_l0 or self._lib is None:
            return [route_key_2bitcount(qp, qn, eq, rp, rn, er) for rp, rn, er in mat.py_planes]

        mask64 = (1 << 64) - 1
        qp_arr = (ctypes.c_uint64 * mat.n_words)(*[(qp >> (64 * w)) & mask64 for w in range(mat.n_words)])
        qn_arr = (ctypes.c_uint64 * mat.n_words)(*[(qn >> (64 * w)) & mask64 for w in range(mat.n_words)])
        mat.ensure_ctypes()
        out = (ctypes.c_int64 * mat.n_rows)()
        rc = self._lib.tp_route_key_batch_planes(
            qp_arr, qn_arr, eq, mat._c_rp_arr, mat._c_rn_arr, mat._c_er_arr, mat.n_rows, mat.n_words, out
        )
        if rc != 0:
            raise RuntimeError(f"c11_route_key_failed:{rc}")
        return list(out)

    def pure_dist_argmin(self, query: Sequence[int], mat: PackedMatrix, force_l0: bool = False) -> Dict[str, Any]:
        qv = _validate_trits(query)
        if force_l0 or self._lib is None:
            keys = self.batch_route_keys(qv, mat, force_l0=True)
            best_idx = 0
            best_key = keys[0]
            for i in range(1, len(keys)):
                if keys[i] > best_key:  # strict > preserves tie-keeps-first
                    best_key = keys[i]
                    best_idx = i
            eq = sum(1 for x in qv if x != 0)
            return {
                "layer": "L0",
                "best_idx": best_idx,
                "best_key": best_key,
                "best_dist": 11 * eq - 2 * best_key,
                "coords_visited": mat.n_rows * mat.dim,
                "rows_abandoned": 0,
                "visited_frac": 1.0,
            }

        mat.ensure_ctypes()
        q_arr = (ctypes.c_int8 * mat.dim)(*qv)
        res = _TpArgminResult()
        rc = self._lib.tp_pure_dist_argmin_i2s(q_arr, mat._c_rows_i2s, mat.n_rows, mat.dim, ctypes.byref(res))
        if rc != 0:
            raise ValueError(f"c11_pure_dist_rejected:{rc}")
        return {
            "layer": "L1",
            "best_idx": int(res.best_idx),
            "best_key": int(res.best_key),
            "best_dist": int(res.best_dist),
            "coords_visited": int(res.coords_visited),
            "rows_abandoned": int(res.rows_abandoned),
            "visited_frac": round(res.coords_visited / max(1, mat.n_rows * mat.dim), 4),
        }

    def pure_dist_horizon(
        self,
        query: Sequence[int],
        mat: PackedMatrix,
        gate_key: int = -320,
        force_l0: bool = False,
    ) -> Dict[str, Any]:
        """Pack 79 exact event-horizon filter D(q,r) <= D_h = 11*eq - 2*gate_key across L0/L1."""
        qv = _validate_trits(query)
        eq = sum(1 for x in qv if x != 0)
        d_h = 11 * eq - 2 * gate_key
        if force_l0 or self._lib is None:
            keys = self.batch_route_keys(qv, mat, force_l0=True)
            inside_mask = [1 if (11 * eq - 2 * k) <= d_h else 0 for k in keys]
            inside_indices = [i for i, m in enumerate(inside_mask) if m == 1]
            return {
                "layer": "L0",
                "eq": eq,
                "gate_key": gate_key,
                "horizon_d": d_h,
                "inside_count": len(inside_indices),
                "escaped_count": mat.n_rows - len(inside_indices),
                "inside_indices": inside_indices,
                "coords_visited": mat.n_rows * mat.dim,
                "abstain": len(inside_indices) == 0,
            }

        mat.ensure_ctypes()
        q_arr = (ctypes.c_int8 * mat.dim)(*qv)
        mask_arr = (ctypes.c_uint8 * mat.n_rows)()
        keys_arr = (ctypes.c_int64 * mat.n_rows)()
        res = _TpHorizonResult()
        rc = self._lib.tp_pure_dist_horizon_i2s(
            q_arr, mat._c_rows_i2s, mat.n_rows, mat.dim, gate_key, mask_arr, keys_arr, ctypes.byref(res)
        )
        if rc != 0:
            raise ValueError(f"c11_horizon_rejected:{rc}")
        inside_indices = [i for i in range(mat.n_rows) if mask_arr[i] == 1]
        return {
            "layer": "L1",
            "eq": int(res.eq),
            "gate_key": gate_key,
            "horizon_d": int(res.horizon_d),
            "inside_count": int(res.inside_count),
            "escaped_count": int(res.escaped_count),
            "inside_indices": inside_indices,
            "coords_visited": int(res.coords_visited),
            "abstain": int(res.inside_count) == 0,
        }


def receipt_close(prev_hex: str, pack_tag: str, note: str) -> str:
    """Canonical JuniorCloud receipt chain rule: sha256(prev || pack || note)[:16]."""
    raw = f"{prev_hex}{pack_tag}{note}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def hardware_layer_status(force_l0: bool = False, prev_close: str = PACK84_PREV_CLOSE) -> Dict[str, Any]:
    """Read-only full-stack x hardware layer status & honesty boundary manifest."""
    rt = LayeredComputeRuntime(force_l0=force_l0)
    try:
        rt_status = rt.status
        v_gold = [0, 1, -1, 0]
        g_hex = pack_i2s(v_gold, GAIA_MAP).hex()
        m_hex = pack_i2s(v_gold, MS_MAP).hex()
        probe_rows = [
            [1, 0, -1, 1] * 16,
            [-1, 1, 0, -1] * 16,
            [0, 1, -1, 0] * 16,
            [1, 1, 1, 0] * 16,
        ]
        mat = build_packed_matrix(probe_rows)
        q = [1, 0, -1, 1] * 16
        k0 = rt.batch_route_keys(q, mat, force_l0=True)
        k1 = rt.batch_route_keys(q, mat, force_l0=force_l0)
        a0 = rt.pure_dist_argmin(q, mat, force_l0=True)
        a1 = rt.pure_dist_argmin(q, mat, force_l0=force_l0)
        h0 = rt.pure_dist_horizon(q, mat, gate_key=-320, force_l0=True)
        h1 = rt.pure_dist_horizon(q, mat, gate_key=-320, force_l0=force_l0)
        parity_ok = (
            g_hex == "24"
            and m_hex == "49"
            and k0 == k1
            and a0["best_idx"] == a1["best_idx"]
            and a0["best_dist"] == a1["best_dist"]
            and h0["inside_indices"] == h1["inside_indices"]
        )
    finally:
        rt.close()

    note = f"layer={rt_status['active_layer']}|parity={int(parity_ok)}|gaia={g_hex}|ms={m_hex}"
    close = receipt_close(prev_close, "pack85-hw-layer", note)
    return {
        "ok": parity_ok,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "bios_kernel_v00_ready": False,
        "watts_measured": False,
        "model_pull": False,
        "svd": False,
        "parquet": False,
        "ml_kem": False,
        "compute_layer": rt_status,
        "i2s_dual_mode": {
            "gaia_map": GAIA_MAP,
            "ms_map": MS_MAP,
            "golden_gaia_hex": g_hex,
            "golden_ms_hex": m_hex,
            "explicit_label_required": True,
        },
        "l0_l1_parity_exact": parity_ok,
        "hardware_envelope_profiles": HARDWARE_ENVELOPE_PROFILES,
        "unmeasured_claims": list(UNMEASURED_HARDWARE_CLAIMS),
        "prev_close": prev_close,
        "close": close,
    }
