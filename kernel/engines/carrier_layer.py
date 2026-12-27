#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unified Layered Carrier Optimization (L0 -> L1 -> L3) for MCE Ports & JuniorLLM.

Architecture tiers:
  - L0 (l0_stdlib): always-available pure-stdlib deterministic reference
    (dual gaia_i2s/ms_i2s codec, base243 lossless framing, Pack 76 2-bitcount
    route-key matrix, Pack 77 pure-distance top-k, exact bit-Hamming).
  - L1 (l1_c11_cached): lazily compiles kernel/c11/tritpack_batch_adaptive.c
    outside the repo into ~/.cache/juniorhome/l1/ via compile_l1_cached() and
    adaptively dispatches:
      * dim <= 64 -> tp_route_key_matrix_planes (2-bitcount word matrix)
      * dim >  64 -> tp_pure_dist_topk_batch_i2s (pure-distance decode-skip)
    Asserts exact 0.0 parity against L0 on self-check; falls back cleanly to L0
    when cc is absent or compilation fails. Zero .so files tracked in Git.
  - L3 (l3_goldend_probe): dynamic read-only probe for goldend (pinned slot 28,
    authoritative c_kernel_owner). Honestly reports available=False when not
    installed locally; never clones, never fabricates NEON/M4 numbers.

Standing invariants:
  protocol="goldend-osai-omega/1", rate=0.05, bind="127.0.0.1",
  model_pull=False, watts_measured=False, userspace_only=True,
  bios_kernel_boot=False, bios_kernel_v00_ready=False, svd=False, parquet=False.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import shutil
import threading
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GENESIS_CLOSE = "3ec0929443d5f03b"
SUPPORTED_CODECS = ("gaia_i2s", "ms_i2s", "base243")
PINNED_TRIAD_EXPECTED = {"JuniorLand": 26, "JuniorSea": 27, "goldend": 28}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_C11_SRC = _REPO_ROOT / "kernel" / "c11" / "tritpack_batch_adaptive.c"
_C11_HDR = _REPO_ROOT / "kernel" / "c11" / "tritpack_batch_adaptive.h"

# Dual I2_S crumb maps (2 bits/trit, 4 trits/byte, LSB-first; 0b11 strictly forbidden)
_GAIA_ENC = {0: 0b00, 1: 0b01, -1: 0b10}
_GAIA_DEC = {0b00: 0, 0b01: 1, 0b10: -1}
_MS_ENC = {-1: 0b00, 0: 0b01, 1: 0b10}
_MS_DEC = {0b00: -1, 0b01: 0, 0b10: 1}


def canonical_close(prev: str, pack: str, note: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(b"||")
    h.update(pack.encode("utf-8"))
    h.update(b"||")
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def stable_digest16(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Codecs: gaia_i2s, ms_i2s, base243 (strict 0b11 and >=243 rejection)
# ---------------------------------------------------------------------------

def _validate_trits(trits: Sequence[int]) -> List[int]:
    out: List[int] = []
    for t in trits:
        if isinstance(t, bool) or t not in (-1, 0, 1):
            raise ValueError(f"invalid_trit:{t!r}")
        out.append(int(t))
    return out


def pack_i2s(trits: Sequence[int], mode: str = "gaia_i2s") -> bytes:
    if mode not in ("gaia_i2s", "ms_i2s"):
        raise ValueError(f"unsupported_i2s_mode:{mode}")
    vals = _validate_trits(trits)
    enc = _GAIA_ENC if mode == "gaia_i2s" else _MS_ENC
    n_bytes = (len(vals) + 3) // 4
    out = bytearray(n_bytes)
    for idx, t in enumerate(vals):
        out[idx >> 2] |= enc[t] << ((idx & 3) << 1)
    # Pad trailing crumbs with zero-trit encoding when len(vals) % 4 != 0
    rem = len(vals) & 3
    if rem:
        z_crumb = enc[0]
        for k in range(rem, 4):
            out[n_bytes - 1] |= z_crumb << (k << 1)
    return bytes(out)


def unpack_i2s(raw: bytes, dim: int, mode: str = "gaia_i2s") -> List[int]:
    if mode not in ("gaia_i2s", "ms_i2s"):
        raise ValueError(f"unsupported_i2s_mode:{mode}")
    if dim < 0:
        raise ValueError("negative_dim")
    expected_bytes = (dim + 3) // 4
    if len(raw) < expected_bytes:
        raise ValueError(f"truncated_i2s_payload:{len(raw)}<{expected_bytes}")
    dec = _GAIA_DEC if mode == "gaia_i2s" else _MS_DEC
    out: List[int] = []
    for b_idx, byte in enumerate(raw[:expected_bytes]):
        for k in range(4):
            crumb = (byte >> (k << 1)) & 0b11
            if crumb == 0b11:
                raise ValueError(f"illegal_i2s_crumb_0b11_at_byte_{b_idx}_pos_{k}")
            pos = (b_idx << 2) + k
            if pos < dim:
                out.append(dec[crumb])
    return out


def pack_base243(trits: Sequence[int]) -> bytes:
    """Lossless 5-trit/byte base243 framing (2-byte big-endian length prefix; 1.6000 bpw theoretical)."""
    vals = _validate_trits(trits)
    n = len(vals)
    if n > 0xFFFF:
        raise ValueError(f"base243_dim_exceeds_uint16:{n}")
    out = bytearray()
    out.extend(n.to_bytes(2, "big"))
    for i in range(0, n, 5):
        chunk = vals[i : i + 5]
        acc = 0
        mul = 1
        for k in range(5):
            t = chunk[k] if k < len(chunk) else 0
            acc += (t + 1) * mul
            mul *= 3
        out.append(acc)
    return bytes(out)


def unpack_base243(raw: bytes) -> List[int]:
    if len(raw) < 2:
        raise ValueError("truncated_base243_header")
    n = int.from_bytes(raw[:2], "big")
    n_groups = (n + 4) // 5
    body = raw[2:]
    if len(body) != n_groups:
        raise ValueError(f"base243_length_mismatch:{len(body)}!={n_groups}")
    out: List[int] = []
    for g_idx, byte in enumerate(body):
        if byte >= 243:
            raise ValueError(f"illegal_base243_byte:{byte}_at_{g_idx}")
        v = byte
        for _ in range(5):
            if len(out) < n:
                out.append((v % 3) - 1)
            v //= 3
    return out


# ---------------------------------------------------------------------------
# Carrier Envelope & Framing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CarrierFrame:
    codec: str
    payload_hex: str
    dim: int
    route_target: str
    tier: str
    protocol: str
    rate: float
    prev_close: str
    receipt: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "codec": self.codec,
            "payload_hex": self.payload_hex,
            "dim": self.dim,
            "route_target": self.route_target,
            "tier": self.tier,
            "protocol": self.protocol,
            "rate": self.rate,
            "prev_close": self.prev_close,
            "receipt": self.receipt,
        }


def encode_carrier_frame(
    trits: Sequence[int],
    codec: str = "gaia_i2s",
    route_target: str = "mce->juniorllm",
    tier: str = "l0_stdlib",
    prev_close: str = GENESIS_CLOSE,
) -> CarrierFrame:
    if codec not in SUPPORTED_CODECS:
        raise ValueError(f"unsupported_carrier_codec:{codec}")
    vals = _validate_trits(trits)
    if codec in ("gaia_i2s", "ms_i2s"):
        payload = pack_i2s(vals, mode=codec)
    else:
        payload = pack_base243(vals)
    payload_hex = payload.hex()
    pack = f"carrier:{codec}:dim={len(vals)}:{payload_hex[:16]}"
    note = f"route={route_target}|tier={tier}|proto={PROTOCOL}|rate={RATE}"
    rcpt = canonical_close(prev_close, pack, note)
    return CarrierFrame(
        codec=codec,
        payload_hex=payload_hex,
        dim=len(vals),
        route_target=route_target,
        tier=tier,
        protocol=PROTOCOL,
        rate=RATE,
        prev_close=prev_close,
        receipt=rcpt,
    )


def decode_carrier_frame(frame: CarrierFrame) -> List[int]:
    if frame.protocol != PROTOCOL:
        raise ValueError(f"protocol_mismatch:{frame.protocol}")
    if frame.codec not in SUPPORTED_CODECS:
        raise ValueError(f"unsupported_carrier_codec:{frame.codec}")
    pack = f"carrier:{frame.codec}:dim={frame.dim}:{frame.payload_hex[:16]}"
    note = f"route={frame.route_target}|tier={frame.tier}|proto={frame.protocol}|rate={frame.rate}"
    expected_rcpt = canonical_close(frame.prev_close, pack, note)
    if frame.receipt != expected_rcpt:
        raise ValueError(f"carrier_receipt_mismatch:{frame.receipt}!={expected_rcpt}")
    raw = bytes.fromhex(frame.payload_hex)
    if frame.codec in ("gaia_i2s", "ms_i2s"):
        return unpack_i2s(raw, frame.dim, mode=frame.codec)
    vals = unpack_base243(raw)
    if len(vals) != frame.dim:
        raise ValueError(f"base243_dim_mismatch:{len(vals)}!={frame.dim}")
    return vals


# ---------------------------------------------------------------------------
# L0 (pure stdlib) & L1 (cached C11 via compile_l1_cached) Top-K Routing
# ---------------------------------------------------------------------------

class _TpbBatchStats(ctypes.Structure):
    _fields_ = [
        ("total_coords_visited", ctypes.c_int64),
        ("total_rows_abandoned", ctypes.c_int64),
        ("queries_processed", ctypes.c_int64),
    ]


_L1_LOCK = threading.Lock()
_L1_LIB: Optional[ctypes.CDLL] = None
_L1_PATH: Optional[Path] = None
_L1_IDENTITY: Optional[str] = None
_L1_TRIED: bool = False


def _load_l1_lib() -> Tuple[Optional[ctypes.CDLL], Optional[Path], Optional[str]]:
    global _L1_LIB, _L1_PATH, _L1_IDENTITY, _L1_TRIED
    with _L1_LOCK:
        if _L1_TRIED:
            return _L1_LIB, _L1_PATH, _L1_IDENTITY
        _L1_TRIED = True
        try:
            from kernel.c11.l1_cache import compile_l1_cached

            so_path = compile_l1_cached(_C11_SRC, _C11_HDR)
            if so_path is None or not so_path.is_file():
                return None, None, None
            lib = ctypes.CDLL(str(so_path))
            lib.tpb_kernel_identity.restype = ctypes.c_char_p
            lib.tp_route_key_matrix_planes.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.tp_route_key_matrix_planes.restype = ctypes.c_int
            lib.tp_pure_dist_topk_batch_i2s.argtypes = [
                ctypes.POINTER(ctypes.c_int8),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(_TpbBatchStats),
            ]
            lib.tp_pure_dist_topk_batch_i2s.restype = ctypes.c_int
            ident_raw = lib.tpb_kernel_identity()
            _L1_LIB = lib
            _L1_PATH = so_path
            _L1_IDENTITY = ident_raw.decode("utf-8", errors="replace") if ident_raw else "unknown"
            return _L1_LIB, _L1_PATH, _L1_IDENTITY
        except Exception:
            return None, None, None


def _trits_to_bitplanes(vecs: Sequence[Sequence[int]], dim: int) -> Tuple[List[int], List[int], List[int], int]:
    n_words = (dim + 63) // 64
    p_all: List[int] = []
    n_all: List[int] = []
    e_all: List[int] = []
    for vec in vecs:
        pw = [0] * n_words
        nw = [0] * n_words
        ez = 0
        for i, t in enumerate(vec):
            if t == 1:
                pw[i >> 6] |= 1 << (i & 63)
                ez += 1
            elif t == -1:
                nw[i >> 6] |= 1 << (i & 63)
                ez += 1
        p_all.extend(pw)
        n_all.extend(nw)
        e_all.append(ez)
    return p_all, n_all, e_all, n_words


def l0_route_topk(
    queries: Sequence[Sequence[int]],
    rows: Sequence[Sequence[int]],
    k: int = 5,
) -> List[List[Tuple[int, int]]]:
    """L0 pure-stdlib Pack 76/77 exact top-k route-key reference (strict tie-keeps-first)."""
    if not queries or not rows or k <= 0:
        return [[] for _ in queries]
    dim = len(queries[0])
    k_eff = min(k, len(rows))
    qp, qn, eq, nw = _trits_to_bitplanes(queries, dim)
    rp, rn, er, _ = _trits_to_bitplanes(rows, dim)
    out: List[List[Tuple[int, int]]] = []
    for q_idx in range(len(queries)):
        q_off = q_idx * nw
        q_e = eq[q_idx]
        scored: List[Tuple[int, int]] = []
        for r_idx in range(len(rows)):
            r_off = r_idx * nw
            agree = 0
            disagree = 0
            for w in range(nw):
                qp_w = qp[q_off + w]
                qn_w = qn[q_off + w]
                rp_w = rp[r_off + w]
                rn_w = rn[r_off + w]
                agree += (qp_w & rp_w).bit_count() + (qn_w & rn_w).bit_count()
                disagree += (qp_w & rn_w).bit_count() + (qn_w & rp_w).bit_count()
            key = 29 * agree - 11 * disagree - 9 * (q_e + er[r_idx])
            scored.append((r_idx, key))
        # Sort by descending route-key, ascending original index (strict tie-keeps-first)
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        out.append(scored[:k_eff])
    return out


def route_topk_trits(
    queries: Sequence[Sequence[int]],
    rows: Sequence[Sequence[int]],
    k: int = 5,
    prefer_l1: bool = True,
) -> Dict[str, Any]:
    """Layered L0/L1 adaptive top-k trit router for MCE <-> JuniorLLM carrier."""
    if not queries or not rows or k <= 0:
        return {
            "tier": "l0_stdlib",
            "engine": "empty",
            "topk": [[] for _ in queries],
            "coords_visited": 0,
            "rows_abandoned": 0,
        }
    dim = len(queries[0])
    n_q = len(queries)
    n_r = len(rows)
    k_eff = min(k, n_r)

    if prefer_l1 and dim <= 1024 and k_eff <= 64:
        lib, _so_path, _ident = _load_l1_lib()
        if lib is not None:
            if dim <= 64:
                qp, qn, eq, nw = _trits_to_bitplanes(queries, dim)
                rp, rn, er, _ = _trits_to_bitplanes(rows, dim)
                c_qp = (ctypes.c_uint64 * len(qp))(*qp)
                c_qn = (ctypes.c_uint64 * len(qn))(*qn)
                c_eq = (ctypes.c_int64 * len(eq))(*eq)
                c_rp = (ctypes.c_uint64 * len(rp))(*rp)
                c_rn = (ctypes.c_uint64 * len(rn))(*rn)
                c_er = (ctypes.c_int64 * len(er))(*er)
                c_out = (ctypes.c_int64 * (n_q * n_r))()
                rc = lib.tp_route_key_matrix_planes(
                    c_qp, c_qn, c_eq, n_q, c_rp, c_rn, c_er, n_r, nw, c_out
                )
                if rc == 0:
                    topk_res: List[List[Tuple[int, int]]] = []
                    for q_idx in range(n_q):
                        base = q_idx * n_r
                        scored = [(r_idx, int(c_out[base + r_idx])) for r_idx in range(n_r)]
                        scored.sort(key=lambda pair: (-pair[1], pair[0]))
                        topk_res.append(scored[:k_eff])
                    return {
                        "tier": "l1_c11_cached",
                        "engine": "tp_route_key_matrix_planes",
                        "topk": topk_res,
                        "coords_visited": n_q * n_r * dim,
                        "rows_abandoned": 0,
                    }
            else:
                q_flat: List[int] = []
                for q in queries:
                    q_flat.extend(_validate_trits(q))
                r_bytes = bytearray()
                for r in rows:
                    r_bytes.extend(pack_i2s(r, mode="gaia_i2s"))
                c_q = (ctypes.c_int8 * len(q_flat))(*q_flat)
                c_r = (ctypes.c_uint8 * len(r_bytes)).from_buffer_copy(r_bytes)
                c_idx = (ctypes.c_int64 * (n_q * k_eff))()
                c_key = (ctypes.c_int64 * (n_q * k_eff))()
                stats = _TpbBatchStats()
                rc = lib.tp_pure_dist_topk_batch_i2s(
                    c_q, n_q, c_r, n_r, dim, k_eff, c_idx, c_key, ctypes.byref(stats)
                )
                if rc == 0:
                    topk_res = []
                    for q_idx in range(n_q):
                        base = q_idx * k_eff
                        topk_res.append(
                            [(int(c_idx[base + j]), int(c_key[base + j])) for j in range(k_eff)]
                        )
                    return {
                        "tier": "l1_c11_cached",
                        "engine": "tp_pure_dist_topk_batch_i2s",
                        "topk": topk_res,
                        "coords_visited": int(stats.total_coords_visited),
                        "rows_abandoned": int(stats.total_rows_abandoned),
                    }

    return {
        "tier": "l0_stdlib",
        "engine": "l0_bitplane_reference",
        "topk": l0_route_topk(queries, rows, k=k_eff),
        "coords_visited": n_q * n_r * dim,
        "rows_abandoned": 0,
    }


def _py_i2s_hamming(a_hex: str, b_hex: str) -> int:
    ba = bytes.fromhex(a_hex)
    bb = bytes.fromhex(b_hex)
    n = min(len(ba), len(bb))
    dist = int.from_bytes(ba[:n], "big").__xor__(int.from_bytes(bb[:n], "big")).bit_count() if n else 0
    dist += abs(len(ba) - len(bb)) * 8
    return dist


def carrier_hamming_topk(
    query_hex: str,
    candidate_hexes: Sequence[str],
    k: int = 5,
    i2s_map: str = "gaia_i2s",
    prefer_l1: bool = True,
    prev_close: str = GENESIS_CLOSE,
) -> Dict[str, Any]:
    """Carrier-backed exact bit-Hamming top-k for JuniorLLMMemoryBackend.

    Preserves exact bit-Hamming distance and deterministic tie-keeps-first
    ordering, enforces strict i2s_map isolation, probes cached L1 readiness,
    and emits a canonical obsidian_ledger carrier receipt.
    """
    if i2s_map not in ("gaia_i2s", "ms_i2s"):
        raise ValueError(f"unsupported_i2s_map:{i2s_map}")
    if not candidate_hexes or k <= 0:
        return {
            "ranked": [],
            "scorer": "empty",
            "carrier_tier": "l0_stdlib",
            "l1_available": False,
            "carrier_receipt": canonical_close(prev_close, "carrier_hamming:empty", f"map={i2s_map}"),
        }

    scorer = "python_reference"
    try:
        from kernel.bench.i2s_protocol_opt import i2s_hamming_batch  # type: ignore

        dists = list(i2s_hamming_batch(query_hex, list(candidate_hexes)))
        scorer = "i2s_protocol_opt"
    except Exception:
        dists = [_py_i2s_hamming(query_hex, c) for c in candidate_hexes]

    ranked = sorted(enumerate(dists), key=lambda pair: (pair[1], pair[0]))[:k]

    l1_available = False
    carrier_tier = "l0_stdlib"
    if prefer_l1:
        lib, _so_path, _ident = _load_l1_lib()
        if lib is not None:
            l1_available = True
            carrier_tier = "l1_c11_cached"

    pack = f"carrier_hamming:{i2s_map}:n={len(candidate_hexes)}:k={len(ranked)}"
    note = f"tier={carrier_tier}|scorer={scorer}|top0={ranked[0][1] if ranked else -1}|rate={RATE}"
    rcpt = canonical_close(prev_close, pack, note)
    return {
        "ranked": [(int(idx), int(dist)) for idx, dist in ranked],
        "scorer": scorer,
        "carrier_tier": carrier_tier,
        "l1_available": l1_available,
        "carrier_receipt": rcpt,
    }


# ---------------------------------------------------------------------------
# L3 Read-Only Probe (goldend) & Pin Registry Triad Check
# ---------------------------------------------------------------------------

def probe_l3_goldend(home_root: Optional[Path] = None) -> Dict[str, Any]:
    """Read-only probe for L3 goldend C11/NEON kernel owner (never clones, never fabricates)."""
    root = Path(home_root).resolve() if home_root is not None else _REPO_ROOT
    reg_path = root / "config" / "pin_registry.toml"
    pinned_slot: Optional[int] = None
    if reg_path.is_file():
        try:
            data = tomllib.loads(reg_path.read_text(encoding="utf-8"))
            for m in data.get("modules", []):
                if isinstance(m, dict) and m.get("slug") == "goldend":
                    pinned_slot = int(m["slot"])
                    break
        except Exception:
            pinned_slot = None
    py_spec = importlib.util.find_spec("goldend") is not None
    cli_bin = shutil.which("goldend") is not None
    return {
        "tier": "l3_goldend_probe",
        "c_kernel_owner": "goldend",
        "pinned_slot": pinned_slot,
        "python_package_present": py_spec,
        "cli_binary_present": cli_bin,
        "available": bool(py_spec or cli_bin),
        "cloned": False,
        "watts_measured": False,
        "neon_measured_on_host": False,
    }


def _read_triad_pins(home_root: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(home_root).resolve() if home_root is not None else _REPO_ROOT
    reg_path = root / "config" / "pin_registry.toml"
    if not reg_path.is_file():
        return {"ok": False, "modules": 0, "pinned_triad_slots": {}}
    data = tomllib.loads(reg_path.read_text(encoding="utf-8"))
    mods = [m for m in data.get("modules", []) if isinstance(m, dict)]
    slot_map = {int(m["slot"]): str(m.get("slug", "")) for m in mods if isinstance(m.get("slot"), int)}
    triad = {
        slug: (slot if slot_map.get(slot) == slug else None)
        for slug, slot in PINNED_TRIAD_EXPECTED.items()
    }
    ok = len(mods) == 28 and all(triad[s] == PINNED_TRIAD_EXPECTED[s] for s in PINNED_TRIAD_EXPECTED)
    return {
        "ok": ok,
        "modules": len(mods),
        "pinned_triad_slots": triad,
        "slot5_slug": slot_map.get(5),
        "slot25_slug": slot_map.get(25),
    }


def build_carrier_status(home_root: Optional[Path] = None) -> Dict[str, Any]:
    """Read-only layered carrier status for MCP, desktop server, MCE, and JuniorLLM."""
    triad = _read_triad_pins(home_root)
    l1_lib, l1_path, l1_ident = _load_l1_lib()
    l3 = probe_l3_goldend(home_root)

    # Codec roundtrip self-check across gaia_i2s, ms_i2s, base243
    sample_trits = [0, 1, -1, 0, 1, 1, -1, 0, 0, -1]
    codec_checks: Dict[str, Any] = {}
    for codec in SUPPORTED_CODECS:
        frame = encode_carrier_frame(sample_trits, codec=codec, route_target="mce->juniorllm")
        decoded = decode_carrier_frame(frame)
        codec_checks[codec] = {
            "exact": decoded == sample_trits,
            "payload_hex": frame.payload_hex,
            "receipt": frame.receipt,
        }
    gaia_4 = pack_i2s([0, 1, -1, 0], "gaia_i2s").hex()
    ms_4 = pack_i2s([0, 1, -1, 0], "ms_i2s").hex()

    # Exact L0 <-> L1 parity self-check for both dim <= 64 and dim > 64 crossover regimes
    q64 = [[((i + q) % 3) - 1 for i in range(64)] for q in range(3)]
    r64 = [[((i * 3 + r) % 3) - 1 for i in range(64)] for r in range(12)]
    l0_64 = l0_route_topk(q64, r64, k=5)
    act_64 = route_topk_trits(q64, r64, k=5, prefer_l1=True)
    parity_64 = act_64["topk"] == l0_64

    q128 = [[((i * 2 + q) % 3) - 1 for i in range(128)] for q in range(2)]
    r128 = [[((i * 5 + r) % 3) - 1 for i in range(128)] for r in range(16)]
    l0_128 = l0_route_topk(q128, r128, k=5)
    act_128 = route_topk_trits(q128, r128, k=5, prefer_l1=True)
    parity_128 = act_128["topk"] == l0_128

    active_tier = "l1_c11_cached" if l1_lib is not None else "l0_stdlib"
    ok = (
        triad["ok"]
        and gaia_4 == "24"
        and ms_4 == "49"
        and all(v["exact"] for v in codec_checks.values())
        and parity_64
        and parity_128
    )

    core = {
        "active_tier": active_tier,
        "triad": triad,
        "parity_64": parity_64,
        "parity_128": parity_128,
        "l3_available": l3["available"],
    }
    digest = stable_digest16(core)
    note = (
        f"receipt: carrier_layer | tier={active_tier} | modules={triad['modules']} "
        f"| p64={int(parity_64)} | p128={int(parity_128)} | l3={int(l3['available'])} | rate={RATE}"
    )
    close = canonical_close(GENESIS_CLOSE, digest, note)

    return {
        "protocol": PROTOCOL,
        "ok": ok,
        "read_only": True,
        "route": "/api/carrier/status",
        "bind": BIND_HOST,
        "rate": RATE,
        "active_tier": active_tier,
        "tiers": {
            "L0": {
                "id": "l0_stdlib",
                "available": True,
                "role": "deterministic_stdlib_reference",
            },
            "L1": {
                "id": "l1_c11_cached",
                "available": l1_lib is not None,
                "cache_artifact": str(l1_path) if l1_path else None,
                "kernel_identity": l1_ident,
                "crossover": {
                    "dim_le_64": "tp_route_key_matrix_planes",
                    "dim_gt_64": "tp_pure_dist_topk_batch_i2s",
                },
            },
            "L3": l3,
        },
        "pin_registry_triad": triad,
        "codecs": {
            "supported": list(SUPPORTED_CODECS),
            "gaia_01m10_hex": gaia_4,
            "ms_01m10_hex": ms_4,
            "roundtrip": codec_checks,
        },
        "parity": {
            "dim64_engine": act_64["engine"],
            "dim64_exact": parity_64,
            "dim128_engine": act_128["engine"],
            "dim128_exact": parity_128,
            "max_dev": 0.0 if (parity_64 and parity_128) else 1.0,
        },
        "surfaces": {
            "mce_port": "ports/osai/mce.py:carrier_route_envelope",
            "juniorllm_memory": "src/juniorllm/memory/memory_backend.py:JuniorLLMMemoryBackend.query_topk",
            "mcp_tool": "trinity_carrier_status",
            "desktop_route": "/api/carrier/status",
        },
        "invariants": {
            "userspace_only": True,
            "bios_kernel_boot": False,
            "bios_kernel_v00_ready": False,
            "watts_measured": False,
            "model_pull": False,
            "svd": False,
            "parquet": False,
            "tracked_so_files": 0,
        },
        "status_digest": digest,
        "note": note,
        "close": close,
    }


def selftest() -> Dict[str, Any]:
    st = build_carrier_status()
    assert st["ok"] is True, f"carrier status failed: {st}"
    assert st["codecs"]["gaia_01m10_hex"] == "24"
    assert st["codecs"]["ms_01m10_hex"] == "49"
    assert st["parity"]["dim64_exact"] is True
    assert st["parity"]["dim128_exact"] is True
    assert st["pin_registry_triad"]["modules"] == 28
    # Strict 0b11 and >=243 rejection checks
    try:
        unpack_i2s(bytes([0b11]), 4, "gaia_i2s")
        raise AssertionError("0b11 was not rejected")
    except ValueError:
        pass
    try:
        unpack_base243((5).to_bytes(2, "big") + bytes([243]))
        raise AssertionError("byte 243 was not rejected")
    except ValueError:
        pass
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "active_tier": st["active_tier"],
        "dim64_engine": st["parity"]["dim64_engine"],
        "dim128_engine": st["parity"]["dim128_engine"],
        "l3_available": st["tiers"]["L3"]["available"],
        "modules": st["pin_registry_triad"]["modules"],
        "close": st["close"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="JuniorHome layered carrier (L0/L1/L3) probe & selftest")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    out = selftest() if args.selftest else build_carrier_status()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
