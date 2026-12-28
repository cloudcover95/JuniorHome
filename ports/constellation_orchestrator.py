#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""STARS constellation orchestrator: constellation.climbs_freight_intake.

Stdlib-only, dry-run by default (apply=False). Resolves participating modules
against the live, read-only config/pin_registry.toml (the slot count is
reported dynamically, never hard-coded), maps compute heads from the existing
ports/compute_env.py / bench/landsea/envelope.py placement paths, and routes a
trit-packed freight/vendor delta through:

    Winsor-P95 -> junior_absmean -> STARS Phase 1 layout (I2_S / base243 /
    BITCOS / CSR-Ternary) via goldend.stars.trit_layout_router.pack_adaptive
    and the goldend.stars.bitcos_codec packers.

Asset/vendor lookup reuses the live STARS Phase 1 exact energy upper-bound
pre-filter goldend.stars.trit_layout_router.exact_energy_bound_search
(<q, r> <= min(E_q, E_r)). If the STARS package is not importable it falls
back to the existing kernel.bench.horizon_trit_math route-key bound
(filter_route_indexed / key_upper_bound). No parallel filter is implemented.

Invariants: apply=False never writes files, never starts a daemon, never calls
the network. close_256 is the full 64-hex sha256 of the canonical manifest;
close = close_256[:16] is a display alias only. ternary_as_key False,
parity_on_secret False, cross-boundary auth not_implemented_here. No
ML-DSA / Ed25519 / HMAC implementation. Watts unmeasured, no M4 claims.
Land and Sea are Python domain engines; goldend owns the only C kernel.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain import model_sideload_gate as _gate  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
PIN_REGISTRY_REL = "config/pin_registry.toml"
CONSTELLATION_ID = "constellation.climbs_freight_intake"

DEFAULT_PARTICIPATING: Tuple[str, ...] = (
    "JuniorClimbs",
    "JuniorDrive",
    "JuniorLand",
    "JuniorSea",
    "goldend",
)
DEFAULT_FREIGHT_DELTAS: Tuple[float, ...] = (
    0.0, 1.2, -0.8, 0.0, 0.0, 2.5, 0.0, -1.9, 0.0, 0.0, 0.4, 0.0,
    3.1, 0.0, -0.2, 0.0, 0.0, 1.7, 0.0, -2.2, 0.0, 0.0, 0.9, 0.0,
    0.0, -1.1, 0.0, 0.0, 2.0, 0.0, 0.0, 14.0,
)
DEFAULT_PROFILE = "apple_m4_16g"
PROFILE_ENVELOPES: Dict[str, Dict[str, Any]] = {
    "apple_m4_16g": {"descriptor": "Apple M4 class, 16 GB unified memory", "memory_gb": 16},
    "rpi5_16g": {"descriptor": "Raspberry Pi 5 class, 16 GB", "memory_gb": 16},
    "jetson_orin_nano_8g": {"descriptor": "Jetson Orin Nano class, 8 GB", "memory_gb": 8},
}
FALLBACK_PROFILE = "generic_local_t0"

THERMAL_SHED_C = 72.0
THERMAL_TRACK_C_C = 84.0
SOC_TRACK_C_PCT = 20.0
CAVITY_SHEAR_LIMIT = 0.85
L_JEPA_LIMIT = 0.25
WINSOR_P = 0.95

FORBIDDEN_TOKENS = ("01_legal", "02_assets", "juniorsolana")

SAFETY_FLAGS: Dict[str, bool] = {
    "live_trades": False,
    "live_orders": False,
    "daemon_started": False,
    "model_pull": False,
    "hid_control": False,
    "auto_repair": False,
}

STELLATION_GRAVITY_NOTE: Dict[str, Any] = {
    "stellations": ["stell-06", "stell-08", "stell-09"],
    "mode": "report_only",
    "new_geometric_kernel": False,
}


def standing_metadata() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": BIND,
        "JUNIOR_SVD": 0,
        "watts_measured": False,
        "m4_claimed": False,
        "home_is_linux_kernel_tree": False,
        "c_kernel_owner": "goldend",
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "land_engine": "python",
        "sea_engine": "python",
        "sea_pin_added": False,
        "registry_slot_claimed": False,
        "pin_registry_mutated": False,
        "auto_repair": False,
        "safety_flags": dict(SAFETY_FLAGS),
    }


def security_invariants() -> Dict[str, Any]:
    return {
        "close_16_is_auth_primitive": False,
        "close_16_scope": "display_index_prefix_only",
        "close_256_role": "full_64_hex_sha256_of_canonical_manifest",
        "ternary_as_key": False,
        "parity_on_secret": False,
        "cross_boundary_auth": "not_implemented_here",
        "cross_boundary_auth_placement": "off_path",
        "new_crypto_claimed": False,
        "pq_signature_implemented": False,
    }


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def sha256_hex(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Live pin registry (read-only)
# ---------------------------------------------------------------------------

def load_pin_registry(registry_path: Optional[Union[str, os.PathLike]] = None) -> Dict[str, Any]:
    """Parse the live pin registry read-only with stdlib tomllib."""
    path = Path(registry_path) if registry_path is not None else REPO_ROOT / PIN_REGISTRY_REL
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    modules = [m for m in data.get("modules", []) if isinstance(m, dict)]
    return {
        "path": PIN_REGISTRY_REL if registry_path is None else str(path),
        "read_only": True,
        "registry_slot_count": len(modules),
        "modules": modules,
        "protocol": (data.get("protocol") or {}).get("id"),
    }


def _module_veto_reason(name: str) -> Optional[str]:
    low = name.strip().lower().replace(chr(92), "/")
    if not low:
        return "empty_module"
    if "://" in low or low.startswith("//"):
        return "remote_url"
    if low in ("hf.co", "huggingface.co") or low.startswith(("hf.co/", "huggingface.co/")):
        return "remote_url"
    for tok in FORBIDDEN_TOKENS:
        if tok in low:
            return "forbidden_token:" + tok
    if ".." in low.split("/"):
        return "path_traversal"
    return None


def resolve_participating_modules(
    participating_modules: Optional[Sequence[Any]] = None,
    registry_path: Optional[Union[str, os.PathLike]] = None,
) -> Dict[str, Any]:
    """Resolve requested modules against live pinned slugs (read-only)."""
    reg = load_pin_registry(registry_path)
    by_slug = {str(m.get("slug", "")).lower(): m for m in reg["modules"]}
    requested = list(DEFAULT_PARTICIPATING) if participating_modules is None else list(participating_modules)
    resolved: List[Dict[str, Any]] = []
    vetoed: List[Dict[str, Any]] = []
    for item in requested:
        if not isinstance(item, str):
            vetoed.append({"module": str(item), "reason": "module_must_be_string"})
            continue
        reason = _module_veto_reason(item)
        if reason:
            vetoed.append({"module": item, "reason": reason})
            continue
        m = by_slug.get(item.strip().lower())
        if m is None:
            vetoed.append({"module": item, "reason": "unpinned_slug"})
            continue
        status = str(m.get("pin_status", ""))
        if "do-not-build" in status or "archived" in status:
            vetoed.append({"module": item, "reason": "pin_status_do_not_build", "pin_status": status})
            continue
        resolved.append({
            "slug": m.get("slug"),
            "slot": m.get("slot"),
            "pin_status": status,
            "runtime": m.get("runtime"),
            "in_tree_binding": m.get("in_tree_binding"),
        })
    return {
        "registry_path": reg["path"],
        "registry_read_only": True,
        "registry_slot_count": reg["registry_slot_count"],
        "requested": [str(x) for x in requested],
        "resolved": resolved,
        "vetoed": vetoed,
        "all_resolved": bool(resolved) and not vetoed,
    }


# ---------------------------------------------------------------------------
# Path hygiene (reuses brain.model_sideload_gate.validate_quarantine_path)
# ---------------------------------------------------------------------------

_VALIDATOR = "brain.model_sideload_gate.validate_quarantine_path"


def check_export_path(
    export_dir: Optional[Union[str, os.PathLike]],
    staging_root: Optional[Union[str, os.PathLike]] = None,
) -> Dict[str, Any]:
    if export_dir is None:
        return {"ok": True, "reason": "no export_dir requested", "rejected_rule": None,
                "export_dir": None, "staging_root": None, "validator": _VALIDATOR}
    raw = os.fspath(export_dir)
    if not isinstance(raw, str):
        return {"ok": False, "reason": "export_dir must be a string path", "rejected_rule": "bad_type",
                "export_dir": None, "staging_root": None, "validator": _VALIDATOR}
    if staging_root is None:
        stripped = raw.strip()
        if os.path.isabs(stripped):
            root = os.path.dirname(os.path.normpath(stripped)) or os.sep
        else:
            root = os.getcwd()
    else:
        root = os.fspath(staging_root)
    res = dict(_gate.validate_quarantine_path(raw, root))
    res["export_dir"] = raw
    res["validator"] = _VALIDATOR
    return res


# ---------------------------------------------------------------------------
# Compute heads (read-only reuse of existing placement paths)
# ---------------------------------------------------------------------------

def _load_by_path(name: str, path: Path) -> Any:
    import importlib.util

    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


def map_compute_heads(profile_key: Any = DEFAULT_PROFILE) -> Dict[str, Any]:
    key = profile_key if isinstance(profile_key, str) else ""
    if key in PROFILE_ENVELOPES:
        prof: Dict[str, Any] = {"profile_key": key, "profile_fallback": False, **PROFILE_ENVELOPES[key]}
    else:
        prof = {"profile_key": FALLBACK_PROFILE, "profile_fallback": True,
                "descriptor": "generic local T0 envelope", "memory_gb": None}
    prof.update({"profile_requested": profile_key if isinstance(profile_key, str) else None,
                 "hardware_envelope_descriptor_only": True, "m4_claimed": False, "watts_measured": False})

    placement: Dict[str, Any] = {"source": "bench/landsea/envelope.py", "available": False}
    try:
        # Load by file path: desktop_server puts web3node/ on sys.path, where
        # web3node/bench.py would shadow the bench/ namespace package.
        env = _load_by_path("_jh_landsea_envelope", REPO_ROOT / "bench" / "landsea" / "envelope.py")
        rep = env.build_placement_envelope()
        rows = rep.get("placement", {})
        placement = {
            "source": "bench/landsea/envelope.py:build_placement_envelope",
            "available": True,
            "read_only": True,
            "land": {k: rows.get("land", {}).get(k) for k in ("chosen", "bound", "c_kernel")},
            "sea": {k: rows.get("sea", {}).get(k) for k in ("chosen", "bound", "c_kernel")},
            "trit_inference": {k: rows.get("trit_inference", {}).get(k) for k in ("chosen", "bound", "c_kernel", "owner")},
            "c_kernel_owner": rep.get("c_kernel_owner"),
        }
    except Exception as exc:  # pragma: no cover - defensive
        placement["error"] = type(exc).__name__

    compute_env: Dict[str, Any] = {"source": "ports/compute_env.py", "available": False}
    try:
        ce = importlib.import_module("ports.compute_env")
        compute_env = {
            "source": "ports/compute_env.py",
            "available": True,
            "read_only": True,
            "profiles": list(getattr(ce, "PROFILES", []) or []),
            "protocol": getattr(ce, "PROTOCOL", None),
        }
    except Exception as exc:  # pragma: no cover - defensive
        compute_env["error"] = type(exc).__name__

    return {
        "profile": prof,
        "placement_envelope": placement,
        "compute_env": compute_env,
        "heads": {
            "land": {"engine": "python", "domain_engine": "JuniorLand", "is_c_kernel": False},
            "sea": {"engine": "python", "domain_engine": "JuniorSea", "is_c_kernel": False},
            "trit_pack": {"engine": "python_t0_stdlib", "c_kernel_owner": "goldend", "native_loaded": False},
        },
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "c_kernel_owner": "goldend",
        "home_is_linux_kernel_tree": False,
        "sea_pin_added": False,
    }


# ---------------------------------------------------------------------------
# Winsor-P95 -> junior_absmean
# ---------------------------------------------------------------------------

def _floats(values: Sequence[Any]) -> List[float]:
    out: List[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("freight delta must be numeric, got " + type(v).__name__)
        f = float(v)
        if not math.isfinite(f):
            raise ValueError("freight delta must be finite")
        out.append(f)
    return out


def flatten_freight_deltas(freight_deltas: Any) -> List[float]:
    """Accept a flat numeric list or rows of {delta|values|vendor_delta|freight_delta}."""
    if freight_deltas is None:
        return list(DEFAULT_FREIGHT_DELTAS)
    if isinstance(freight_deltas, dict):
        freight_deltas = [freight_deltas]
    if not isinstance(freight_deltas, (list, tuple)):
        raise ValueError("freight_deltas must be a list")
    out: List[float] = []
    for row in freight_deltas:
        if isinstance(row, dict):
            picked = None
            for k in ("delta", "values", "vendor_delta", "freight_delta"):
                if k in row:
                    picked = row[k]
                    break
            if picked is None:
                raise ValueError("freight delta row needs a delta/values field")
            if isinstance(picked, (list, tuple)):
                out.extend(_floats(picked))
            else:
                out.extend(_floats([picked]))
        elif isinstance(row, (list, tuple)):
            out.extend(_floats(row))
        else:
            out.extend(_floats([row]))
    if not out:
        raise ValueError("freight_deltas must not be empty")
    return out


def winsor_p95(values: Sequence[float], percentile: float = WINSOR_P) -> Dict[str, Any]:
    """Symmetric Winsorization at the given percentile of |v|."""
    vals = _floats(values)
    if not vals:
        return {"values": [], "cap": 0.0, "percentile": percentile, "clipped": 0}
    abs_sorted = sorted(abs(v) for v in vals)
    cap = abs_sorted[int((len(vals) - 1) * float(percentile))]
    clipped = [max(-cap, min(cap, v)) for v in vals]
    return {
        "values": clipped,
        "cap": cap,
        "percentile": percentile,
        "clipped": sum(1 for a, b in zip(vals, clipped) if a != b),
    }


def junior_absmean(values: Sequence[float]) -> Dict[str, Any]:
    """BitNet b1.58 absmean ternary quantization to {-1, 0, +1} (0.5*scale threshold)."""
    vals = _floats(values)
    n = len(vals)
    if n == 0:
        return {"trits": [], "scale": 0.0, "threshold": 0.0, "pos_mask": 0, "neg_mask": 0, "energy": 0}
    scale = sum(abs(v) for v in vals) / n
    thresh = 0.5 * scale
    trits: List[int] = []
    pos = neg = 0
    if scale < 1e-12:
        trits = [0] * n
    else:
        for i, v in enumerate(vals):
            if v > thresh:
                trits.append(1)
                pos |= 1 << i
            elif v < -thresh:
                trits.append(-1)
                neg |= 1 << i
            else:
                trits.append(0)
    return {
        "trits": trits,
        "scale": scale,
        "threshold": thresh,
        "pos_mask": pos,
        "neg_mask": neg,
        "energy": sum(1 for t in trits if t != 0),
    }


def _quantize(values: Sequence[float], percentile: float = WINSOR_P, scale_factor: float = 1.0) -> Dict[str, Any]:
    w = winsor_p95(values, percentile)
    q = junior_absmean([v * scale_factor for v in w["values"]])
    q["winsor_cap"] = w["cap"]
    q["winsor_percentile"] = percentile
    return q


# ---------------------------------------------------------------------------
# STARS Phase 1 packing + exact energy-bound lookup
# ---------------------------------------------------------------------------

def _stars_modules() -> Optional[Tuple[Any, Any]]:
    try:
        bc = importlib.import_module("goldend.stars.bitcos_codec")
        tr = importlib.import_module("goldend.stars.trit_layout_router")
        return bc, tr
    except Exception:
        return None


def pack_delta(trits: Sequence[int]) -> Dict[str, Any]:
    """Pack the ternary delta with the live STARS Phase 1 adaptive layout."""
    vals = [int(t) for t in trits]
    mods = _stars_modules()
    if mods is not None and vals:
        bc, tr = mods
        env = tr.pack_adaptive(vals)
        restored = tr.unpack_adaptive(env)
        return {
            "codec_backend": "goldend.stars.trit_layout_router.pack_adaptive",
            "layout": env["layout"],
            "layout_reason": env["reason"],
            "zero_density": env["zero_density"],
            "length": len(vals),
            "nnz": env["nnz"],
            "data_hex": env["data_hex"],
            "payload_bytes": env["payload_bytes"],
            "effective_bpw": env["effective_bpw"],
            "roundtrip_exact": restored == vals,
            "candidate_wire_bytes": {
                "i2_s": len(bc.pack_i2s(vals, mode="gaia_i2s")),
                "base243": len(bc.pack_base243(vals)),
                "bitcos": len(bc.pack_bitcos(vals)),
            },
            "pack_close_256": env["close_256"],
        }
    packed_hex = None
    try:
        ce = importlib.import_module("ports.compute_env")
        packed_hex = ce.i2s_pack_py(vals).hex()
    except Exception:
        packed_hex = None
    return {
        "codec_backend": "ports.compute_env.i2s_pack_py (stars unavailable)",
        "layout": "i2_s",
        "length": len(vals),
        "nnz": sum(1 for t in vals if t != 0),
        "data_hex": packed_hex,
        "roundtrip_exact": None,
    }


def _seeded_trits(seed: str, density: float, dim: int) -> List[int]:
    out: List[int] = []
    for i in range(dim):
        h = hashlib.sha256((seed + "|" + str(i)).encode("utf-8")).digest()
        frac = int.from_bytes(h[:4], "big") / 2**32
        if frac < density:
            out.append(1 if h[4] & 1 else -1)
        else:
            out.append(0)
    return out


_DEFAULT_CATALOG_SPEC: Tuple[Tuple[str, float], ...] = (
    ("climbs_freight_vendor_alpha", 1.0),
    ("climbs_freight_vendor_bravo", 0.6),
    ("climbs_route_manifest", 0.5),
    ("sparse_pallet_a", 0.03),
    ("sparse_pallet_b", 0.0),
    ("sparse_crate_c", 0.03),
    ("sparse_dock_d", 0.0),
    ("sparse_label_e", 0.02),
    ("sparse_tag_f", 0.03),
    ("sparse_bin_g", 0.0),
    ("sparse_strap_h", 0.02),
    ("sparse_seal_i", 0.0),
)


def default_candidates(query: Sequence[int]) -> List[Dict[str, Any]]:
    dim = len(query)
    q = list(query)
    if not any(q):
        q = _seeded_trits("climbs_freight_query", 0.5, dim)
    out: List[Dict[str, Any]] = []
    for idx, (cid, density) in enumerate(_DEFAULT_CATALOG_SPEC):
        if idx == 0:
            trits = list(q)
        elif density >= 0.4:
            base = _seeded_trits("cand:" + cid, density, dim)
            trits = [q[i] if (q[i] != 0 and (i + idx) % 3 != 0) else base[i] for i in range(dim)]
        else:
            trits = _seeded_trits("cand:" + cid, density, dim)
        out.append({"id": cid, "trits": trits})
    return out


def _normalize_candidates(candidates: Optional[Sequence[Any]], query: Sequence[int]) -> List[Dict[str, Any]]:
    if candidates is None:
        return default_candidates(query)
    dim = len(query)
    out: List[Dict[str, Any]] = []
    seen = set()
    for i, c in enumerate(candidates):
        if not isinstance(c, dict):
            raise ValueError("each candidate must be a dict with id and trits")
        cid = str(c.get("id") or c.get("asset_id") or ("candidate_" + str(i)))
        trits = c.get("trits")
        if not isinstance(trits, (list, tuple)) or len(trits) != dim:
            raise ValueError("candidate " + cid + " trits must be a list of " + str(dim) + " values in -1,0,1")
        for t in trits:
            if isinstance(t, bool) or t not in (-1, 0, 1):
                raise ValueError("candidate " + cid + " has invalid trit " + repr(t))
        if cid in seen:
            raise ValueError("duplicate candidate id " + cid)
        seen.add(cid)
        row: Dict[str, Any] = {"id": cid, "trits": [int(t) for t in trits]}
        if c.get("path") is not None:
            row["path"] = str(c["path"])
        out.append(row)
    if not out:
        raise ValueError("candidates must not be empty")
    return out


def _dot(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(0 if (x == 0 or y == 0) else (1 if x == y else -1) for x, y in zip(a, b))


def _brute_force_topk(query: Sequence[int], catalog: Sequence[Dict[str, Any]], min_dot: int, top_k: int) -> List[Dict[str, Any]]:
    scored = []
    for c in catalog:
        if c.get("path") is not None:
            p = str(c["path"]).lower()
            if p.rsplit(".", 1)[-1] in ("gguf", "int8", "blend", "glb", "stl", "so", "dylib", "dll", "safetensors", "bin", "onnx", "pt", "pth") and "." in p:
                continue
        d = _dot(query, c["trits"])
        if d >= min_dot:
            scored.append((d, c["id"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [{"id": cid, "dot": d} for d, cid in scored[:top_k]]


def lookup_exact_bound(
    query: Sequence[int],
    candidates: Optional[Sequence[Any]] = None,
    *,
    min_dot: int = 1,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Top-K lookup through the live exact energy upper-bound pre-filter."""
    q = [int(t) for t in query]
    catalog = _normalize_candidates(candidates, q)
    mods = _stars_modules()
    if mods is not None and any(q):
        _, tr = mods
        res = tr.exact_energy_bound_search(q, catalog, min_dot=min_dot, top_k=top_k)
        matches = [{"id": m["id"], "dot": m["dot"]} for m in res["matches"]]
        stats = dict(res["filter_stats"])
        brute = _brute_force_topk(q, catalog, min_dot, top_k)
        got = {(m["id"], m["dot"]) for m in matches}
        want = {(m["id"], m["dot"]) for m in brute}
        fn = len(want - got)
        return {
            "filter_backend": "goldend.stars.trit_layout_router",
            "filter_function": "exact_energy_bound_search",
            "bound": "<q, r> <= min(E_q, E_r)",
            "min_dot": min_dot,
            "top_k": top_k,
            "matches": matches,
            "brute_force_matches": brute,
            "filter_stats": {
                "total": int(stats.get("total", len(catalog))),
                "evaluated": int(stats.get("evaluated", 0)),
                "pruned": int(stats.get("pruned", 0)),
                "opaque_skipped": int(stats.get("opaque_skipped", 0)),
                "candidates": len(catalog),
                "exact_zero_fn": bool(stats.get("exact_zero_fn", True)),
            },
            "false_negatives": fn,
            "exact_vs_brute_force": fn == 0 and matches == brute,
            "query_energy": sum(1 for t in q if t != 0),
            "horizon_trit_math_compatibility": (
                "kernel.bench.horizon_trit_math bounds route key 11*dot - 9*ham; exact, zero false "
                "negatives, different score; used only as fallback when STARS is not importable"
            ),
        }
    htm = importlib.import_module("kernel.bench.horizon_trit_math")
    dim = len(q)
    qq = q if any(q) else [1] + [0] * (dim - 1)

    def planes(trits: Sequence[int]) -> Tuple[bytes, bytes, int]:
        pos = bytearray((dim + 7) // 8)
        neg = bytearray((dim + 7) // 8)
        e = 0
        for i, t in enumerate(trits):
            bit = 1 << (7 - (i & 7))
            if t == 1:
                pos[i >> 3] |= bit
                e += 1
            elif t == -1:
                neg[i >> 3] |= bit
                e += 1
        return bytes(pos), bytes(neg), e

    q_planes = planes(qq)
    cents = {c["id"]: planes(c["trits"]) for c in catalog}
    index = htm.build_centroid_index(cents, dim=dim)
    peaks = {cid: 29 * dim for cid in cents}
    best, best_key, st = htm.filter_route_indexed(q_planes, index, peaks)
    qp, qn = htm.planes_to_ints(q_planes[0], q_planes[1])
    brute_rows = []
    for cid, (cp, cn, ce) in cents.items():
        cip, cin = htm.planes_to_ints(cp, cn)
        brute_rows.append((htm.route_key_planes(qp, qn, cip, cin, q_planes[2], ce), cid))
    bk = max(k for k, _ in brute_rows)
    winners = sorted(cid for k, cid in brute_rows if k == bk)
    fn = 0 if best_key == bk and best in winners else 1
    return {
        "filter_backend": "kernel.bench.horizon_trit_math",
        "filter_function": "filter_route_indexed",
        "bound": "route_key <= key_upper_bound(Eq, Er) = 29*min(Eq, Er) - 9*(Eq + Er)",
        "matches": [{"id": best, "key": best_key}] if best is not None else [],
        "brute_force_matches": winners,
        "filter_stats": {
            "total": len(catalog),
            "evaluated": int(st["evaluated"]),
            "pruned": int(st["pruned"]),
            "opaque_skipped": 0,
            "candidates": len(catalog),
        },
        "false_negatives": fn,
        "exact_vs_brute_force": fn == 0,
        "query_energy": sum(1 for t in q if t != 0),
    }


# ---------------------------------------------------------------------------
# JEPA ham_pq drift
# ---------------------------------------------------------------------------

def ham_pq_masks(pos_a: int, neg_a: int, pos_b: int, neg_b: int) -> int:
    return (int(pos_a) ^ int(pos_b)).bit_count() + (int(neg_a) ^ int(neg_b)).bit_count()


def _norm_ham(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    dim = max(1, len(a["trits"]))
    return ham_pq_masks(a["pos_mask"], a["neg_mask"], b["pos_mask"], b["neg_mask"]) / (2.0 * dim)


def jepa_drift_report(values: Sequence[float], packed: Dict[str, Any], jepa_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Report cavity_shear (top-3 stellation observers) and L_JEPA (packed vs reference)."""
    obs_06 = _quantize(values, 0.90, 0.925)
    obs_08 = _quantize(values, 0.95, 1.0)
    obs_09 = _quantize(values, 0.98, 1.075)
    d1 = _norm_ham(obs_06, obs_08)
    d2 = _norm_ham(obs_08, obs_09)
    d3 = _norm_ham(obs_06, obs_09)
    shear = round((d1 + d2 + d3) / 3.0, 6)

    ref_vals = None
    if isinstance(jepa_metrics, dict) and jepa_metrics.get("reference_deltas") is not None:
        ref_vals = flatten_freight_deltas(jepa_metrics.get("reference_deltas"))
    if ref_vals is not None and len(ref_vals) == len(values):
        ref = _quantize(ref_vals)
        l_jepa = round(_norm_ham(packed, ref), 6)
        ref_src = "jepa_metrics.reference_deltas"
    else:
        unw = junior_absmean(values)
        l_jepa = round(_norm_ham(packed, unw), 6)
        ref_src = "unwinsorized junior_absmean of same delta"

    source = "computed"
    if isinstance(jepa_metrics, dict):
        if jepa_metrics.get("cavity_shear") is not None:
            shear = float(jepa_metrics["cavity_shear"])
            source = "jepa_metrics_override"
        if jepa_metrics.get("L_JEPA") is not None:
            l_jepa = float(jepa_metrics["L_JEPA"])
            source = "jepa_metrics_override"
    if not (math.isfinite(shear) and math.isfinite(l_jepa)):
        raise ValueError("jepa metrics must be finite")
    breach = shear > CAVITY_SHEAR_LIMIT or l_jepa > L_JEPA_LIMIT
    return {
        "metric": "ham_pq normalized bit-plane Hamming drift",
        "source": source,
        "cavity_shear": shear,
        "cavity_shear_limit": CAVITY_SHEAR_LIMIT,
        "observer_distances": {"stell06_stell08": round(d1, 6), "stell08_stell09": round(d2, 6), "stell06_stell09": round(d3, 6)},
        "L_JEPA": l_jepa,
        "L_JEPA_limit": L_JEPA_LIMIT,
        "L_JEPA_reference": ref_src,
        "breach": breach,
        "jepa_status": "CAVITY_QUARANTINE" if breach else "JEPA_WITHIN_BOUNDS",
    }


# ---------------------------------------------------------------------------
# Thermal
# ---------------------------------------------------------------------------

def _num(v: Any, name: str) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(name + " must be a number or null")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(name + " must be finite")
    return f


def thermal_policy(temp_c: Optional[float], soc_pct: Optional[float]) -> Dict[str, Any]:
    temp = _num(temp_c, "temp_c")
    soc = _num(soc_pct, "soc_pct")
    events: List[str] = []
    hot = temp is not None and temp >= THERMAL_TRACK_C_C
    low_soc = soc is not None and soc < SOC_TRACK_C_PCT
    warm = temp is not None and temp >= THERMAL_SHED_C
    if hot or low_soc:
        events.append("THERMAL_GUARD_SHED_CAD")
        events.append("TRACK_C_SHED")
        if low_soc:
            events.append("SOC_BELOW_20")
        guard, track, render = "THERMAL_GUARD_SHED_CAD", "Track C", "SHED_TO_MANIFEST_ONLY"
    elif warm:
        events.append("THERMAL_GUARD_SHED_CAD")
        guard, track, render = "THERMAL_GUARD_SHED_CAD", "Track B", "SHED_TO_MANIFEST_ONLY"
    else:
        guard, track, render = "NOMINAL", "Track A", "CONSTELLATION_LOCAL_T0"
    return {
        "temp_c": temp,
        "soc_pct": soc,
        "thermal_guard": guard,
        "track": track,
        "render_engine": render,
        "thermal_events": events,
        "thresholds": {"shed_cad_c": THERMAL_SHED_C, "track_c_c": THERMAL_TRACK_C_C, "track_c_soc_pct": SOC_TRACK_C_PCT},
        "watts_measured": False,
        "m4_claimed": False,
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def climbs_freight_intake(
    freight_deltas: Any = None,
    participating_modules: Optional[Sequence[Any]] = None,
    profile_key: str = DEFAULT_PROFILE,
    temp_c: Optional[float] = None,
    soc_pct: Optional[float] = None,
    export_dir: Optional[str] = None,
    staging_root: Optional[str] = None,
    jepa_metrics: Optional[Dict[str, Any]] = None,
    candidates: Optional[Sequence[Any]] = None,
    apply: bool = False,
) -> Dict[str, Any]:
    """Run constellation.climbs_freight_intake (dry-run; never writes)."""
    apply_requested = bool(apply)
    values = flatten_freight_deltas(freight_deltas)

    path_check = check_export_path(export_dir, staging_root)
    pins = resolve_participating_modules(participating_modules)
    heads = map_compute_heads(profile_key)
    thermal = thermal_policy(temp_c, soc_pct)

    winsor = winsor_p95(values)
    packed_q = junior_absmean(winsor["values"])
    trits = packed_q["trits"]
    packing = pack_delta(trits)
    lookup = lookup_exact_bound(trits, candidates)
    jepa = jepa_drift_report(values, packed_q, jepa_metrics)

    # In-memory pin stack only; LIFO rollback on JEPA breach. Disk is never touched.
    pin_stack: List[str] = [str(r["slug"]) for r in pins["resolved"]]
    stack_before = list(pin_stack)
    rolled_back: List[str] = []
    if jepa["breach"]:
        while pin_stack:
            rolled_back.append(pin_stack.pop())

    votes = {
        "path_hygiene": bool(path_check.get("ok")),
        "pins_resolved": bool(pins["all_resolved"]),
        "energy_bound_exact": bool(lookup["exact_vs_brute_force"]) and lookup["false_negatives"] == 0,
        "jepa_within_bounds": not jepa["breach"],
        "thermal_guard_checked": thermal["thermal_guard"] in ("NOMINAL", "THERMAL_GUARD_SHED_CAD"),
        "safety_flags_clear": all(v is False for v in SAFETY_FLAGS.values()),
    }
    votes_passed = sum(1 for v in votes.values() if v)

    manifest: Dict[str, Any] = {
        "ok": votes_passed == 6,
        "constellation_id": CONSTELLATION_ID,
        "surface": "ports/constellation_orchestrator.py",
        **standing_metadata(),
        **security_invariants(),
        "apply": False,
        "apply_requested": apply_requested,
        "dry_run": True,
        "writes_performed": 0,
        "network_calls": 0,
        "daemon_started": False,
        "export_written": False,
        "apply_note": "this slice never writes files; apply=True is recorded only",
        "path_hygiene": path_check,
        "pins": pins,
        "registry_slot_count": pins["registry_slot_count"],
        "compute_heads": heads,
        "freight_delta": {
            "length": len(values),
            "winsor_p95": {"cap": winsor["cap"], "percentile": winsor["percentile"], "clipped": winsor["clipped"]},
            "junior_absmean": {"scale": packed_q["scale"], "threshold": packed_q["threshold"], "energy": packed_q["energy"]},
            "trits": trits,
        },
        "packing": packing,
        "lookup": lookup,
        "filter_backend": lookup["filter_backend"],
        "filter_stats": lookup["filter_stats"],
        "stellation_gravity_note": dict(STELLATION_GRAVITY_NOTE),
        "jepa": jepa,
        "jepa_status": jepa["jepa_status"],
        "pin_stack_before": stack_before,
        "pin_stack_after": list(pin_stack),
        "in_memory_pin_rollback": bool(jepa["breach"]),
        "rolled_back_pins": rolled_back,
        "rollback_order": "LIFO",
        "disk_mutated": False,
        "thermal": thermal,
        "thermal_guard": thermal["thermal_guard"],
        "track": thermal["track"],
        "render_engine": thermal["render_engine"],
        "flagstaff": {
            "gate": "Flagstaff 6-vote AND",
            "votes": votes,
            "votes_passed": votes_passed,
            "votes_total": 6,
            "passed": votes_passed == 6,
        },
        "votes_passed": votes_passed,
    }
    close_256 = sha256_hex(manifest)
    manifest["close_256"] = close_256
    manifest["close"] = close_256[:16]
    manifest["close_scope"] = "canonical_manifest_before_close_fields"
    return manifest


CONSTELLATION_REGISTRY: Dict[str, Any] = {
    CONSTELLATION_ID: climbs_freight_intake,
}


def run_constellation(constellation_id: str = CONSTELLATION_ID, **kwargs: Any) -> Dict[str, Any]:
    fn = CONSTELLATION_REGISTRY.get(constellation_id)
    if fn is None:
        return {
            "ok": False,
            "error": "unknown_constellation",
            "constellation_id": constellation_id,
            "known": sorted(CONSTELLATION_REGISTRY),
            "apply": False,
            "writes_performed": 0,
            **standing_metadata(),
        }
    return fn(**kwargs)


def constellation_status() -> Dict[str, Any]:
    reg = load_pin_registry()
    mods = _stars_modules()
    return {
        "ok": True,
        "read_only": True,
        "surface": "constellation_orchestrator",
        **standing_metadata(),
        **security_invariants(),
        "registry_path": reg["path"],
        "registry_slot_count": reg["registry_slot_count"],
        "pinned_slugs": [m.get("slug") for m in reg["modules"]],
        "constellations": sorted(CONSTELLATION_REGISTRY),
        "default_participating_modules": list(DEFAULT_PARTICIPATING),
        "stars_phase1_available": mods is not None,
        "filter_backend": "goldend.stars.trit_layout_router" if mods is not None else "kernel.bench.horizon_trit_math",
        "codec_backend": "goldend.stars.bitcos_codec" if mods is not None else "ports.compute_env",
        "stellation_gravity_note": dict(STELLATION_GRAVITY_NOTE),
        "endpoints": {
            "GET /api/constellation/status": "read-only status",
            "POST /api/constellation/run": "dry-run; apply forced False",
        },
        "apply": False,
        "dry_run": True,
        "writes_performed": 0,
        "network_calls": 0,
        "daemon_started": False,
    }


def handle_constellation_run(body: Any) -> Tuple[int, Dict[str, Any]]:
    """HTTP handler body: always forces apply=False."""
    if body is None:
        body = {}
    if not isinstance(body, dict):
        return 400, {"ok": False, "error": "invalid_json_object", "apply": False, "writes_performed": 0}
    cid = body.get("constellation_id", CONSTELLATION_ID)
    if not isinstance(cid, str) or cid not in CONSTELLATION_REGISTRY:
        return 400, {"ok": False, "error": "unknown_constellation", "apply": False, "writes_performed": 0,
                     "known": sorted(CONSTELLATION_REGISTRY)}
    kwargs: Dict[str, Any] = {}
    for name in ("temp_c", "soc_pct"):
        if body.get(name) is not None:
            v = body[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return 400, {"ok": False, "error": name + " must be a number", "apply": False}
            kwargs[name] = v
    for name in ("export_dir", "staging_root", "profile_key"):
        if body.get(name) is not None:
            if not isinstance(body[name], str):
                return 400, {"ok": False, "error": name + " must be a string", "apply": False}
            kwargs[name] = body[name]
    for name in ("freight_deltas", "participating_modules", "candidates"):
        if body.get(name) is not None:
            if not isinstance(body[name], list):
                return 400, {"ok": False, "error": name + " must be a list", "apply": False}
            kwargs[name] = body[name]
    if body.get("jepa_metrics") is not None:
        if not isinstance(body["jepa_metrics"], dict):
            return 400, {"ok": False, "error": "jepa_metrics must be an object", "apply": False}
        kwargs["jepa_metrics"] = body["jepa_metrics"]
    try:
        result = CONSTELLATION_REGISTRY[cid](apply=False, **kwargs)
    except (ValueError, TypeError) as exc:
        return 400, {"ok": False, "error": str(exc), "apply": False, "writes_performed": 0}
    result["apply"] = False
    result["http_apply_forced_false"] = True
    veto = (not result["path_hygiene"].get("ok")) or bool(result["pins"]["vetoed"])
    return (400 if veto else 200), result


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="STARS constellation orchestrator (dry-run)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--temp-c", type=float, default=None)
    ap.add_argument("--soc-pct", type=float, default=None)
    a = ap.parse_args(argv)
    out = constellation_status() if a.status else climbs_freight_intake(temp_c=a.temp_c, soc_pct=a.soc_pct, apply=False)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
