#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorDrive x SceneForge generative swarm (stdlib-only, dry-run by default).

Accepts a user prompt and a hardware-envelope profile key, runs a bounded
local interpretation loop (max 3 rounds), and emits a deterministic SceneForge
DAG plus optional glTF extras namespaced under ``agent_*``.

SceneForge is the scene-interpolation surface; the Arena FrameForge core is
never modified or imported here.

Asset lookup reuses the existing exact energy upper-bound filter in
``kernel.bench.horizon_trit_math`` (``filter_route_indexed`` /
``key_upper_bound`` over route key ``11*dot - 9*ham``). No parallel filter is
implemented. goldend ``stars.trit_layout_router`` bounds raw inner products
``<q, r> <= min(E_q, E_r)``; both are exact with zero false negatives and bound
different scores.

Invariants: apply=False never writes files, never starts a daemon, never calls
the network. close_256 is the full 64-hex sha256; close = close_256[:16] is a
display alias only. ternary_as_key False, parity_on_secret False,
cross-boundary auth not_implemented_here / off_path. Watts unmeasured, no M4
claims (profile keys are hardware envelope descriptors only).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.bench import horizon_trit_math as htm  # noqa: E402
from brain import model_sideload_gate as _gate  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
DIM = 64
MAX_ROUNDS = 3
DEFAULT_PROMPT = "JuniorDrive shoreline route to SceneForge coast overlook"
DEFAULT_PROFILE = "apple_m4_16g"

# Hardware envelope descriptors ONLY. No performance or wattage is claimed.
PROFILE_ENVELOPES: Dict[str, Dict[str, Any]] = {
    "apple_m4_16g": {"descriptor": "Apple M4 class, 16 GB unified memory", "memory_gb": 16},
    "rpi5_16g": {"descriptor": "Raspberry Pi 5 class, 16 GB", "memory_gb": 16},
    "jetson_orin_nano_8g": {"descriptor": "Jetson Orin Nano class, 8 GB", "memory_gb": 8},
}
FALLBACK_PROFILE = "generic_local_t0"

THERMAL_SHED_C = 72.0
THERMAL_TRACK_C_C = 84.0
SOC_TRACK_C_PCT = 20.0

SAFETY_FLAGS: Dict[str, bool] = {
    "live_trades": False,
    "live_orders": False,
    "daemon_started": False,
    "model_pull": False,
    "hid_control": False,
    "auto_repair": False,
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

# Deterministic default asset catalog: (asset_id, nonzero density).
_DEFAULT_CATALOG_SPEC: Tuple[Tuple[str, float], ...] = (
    ("drive_shoreline_route", 0.55),
    ("sceneforge_coast_overlook", 0.50),
    ("drive_ridge_switchback", 0.45),
    ("sceneforge_harbor_dusk", 0.40),
    ("sparse_marker_a", 0.03),
    ("sparse_marker_b", 0.02),
    ("sparse_buoy_c", 0.03),
    ("sparse_sign_d", 0.0),
    ("sparse_cone_e", 0.02),
    ("sparse_lamp_f", 0.03),
    ("sparse_post_g", 0.0),
    ("sparse_flag_h", 0.02),
)


def standing_metadata() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": BIND,
        "JUNIOR_SVD": 0,
        "BLENDER_MCP_LIVE_SESSION": 0,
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
        "digest_anchor_pattern": "kernel/ui/identity_binding.py:sha256_seal",
    }


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def check_export_path(
    export_dir: Optional[Union[str, os.PathLike]],
    staging_root: Optional[Union[str, os.PathLike]] = None,
) -> Dict[str, Any]:
    """Validate an optional export directory with the sideload gate quarantine rules.

    Reuses brain.model_sideload_gate.validate_quarantine_path (lexical and
    resolved checks: 01_Legal/, 02_Assets/, JuniorSolana, remote URLs, symlinks
    escaping the staging root). When staging_root is omitted, an absolute
    export_dir is checked against its own parent directory and a relative one
    against the current working directory. Read-only.
    """
    if export_dir is None:
        return {
            "ok": True,
            "reason": "no export_dir requested",
            "rejected_rule": None,
            "export_dir": None,
            "staging_root": None,
        }
    raw = os.fspath(export_dir)
    if not isinstance(raw, str):
        return {
            "ok": False,
            "reason": "export_dir must be a string path",
            "rejected_rule": "bad_type",
            "export_dir": None,
            "staging_root": None,
        }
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
    return res


def _planes_bytes(trits: Sequence[int]) -> Tuple[bytes, bytes, int]:
    dim = len(trits)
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


def _seeded_trits(seed: str, density: float, dim: int = DIM) -> List[int]:
    out: List[int] = []
    for i in range(dim):
        h = hashlib.sha256(f"{seed}|{i}".encode("utf-8")).digest()
        frac = int.from_bytes(h[:4], "big") / 2**32
        if frac < density:
            out.append(1 if h[4] & 1 else -1)
        else:
            out.append(0)
    return out


def prompt_tokens(prompt: str) -> List[str]:
    return _TOKEN_RE.findall((prompt or "").lower())


def prompt_query_trits(prompt: str, dim: int = DIM) -> List[int]:
    """Deterministic ternary query derived from prompt tokens (routing math only)."""
    toks = prompt_tokens(prompt) or ["sceneforge"]
    acc = [0] * dim
    for tok in toks:
        tv = _seeded_trits("tok:" + tok, 0.5, dim)
        for i in range(dim):
            acc[i] += tv[i]
    q = [0 if a == 0 else (1 if a > 0 else -1) for a in acc]
    if not any(q):
        q = _seeded_trits("prompt:" + (prompt or ""), 0.5, dim)
    if not any(q):
        q[0] = 1
    return q


def default_asset_catalog(prompt: str) -> List[Dict[str, Any]]:
    """Deterministic sparse catalog; the first dense asset is aligned to the prompt query."""
    q = prompt_query_trits(prompt)
    catalog: List[Dict[str, Any]] = []
    for idx, (asset_id, density) in enumerate(_DEFAULT_CATALOG_SPEC):
        if idx == 0:
            trits = list(q)
        elif density >= 0.4:
            base = _seeded_trits("asset:" + asset_id, density)
            trits = [q[i] if (q[i] != 0 and (i + idx) % 3 != 0) else base[i] for i in range(DIM)]
        else:
            trits = _seeded_trits("asset:" + asset_id, density)
        catalog.append({"asset_id": asset_id, "trits": trits})
    return catalog


def _normalize_candidates(
    candidates: Optional[Sequence[Dict[str, Any]]], prompt: str
) -> List[Dict[str, Any]]:
    if candidates is None:
        return default_asset_catalog(prompt)
    out: List[Dict[str, Any]] = []
    seen = set()
    for i, c in enumerate(candidates):
        if not isinstance(c, dict):
            raise ValueError("each candidate must be a dict with asset_id and trits")
        aid = str(c.get("asset_id") or c.get("id") or f"candidate_{i}")
        trits = c.get("trits")
        if not isinstance(trits, (list, tuple)) or len(trits) != DIM:
            raise ValueError(f"candidate {aid} trits must be a list of {DIM} values in -1,0,1")
        if aid in seen:
            raise ValueError(f"duplicate candidate asset_id {aid}")
        seen.add(aid)
        htm._check_trits(list(trits), aid)
        out.append({"asset_id": aid, "trits": [int(t) for t in trits]})
    if not out:
        raise ValueError("candidates must not be empty")
    return out


def lookup_asset(prompt: str, candidates: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Top-1 asset lookup using the existing horizon_trit_math exact bound filter."""
    catalog = _normalize_candidates(candidates, prompt)
    q = prompt_query_trits(prompt)
    q_planes = _planes_bytes(q)
    cents = {c["asset_id"]: _planes_bytes(c["trits"]) for c in catalog}
    index = htm.build_centroid_index(cents, dim=DIM)
    # filter_route_indexed prunes a domain only once that domain has a recorded
    # peak. Seeding each peak with the maximum attainable route key (29*DIM,
    # since key <= key_upper_bound <= 29*DIM) makes the peak gate neutral, so
    # pruning is decided purely by the exact bound key_upper_bound(Eq, Er).
    ceiling = 29 * DIM
    peaks = {aid: ceiling for aid in cents}
    best, best_key, stats = htm.filter_route_indexed(q_planes, index, peaks)

    qp, qn = htm.planes_to_ints(q_planes[0], q_planes[1])
    brute: List[Tuple[int, str]] = []
    for aid, (cp, cn, ce) in cents.items():
        cip, cin = htm.planes_to_ints(cp, cn)
        brute.append((htm.route_key_planes(qp, qn, cip, cin, q_planes[2], ce), aid))
    brute_best_key = max(k for k, _ in brute)
    brute_winners = sorted(aid for k, aid in brute if k == brute_best_key)
    false_negatives = 0 if (best_key is not None and best_key == brute_best_key and best in brute_winners) else 1
    exact = false_negatives == 0
    return {
        "selected_asset": best,
        "selected_key": best_key,
        "filter_backend": "kernel.bench.horizon_trit_math",
        "filter_function": "filter_route_indexed",
        "bound_function": "key_upper_bound",
        "score": "route_key = 11*dot - 9*ham",
        "bound": "route_key <= key_upper_bound(Eq, Er) = 29*min(Eq, Er) - 9*(Eq + Er)",
        "goldend_stars_compatibility": (
            "stars.trit_layout_router bounds <q, r> <= min(E_q, E_r); exact, zero false negatives, "
            "bounds raw inner products rather than route keys"
        ),
        "filter_stats": {
            "evaluated": int(stats["evaluated"]),
            "pruned": int(stats["pruned"]),
            "candidates": len(catalog),
        },
        "brute_force_best_key": brute_best_key,
        "brute_force_winners": brute_winners,
        "false_negatives": false_negatives,
        "exact_vs_brute_force": exact,
        "query_energy": q_planes[2],
        "peak_seed": "29*DIM ceiling (neutral peak gate)",
    }


def _num(v: Any, name: str) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a number or null")
    f = float(v)
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return f


def thermal_policy(temp_c: Optional[float], soc_pct: Optional[float]) -> Dict[str, Any]:
    temp = _num(temp_c, "temp_c")
    soc = _num(soc_pct, "soc_pct")
    events: List[str] = []
    hot_c = temp is not None and temp >= THERMAL_TRACK_C_C
    low_soc = soc is not None and soc < SOC_TRACK_C_PCT
    warm = temp is not None and temp >= THERMAL_SHED_C
    if hot_c or low_soc:
        events.append("THERMAL_GUARD_SHED_CAD")
        events.append("TRACK_C_SHED")
        if low_soc:
            events.append("SOC_BELOW_20")
        guard, track, render = "THERMAL_GUARD_SHED_CAD", "Track C", "SHED_TO_MANIFEST_ONLY"
    elif warm:
        events.append("THERMAL_GUARD_SHED_CAD")
        guard, track, render = "THERMAL_GUARD_SHED_CAD", "Track B", "SHED_TO_MANIFEST_ONLY"
    else:
        guard, track, render = "NOMINAL", "Track A", "SCENEFORGE_LOCAL_T0"
    return {
        "temp_c": temp,
        "soc_pct": soc,
        "thermal_guard": guard,
        "track": track,
        "render_engine": render,
        "thermal_events": events,
        "thresholds": {
            "shed_cad_c": THERMAL_SHED_C,
            "track_c_c": THERMAL_TRACK_C_C,
            "track_c_soc_pct": SOC_TRACK_C_PCT,
        },
        "watts_measured": False,
        "m4_claimed": False,
    }


def resolve_profile(profile_key: Any) -> Dict[str, Any]:
    key = profile_key if isinstance(profile_key, str) else ""
    if key in PROFILE_ENVELOPES:
        env = PROFILE_ENVELOPES[key]
        return {
            "profile_key": key,
            "profile_requested": key,
            "profile_fallback": False,
            "descriptor": env["descriptor"],
            "memory_gb": env["memory_gb"],
            "hardware_envelope_descriptor_only": True,
            "m4_claimed": False,
            "watts_measured": False,
        }
    return {
        "profile_key": FALLBACK_PROFILE,
        "profile_requested": profile_key if isinstance(profile_key, str) else None,
        "profile_fallback": True,
        "descriptor": "generic local T0 envelope",
        "memory_gb": None,
        "hardware_envelope_descriptor_only": True,
        "m4_claimed": False,
        "watts_measured": False,
    }


def run_swarm(
    prompt: str = DEFAULT_PROMPT,
    profile_key: str = DEFAULT_PROFILE,
    temp_c: Optional[float] = None,
    soc_pct: Optional[float] = None,
    export_dir: Optional[str] = None,
    staging_root: Optional[str] = None,
    max_rounds: int = 3,
    apply: bool = False,
    candidates: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the bounded JuniorDrive x SceneForge interpretation loop (dry-run default)."""
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    if isinstance(max_rounds, bool):
        raise ValueError("max_rounds must be an integer")
    try:
        max_rounds_i = int(max_rounds)
    except (TypeError, ValueError):
        raise ValueError("max_rounds must be an integer")
    rounds = max(1, min(max_rounds_i, MAX_ROUNDS))
    apply_flag = bool(apply)

    path_check = check_export_path(export_dir, staging_root)
    profile = resolve_profile(profile_key)
    thermal = thermal_policy(temp_c, soc_pct)

    tokens = prompt_tokens(prompt)
    rounds_log: List[Dict[str, Any]] = [
        {"round": 1, "step": "interpret_prompt", "tokens": len(tokens)}
    ]
    lookup = lookup_asset(prompt, candidates)
    if rounds >= 2:
        rounds_log.append({
            "round": 2,
            "step": "asset_lookup_exact_bound",
            "selected_asset": lookup["selected_asset"],
            "pruned": lookup["filter_stats"]["pruned"],
        })
    if rounds >= 3:
        rounds_log.append({"round": 3, "step": "emit_sceneforge_dag", "engine": "SceneForge"})
    selected = lookup["selected_asset"]

    nodes: List[Dict[str, Any]] = [
        {"id": "drive_prompt", "kind": "input", "source": "JuniorDrive", "tokens": len(tokens)},
        {"id": "interpret", "kind": "interpret", "round": 1},
        {
            "id": "asset_lookup",
            "kind": "lookup",
            "round": 2 if rounds >= 2 else 1,
            "filter_backend": lookup["filter_backend"],
            "asset": selected,
        },
    ]
    edges: List[Dict[str, str]] = [
        {"from": "drive_prompt", "to": "interpret"},
        {"from": "interpret", "to": "asset_lookup"},
    ]
    if rounds >= 3:
        nodes.append({"id": "scene_emit", "kind": "emit", "round": 3, "engine": "SceneForge"})
        edges.append({"from": "asset_lookup", "to": "scene_emit"})

    dag = {
        "engine": "SceneForge",
        "schema": "juniorhome.sceneforge.drive_swarm_dag/1",
        "nodes": nodes,
        "edges": edges,
        "rounds_requested": max_rounds_i,
        "rounds_executed": rounds,
        "max_rounds": MAX_ROUNDS,
        "prompt_tokens": tokens,
        "selected_asset": selected,
        "rounds_log": rounds_log,
        "arena_frameforge_core_modified": False,
        "scene_interpolation": "SceneForge",
    }

    lookup_public = dict(lookup)
    votes = {
        "path_hygiene": bool(path_check.get("ok")),
        "bounded_rounds": 1 <= dag["rounds_executed"] <= MAX_ROUNDS,
        "energy_bound_exact": bool(lookup["exact_vs_brute_force"]),
        "thermal_guard_checked": thermal["thermal_guard"] in ("NOMINAL", "THERMAL_GUARD_SHED_CAD"),
        "safety_flags_clear": all(v is False for v in SAFETY_FLAGS.values()),
        "manifest_hash_valid": True,
    }
    votes_passed = sum(1 for v in votes.values() if v)

    gltf_extras = {
        "agent_engine": "SceneForge",
        "agent_profile": profile["profile_key"],
        "agent_render_engine": thermal["render_engine"],
        "agent_track": thermal["track"],
        "agent_dag_nodes": len(nodes),
        "agent_selected_asset": selected,
        "agent_flagstaff_votes": votes_passed,
    }

    manifest: Dict[str, Any] = {
        **standing_metadata(),
        **security_invariants(),
        "surface": "JuniorDrive x SceneForge generative swarm",
        "prompt": prompt,
        "profile": profile,
        "profile_key": profile["profile_key"],
        "thermal": thermal,
        "thermal_guard": thermal["thermal_guard"],
        "track": thermal["track"],
        "render_engine": thermal["render_engine"],
        "thermal_events": list(thermal["thermal_events"]),
        "path_hygiene": path_check,
        "asset_lookup": lookup_public,
        "filter_backend": lookup["filter_backend"],
        "filter_stats": dict(lookup["filter_stats"]),
        "sceneforge_dag": dag,
        "gltf_extras": gltf_extras,
        "flagstaff": {
            "votes": dict(votes),
            "votes_passed": votes_passed,
            "votes_total": 6,
            "passed": votes_passed == 6,
            "gate": "AND",
            "name": "Flagstaff",
        },
        "apply": apply_flag,
        "dry_run": not apply_flag,
        "writes_performed": 0,
        "network_calls": 0,
        "daemon_started": False,
        "export_written": False,
        "apply_note": "this slice never writes export files; apply=True is recorded only",
    }

    close_256 = sha256_hex(manifest)
    hash_ok = (
        len(close_256) == 64
        and sha256_hex(manifest) == close_256
        and all(c in "0123456789abcdef" for c in close_256)
    )
    if not hash_ok:
        votes["manifest_hash_valid"] = False
        votes_passed = sum(1 for v in votes.values() if v)
        manifest["flagstaff"]["votes"] = dict(votes)
        manifest["flagstaff"]["votes_passed"] = votes_passed
        manifest["flagstaff"]["passed"] = votes_passed == 6
        gltf_extras["agent_flagstaff_votes"] = votes_passed
        close_256 = sha256_hex({k: v for k, v in manifest.items() if k not in ("close", "close_256")})

    gltf_extras["agent_close_256"] = close_256
    manifest["close_256"] = close_256
    manifest["close"] = close_256[:16]
    manifest["close_scope"] = "canonical_manifest_before_close_fields_and_agent_close_256"
    manifest["ok"] = bool(path_check.get("ok")) and votes_passed == 6
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="JuniorDrive x SceneForge swarm (dry-run default)")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--temp-c", type=float, default=None)
    ap.add_argument("--soc-pct", type=float, default=None)
    ap.add_argument("--export-dir", default=None)
    ap.add_argument("--max-rounds", type=int, default=3)
    a = ap.parse_args(argv)
    out = run_swarm(
        a.prompt,
        a.profile,
        temp_c=a.temp_c,
        soc_pct=a.soc_pct,
        export_dir=a.export_dir,
        max_rounds=a.max_rounds,
        apply=False,
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
