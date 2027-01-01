#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Package sync of JuniorStock engine/arch_registry.py.

JuniorStock modern JuniorCloud arch alignment (stage147).

Registry32 controlled variables for the stock inference surface,
mirroring web3node registry32 discipline (pipeline16 + coral8 +
mem-ledger8): every variable named, ranged, labelled
default|candidate|sealed; unknown/out-of-range/sealed changes
raise; candidates run per-record labelled, never silent defaults.
Mem-ledger records: close-linked sha256 close_256 + prev_close,
full registry snapshot + snapshot close, caller source+timestamp
(no wall clock in seal), descriptive_only, advice=false.
Flagstaff pore: 6-vote AND (v1_-v6_ lowercase canonical),
JuniorGuard gate; missing vote abstains, any false denies.
Chronos canonical clock label; Chronus is a superseded alias and
is rejected, never silently rewritten. Trit packing I2_S display
only, never key/address. Vault/coral/stellation fields come from
sovereign_engine; consensus/paper from profit_oracle_tracking.
Flags mint/socket/fetch/model_pull/ue5_launch/ml_kem/train false
sealed. No I/O, no SVD, no unique/personalized calls, MIT.
Primary: JuniorStock slot10; JuniorHome is package sync.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

try:
    from profit_oracle_tracking import (
        GENESIS_PREV, consensus_fields, verify_chain)
    from markets_status import graph_readout, sovereign_fields
    from markets_status import _pack_i2s as pack_i2s
except ImportError:
    from kernel.ui.profit_oracle_tracking import (  # type: ignore
        GENESIS_PREV, consensus_fields, verify_chain)
    from kernel.ui.markets_status import (  # type: ignore
        graph_readout, sovereign_fields)
    from kernel.ui.markets_status import _pack_i2s as pack_i2s  # type: ignore


def _components(nodes, edges):
    parent = {n: n for n in nodes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for e in edges:
        ra, rb = find(e["a"]), find(e["b"])
        if ra != rb:
            parent[ra] = rb
    return len({find(n) for n in nodes}) if nodes else 0

AUDIT_DATE = "2026-12-31"
VOTE_KEYS = ("v1_", "v2_", "v3_", "v4_", "v5_", "v6_")

# name -> (default, allowed-or-(lo,hi), label, source); 32 entries
REGISTRY = {
    "velocity_deadband_milli_pct": (5, (1, 50), "candidate",
                                    "sovereign trit velocity deadband"),
    "acceleration_deadband_milli_pct": (5, (1, 50), "candidate",
                                        "sovereign trit accel deadband"),
    "zscore_deadband_milli": (250, (1, 1000), "candidate",
                              "sovereign trit z deadband"),
    "return_trit_deadband_milli_pct": (10, (1, 100), "candidate",
                                       "returns20 trit deadband"),
    "history_sessions_min": (21, (21, 21), "default",
                             "21 closes or abstain, frozen"),
    "velocity_window": (5, (2, 20), "candidate", "velocity sessions"),
    "zscore_window": (20, (5, 60), "candidate", "z-score sessions"),
    "trit_vector_len": (20, (4, 64), "candidate", "returns trit vector"),
    "stellation_threshold_milli": (500, (0, 1000), "candidate",
                                   "bound-prune agreement threshold"),
    "treemap_weight_base_milli": (1000, (0, 5000), "candidate",
                                  "treemap area = base + |z|"),
    "coral_loss_max_milli": (500, (0, 1000), "candidate",
                             "bleaching max loss fraction"),
    "paper_cap_per_order": (250, (250, 250), "sealed",
                            "paper gate per-order cap"),
    "paper_cap_aggregate": (1000, (1000, 1000), "sealed",
                            "paper gate aggregate cap"),
    "horizon_sessions": (7, (1, 60), "candidate",
                         "outcome scoring horizon"),
    "descriptive_only": (True, (True,), "sealed",
                         "descriptive fields, never calls"),
    "advice": (False, (False,), "sealed", "advice=false HARD"),
    "executed": (False, (False,), "sealed", "paper only, no broker"),
    "train": (False, (False,), "sealed", "train=false HARD"),
    "fetch": (False, (False,), "sealed",
              "operator click in UI only, never lane"),
    "socket": (False, (False,), "sealed", "socket=false HARD"),
    "model_pull": (False, (False,), "sealed", "model_pull=false HARD"),
    "mint": (False, (False,), "sealed", "mint=false HARD"),
    "ue5_launch": (False, (False,), "sealed", "ue5_launch=false HARD"),
    "ml_kem": (False, (False,), "sealed", "ml_kem=false HARD"),
    "pore_votes": (6, (6, 6), "default", "Flagstaff 6-vote AND frozen"),
    "gate320": (-320, (-320, -320), "default",
                "legacy scorer gate dim64, frozen"),
    "scorer_policy": ("legacy_11dot_9ham",
                      ("legacy_11dot_9ham", "tanimoto_rerank_candidate",
                       "soft_meteor_candidate", "tile_array_candidate"),
                      "default", "candidates labelled, never default"),
    "chronos_label": ("chronos", ("chronos",), "sealed",
                      "Chronos canonical; Chronus superseded alias"),
    "guard_name": ("JuniorGuard", ("JuniorGuard",), "sealed",
                   "JuniorGuard canonical gate name"),
    "candidate_never_default": (True, (True,), "sealed",
                                "candidate promotion needs Cloud word"),
    "registry_schema": ("juniorstock-arch/1", ("juniorstock-arch/1",),
                        "sealed", "arch registry schema"),
    "weights_state": ("weights_absent", ("weights_absent",), "sealed",
                      "no resident weights claimed"),
}
assert len(REGISTRY) == 32, len(REGISTRY)


class VariableViolation(RuntimeError):
    pass


def resolve_vars(overrides: Optional[Dict[str, Any]] = None
                 ) -> Dict[str, Any]:
    snap = {k: v[0] for k, v in REGISTRY.items()}
    for k, val in (overrides or {}).items():
        if k not in REGISTRY:
            raise VariableViolation(f"unknown arch variable {k!r}")
        default, allowed, label, _src = REGISTRY[k]
        if label == "sealed" and val != default:
            raise VariableViolation(
                f"{k} sealed at {default!r}; change needs Cloud word")
        if (isinstance(allowed, tuple) and len(allowed) == 2
                and all(isinstance(x, int) and not isinstance(x, bool)
                        for x in allowed)
                and not isinstance(val, bool)):
            if not isinstance(val, int) or not allowed[0] <= val <= allowed[1]:
                raise VariableViolation(f"{k}={val!r} outside {allowed}")
        elif val not in allowed:
            raise VariableViolation(f"{k}={val!r} not in {allowed}")
        snap[k] = val
    return snap


def snapshot_close(snap: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        snap, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def flagstaff_pore(votes: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """JuniorGuard Flagstaff pore: 6-vote AND, abstain on missing."""
    votes = votes or {}
    unknown = sorted(set(votes) - set(VOTE_KEYS))
    if unknown:
        raise VariableViolation(f"unknown vote keys {unknown}; "
                                "v1_-v6_ lowercase canonical")
    missing = [k for k in VOTE_KEYS if k not in votes]
    if missing:
        return {"guard": "JuniorGuard", "pore": "ABSTAIN",
                "missing": missing, "votes": dict(votes)}
    if all(votes[k] is True for k in VOTE_KEYS):
        pore = "ALLOW"
    elif any(votes[k] is False for k in VOTE_KEYS):
        pore = "DENY"
    else:
        pore = "ABSTAIN"
    return {"guard": "JuniorGuard", "pore": pore,
            "missing": [], "votes": dict(votes)}


def chronos_stamp(timestamp: str) -> Dict[str, str]:
    if "chronus" in timestamp.lower():
        raise VariableViolation(
            "Chronus superseded alias; Chronos canonical")
    return {"clock": "chronos", "timestamp": timestamp}


def unpack_i2s(hex_text: str, count: int) -> List[int]:
    """Inverse of sovereign pack_i2s (display roundtrip check)."""
    inv = {0: 0, 1: 1, 2: -1}
    raw = bytes.fromhex(hex_text)
    out: List[int] = []
    for byte in raw:
        for j in range(4):
            out.append(inv[(byte >> (2 * j)) & 0b11])
    return out[:count]


def mem_ledger_record(symbol: str, closes: List[float], source: str,
                      timestamp: str,
                      overrides: Optional[Dict[str, Any]] = None,
                      votes: Optional[Dict[str, Any]] = None,
                      prev_close: str = GENESIS_PREV) -> Dict[str, Any]:
    """Close-linked descriptive record with registry32 snapshot."""
    snap = resolve_vars(overrides)
    c = consensus_fields(closes)
    tile = {"symbol": symbol.upper()}
    tile.update(sovereign_fields(closes))
    graph = graph_readout(
        [tile], snap["stellation_threshold_milli"] / 1000.0)
    _edges = graph["stellation"]["edges"]
    _nodes = [symbol.upper()] if tile.get("polyp") else []
    _b0 = _components(_nodes, _edges)
    record: Dict[str, Any] = {
        "schema": "juniorstock-arch/1",
        "symbol": symbol.upper(), "source": source,
        "chronos": chronos_stamp(timestamp),
        "status": c["status"], "reason": c["reason"],
        "direction_trit": c.get("direction_trit", 0),
        "reference_close": closes[-1] if closes else None,
        "fields": {k: c["fields"].get(k) for k in
                   ("velocity_pct_day", "acceleration_pct_day",
                    "zscore", "mesh_fold", "phase", "polyp")},
        "trit_i2s": (c["fields"]["trit"]["returns20_i2s"]
                     if c["fields"].get("trit") else None),
        "agreement": ({k: v["met"] for k, v in c["agreement"].items()}
                      if c["agreement"] else None),
        "coral_b0": _b0,
        "coral_b1": max(0, len(_edges) - len(_nodes) + _b0),
        "pore": flagstaff_pore(votes),
        "variables": snap, "variables_close": snapshot_close(snap),
        "registry_size": len(REGISTRY),
        "descriptive_only": True, "advice": False, "executed": False,
        "candidate_never_default": True,
        "audit_date": AUDIT_DATE, "evidence": "measured-here",
        "prev_close": prev_close,
    }
    record["close_256"] = hashlib.sha256(json.dumps(
        record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    record["close"] = record["close_256"][:16]
    return record


__all__ = ["REGISTRY", "VariableViolation", "resolve_vars",
           "snapshot_close", "flagstaff_pore", "chronos_stamp",
           "unpack_i2s", "pack_i2s", "mem_ledger_record",
           "verify_chain"]
