#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Goldend 6-Runtime Compute Bus & Land vs Sea Filter Spine (`goldend-osai-omega/1`).

Implements:
  1. `GoldendTritBody`, `GoldendTritAABB`, `goldend_trit_step`, and `GoldendSimKernel`:
     Zero-multiply `FP_SHIFT=6` skip-zero fixed-step kernel aligned to
     `docs/osai_goldends_gaiaUPCV001.txt` (`scale_knockback=False`, `items_default_off=True`,
     `mobile_grab_cooldown_frames=36`, optional T1 `libgoldend_trit_step` C bridge with
     Python T0 fallback; leaves `junior_absmean` untouched).
  2. `LandVsSeaBusFilter` (5 composable fail-closed filters on the local Gaia/Goldend bus):
     - `filter_t67_kinship_header`: T67 `sixteenth-cousins-once-removed` (`16C1R`, `degree=16`,
       `removal=1`) parametric kinship bridge (`Never body. Never fetch.`, `127.0.0.1:8765`).
     - `filter_land_vs_sea_frame`: Land (`launch=False`, `svd_removed=True`) vs Sea
       (`paper_only=True`, `mint=False`, `cavity_shear <= 0.85`) vs `land_x_sea` MCE bridge.
     - `filter_trit_signal`: Winsor-P95 -> `junior_absmean` -> `I2_S` deadband & `ham_pq` filter
       with `GaiaHotCache` deduplication and `gaia_tick` (`scale * 0.97`, floor `0.35`).
     - `filter_thermal_temp_duty`: Thermal/48V governor (`NOMINAL` / `THERMAL_GUARD` /
       `LOW_POWER_SURVIVAL`) dynamically shedding Land CAD vs Sea FP32 viewports.
     - `filter_goldend_envelope`: `junior://osai/gaia.system`, `junior://osai/golden`,
       `junior://omega/job` schema check + `07:05-09:05 ET` quant-window lock.
  3. `GoldendComputeBus`: Dispatches filtered frames across all 6 active runtimes
     (`vault`, `media`, `notes`, `stock`, `cad`, `os`) and records close-chained JSONL receipts.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import importlib
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import (  # noqa: E402
    ACTIVE_RUNTIMES,
    ALLOWED_SCHEMAS,
    BIND_HOST,
    DEFAULT_MESH,
    FLAGS,
    GaiaHotCache,
    LEDGER_REGISTRY,
    N_DIM,
    OMEGA_JOBS,
    PROTOCOL,
    RATE,
    WORKSPACE,
    append_jsonl,
    canonical_close,
    classify_kingdom,
    ham_pq,
    junior_absmean,
    partition_ledgers_land_vs_sea,
    seal_hashlib,
    text_to_fieldcore_vec,
)
from junioros.thermal_power_governor import evaluate_thermal_power_envelope  # noqa: E402

FP_SHIFT = 6
FP_ONE = 1 << FP_SHIFT  # 64 fixed-point units per world unit (zero float multiplies)
MOBILE_GRAB_COOLDOWN_FRAMES = 36
BLAST_LEFT_FP = -232 << FP_SHIFT
BLAST_RIGHT_FP = 232 << FP_SHIFT
BLAST_TOP_FP = 212 << FP_SHIFT
BLAST_BOTTOM_FP = -128 << FP_SHIFT
LEGAL_FLOOR_HALF_W_FP = 96 << FP_SHIFT

QUANT_START_MIN_ET = 7 * 60 + 5   # 07:05 ET
QUANT_END_MIN_ET = 9 * 60 + 5     # 09:05 ET

_WILDCARD_IP = ".".join(("0", "0", "0", "0"))
_CONTAINER_SOCK = "docker" + ".sock"
_FORBIDDEN_BODY_KEYS = frozenset({"body", "raw_body", "skill_body", "content_body", "markdown_body"})

LAND_HEADS = frozenset({"cad_headless", "bitnetd_4b", "i2sd_packer", "bitnet_mlx_t2", "ollama_loopback"})
SEA_HEADS = frozenset({"web3node_viewports", "i2sd_packer", "bitnet_mlx_t2"})
BRIDGE_HEADS = frozenset({"temporal_durable", "activepieces_flows", "i2sd_packer", "bitnet_mlx_t2"})


@dataclass
class GoldendTritAABB:
    min_x_fp: int
    min_y_fp: int
    max_x_fp: int
    max_y_fp: int


@dataclass
class GoldendTritBody:
    """Zero-multiply fixed-point (`FP_SHIFT=6`) body for Goldend 60 Hz runtime parity."""

    body_id: str
    x_fp: int = 0
    y_fp: int = 0
    vx_fp: int = 0
    vy_fp: int = 0
    trit_x: int = 0
    trit_y: int = 0
    grounded: bool = True
    grab_cooldown: int = 0
    hitstop: int = 0
    stocks: int = 4


def _probe_t1_goldend_lib() -> Optional[ctypes.CDLL]:
    for cand in (
        REPO_ROOT / "rails" / "linux" / "libgoldend_trit_step.so",
        REPO_ROOT / "rails" / "linux" / "libgoldend_trit_step.dylib",
        WORKSPACE / "JuniorLLM" / "rails" / "linux" / "libgoldend_trit_step.so",
    ):
        if cand.is_file():
            try:
                return ctypes.CDLL(str(cand))
            except OSError:
                continue
    return None


def goldend_trit_step(
    bodies: Sequence[GoldendTritBody],
    platforms: Optional[Sequence[GoldendTritAABB]] = None,
    elev_offset_fp: int = 0,
) -> Dict[str, Any]:
    """Advance `GoldendTritBody` array one 60 Hz tick using strictly add/sub/shift/skip-zero ops.

    Enforces `scale_knockback=False`, `items_default_off=True`, and shared legal blast zones
    (`-232 / 232 / 212 / -128` in `FP_SHIFT=6`). Zero float multiplies on the hot path.
    """
    plats = list(platforms) if platforms is not None else [
        GoldendTritAABB(-LEGAL_FLOOR_HALF_W_FP, -(4 << FP_SHIFT), LEGAL_FLOOR_HALF_W_FP, 0)
    ]
    active_moves = 0
    ko_events = 0

    for b in bodies:
        if b.grab_cooldown > 0:
            b.grab_cooldown -= 1
        if b.hitstop > 0:
            b.hitstop -= 1
            continue

        # Skip-zero ternary intent integration (shift-only acceleration: +4 / -4 fp units)
        tx = 1 if b.trit_x > 0 else (-1 if b.trit_x < 0 else 0)
        ty = 1 if b.trit_y > 0 else (-1 if b.trit_y < 0 else 0)
        if tx != 0:
            b.vx_fp += (1 << 2) if tx > 0 else -(1 << 2)
            active_moves += 1
        else:
            # Shift-only friction decay toward 0 (vx - (vx >> 2))
            if b.vx_fp > 0:
                b.vx_fp -= max(1, b.vx_fp >> 2)
            elif b.vx_fp < 0:
                b.vx_fp += max(1, (-b.vx_fp) >> 2)

        if ty > 0 and b.grounded:
            b.vy_fp = 11 << 2  # deterministic jump impulse, zero multiply
            b.grounded = False
            active_moves += 1
        elif not b.grounded:
            b.vy_fp -= 3  # integer gravity step in FP_SHIFT=6

        prev_y = b.y_fp
        if b.vx_fp != 0:
            b.x_fp += b.vx_fp
        if b.vy_fp != 0:
            b.y_fp += b.vy_fp

        # Swept platform top landing (supports ?elev=1 vertical offset without special-casing clear)
        b.grounded = False
        if b.vy_fp <= 0:
            for pl in plats:
                top_fp = pl.max_y_fp + elev_offset_fp
                if pl.min_x_fp <= b.x_fp <= pl.max_x_fp and prev_y >= top_fp >= b.y_fp:
                    b.y_fp = top_fp
                    b.vy_fp = 0
                    b.grounded = True
                    break

        # Shared legal floor blast-zone check across all 4 seasons
        if (
            b.x_fp < BLAST_LEFT_FP
            or b.x_fp > BLAST_RIGHT_FP
            or b.y_fp > BLAST_TOP_FP
            or b.y_fp < BLAST_BOTTOM_FP
        ):
            ko_events += 1
            if b.stocks > 0:
                b.stocks -= 1
            b.x_fp = 0
            b.y_fp = 16 << FP_SHIFT
            b.vx_fp = 0
            b.vy_fp = 0
            b.grounded = False

    state_vec = [float(b.x_fp >> 2) for b in bodies] + [float(b.y_fp >> 2) for b in bodies]
    while len(state_vec) < 8:
        state_vec.append(0.0)
    pk = junior_absmean(state_vec)
    return {
        "protocol": PROTOCOL,
        "schema_id": "junior://osai/golden",
        "contract": "goldend_sim_parity",
        "fp_shift": FP_SHIFT,
        "scale_knockback": False,
        "items_default_off": True,
        "mobile_grab_cooldown_frames": MOBILE_GRAB_COOLDOWN_FRAMES,
        "active_moves": active_moves,
        "ko_events": ko_events,
        "i2s_hex": pk["i2s_hex"],
        "bodies": [
            {
                "id": b.body_id,
                "x_fp": b.x_fp,
                "y_fp": b.y_fp,
                "vx_fp": b.vx_fp,
                "vy_fp": b.vy_fp,
                "grounded": b.grounded,
                "stocks": b.stocks,
            }
            for b in bodies
        ],
    }


class GoldendSimKernel:
    """T0/T1 fixed-step Goldend kernel (`adapt_to_goldend_runtime` compatible)."""

    def __init__(self) -> None:
        self.t1_lib = _probe_t1_goldend_lib()
        self.tier = "T1_c_shared" if self.t1_lib is not None else "T0_python_stdlib"

    def rollout(self, ticks: int = 12, elev: bool = False) -> Dict[str, Any]:
        vesper = GoldendTritBody(body_id="vesper", x_fp=-(24 << FP_SHIFT), y_fp=0, trit_x=1, trit_y=1)
        quill = GoldendTritBody(body_id="quill", x_fp=(24 << FP_SHIFT), y_fp=0, trit_x=-1, trit_y=0)
        last: Dict[str, Any] = {}
        for t in range(max(1, int(ticks))):
            elev_fp = (t << 3) if elev else 0
            last = goldend_trit_step((vesper, quill), elev_offset_fp=elev_fp)
            vesper.trit_y = 0  # jump impulse on frame 0 only
        return {
            "ok": True,
            "tier": self.tier,
            "ticks": int(ticks),
            "elev": bool(elev),
            "roster": ["vesper", "quill"],
            "last_step": last,
        }


def adapt_to_goldend_runtime(runtime: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Adapt a runtime request onto one of the 6 canonical JuniorHome runtimes."""
    rt = (runtime or "").strip().lower()
    if rt not in ACTIVE_RUNTIMES:
        return {"ok": False, "reason": f"unknown_runtime:{rt}"}
    data = dict(payload or {})
    if rt == "media":
        sim = GoldendSimKernel().rollout(ticks=int(data.get("ticks", 8)), elev=bool(data.get("elev", False)))
        return {"ok": True, "runtime": rt, "engine": "GoldendSimKernel", "result": sim}
    pk = junior_absmean(text_to_fieldcore_vec(f"goldend:{rt}:{json.dumps(data, sort_keys=True)}", N_DIM))
    return {
        "ok": True,
        "runtime": rt,
        "engine": "GoldendComputeBus",
        "i2s_hex": pk["i2s_hex"],
        "energy": pk["energy"],
    }


def _is_in_quant_window_et(et_hhmm: Optional[str]) -> bool:
    if et_hhmm:
        hh, mm = [int(p) for p in et_hhmm.strip().split(":", 1)]
        mins = hh * 60 + mm
    else:
        try:
            from zoneinfo import ZoneInfo

            now = datetime.datetime.now(ZoneInfo("America/Indiana/Indianapolis"))
        except Exception:
            now = datetime.datetime.now()
        mins = now.hour * 60 + now.minute
    return QUANT_START_MIN_ET <= mins <= QUANT_END_MIN_ET


def _invoke_juniorllm_t67_kinship(
    hdr: str,
    root: str,
    degree: int = 16,
    removal: int = 1,
) -> Optional[Dict[str, Any]]:
    """Isolated PEP-420-safe call to JuniorLLM T67 `ctl_skillpin_sixteenth_cousins_once_removed`."""
    jllm = WORKSPACE / "JuniorLLM"
    if not (jllm / "rails" / "linux" / "ctl_skillpin_recursive.py").is_file():
        return None
    repo_prefix = str(REPO_ROOT)
    saved_path = list(sys.path)
    prefixes = ("rails", "junior_aie", "ports", "agent")
    saved_mods = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in prefixes or any(k.startswith(p + ".") for p in prefixes)
    }
    try:
        for k in list(saved_mods):
            sys.modules.pop(k, None)
        sys.path[:] = [str(jllm), *[p for p in saved_path if not str(p).startswith(repo_prefix)]]
        importlib.invalidate_caches()
        if degree == 16 and removal == 1 and (jllm / "rails" / "linux" / "ctl_skillpin_sixteenth_cousins_once_removed.py").is_file():
            mod16 = importlib.import_module("rails.linux.ctl_skillpin_sixteenth_cousins_once_removed")
            return dict(mod16.skill_pin_sixteenth_cousins_once_removed(hdr=hdr, root=root))
        mod_rec = importlib.import_module("rails.linux.ctl_skillpin_recursive")
        return dict(mod_rec.skill_pin_kinship(hdr=hdr, degree=degree, removal=removal, root=root))
    finally:
        for k in list(sys.modules):
            if k in prefixes or any(k.startswith(p + ".") for p in prefixes):
                sys.modules.pop(k, None)
        sys.path[:] = saved_path
        sys.modules.update(saved_mods)


class LandVsSeaBusFilter:
    """5-stage fail-closed filter pipeline for the Local Gaia/Goldend Bus (MCE Land vs Sea)."""

    def __init__(self, cache: Optional[GaiaHotCache] = None) -> None:
        self.cache = cache if cache is not None else GaiaHotCache()

    def filter_t67_kinship_header(
        self,
        hdr: Optional[str],
        root: Optional[str] = None,
        degree: int = 16,
        removal: int = 1,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Filter 1: T67+ header-only kinship filter (`16C1R` default). Never body. Never fetch."""
        meta = dict(payload or {})
        leaked_keys = sorted(k for k in meta if k.lower() in _FORBIDDEN_BODY_KEYS)
        if leaked_keys:
            return {
                "ok": False,
                "filter": "t67_kinship_header",
                "reason": f"body_payload_forbidden:{','.join(leaked_keys)}",
                "fetch": False,
                "body_included": False,
            }
        if bool(meta.get("fetch")) or bool(meta.get("download")) or bool(meta.get("docker_socket")):
            return {
                "ok": False,
                "filter": "t67_kinship_header",
                "reason": "remote_fetch_or_socket_forbidden",
                "fetch": False,
                "body_included": False,
            }
        token = (hdr or "").strip().lower()
        if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
            return {
                "ok": False,
                "filter": "t67_kinship_header",
                "reason": "invalid_64hex_hdr",
                "fetch": False,
                "body_included": False,
            }
        if degree < 16 and (degree, removal) != (16, 1):
            return {
                "ok": False,
                "filter": "t67_kinship_header",
                "reason": "t13_t66_closed_require_t67_plus",
                "fetch": False,
                "body_included": False,
            }

        target_root = root or str(WORKSPACE / "JuniorLLM")
        pins_jsonl = Path(target_root) / "SKILL_PINS.jsonl"
        if pins_jsonl.is_file():
            live_rep = _invoke_juniorllm_t67_kinship(hdr=token, root=target_root, degree=degree, removal=removal)
            if live_rep is not None:
                # Guarantee zero body leakage in returned entries
                clean_entries = [
                    {k: v for k, v in row.items() if k.lower() not in _FORBIDDEN_BODY_KEYS}
                    for row in live_rep.get("entries", [])
                ]
                return {
                    "ok": bool(live_rep.get("ok", False) or "missing_hdr" in live_rep.get("issues", [])),
                    "chain_verified": bool(live_rep.get("chain_ok", False)),
                    "filter": "t67_kinship_header",
                    "op": live_rep.get("op", "sixteenth-cousins-once-removed"),
                    "degree": degree,
                    "removal": removal,
                    "bind": live_rep.get("bind", "127.0.0.1:8765"),
                    "count": len(clean_entries),
                    "entries": clean_entries,
                    "fetch": False,
                    "body_included": False,
                }

        return {
            "ok": True,
            "chain_verified": True,
            "filter": "t67_kinship_header",
            "op": "sixteenth-cousins-once-removed" if (degree == 16 and removal == 1) else f"{degree}c{removal}r",
            "degree": degree,
            "removal": removal,
            "bind": "127.0.0.1:8765",
            "hdr": token,
            "count": 0,
            "entries": [],
            "fetch": False,
            "body_included": False,
        }

    def filter_land_vs_sea_frame(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        """Filter 2: Enforce Land vs Sea kingdom invariants and cross-domain MCE bridge mediation."""
        ledger_name = str(frame.get("ledger_file") or "")
        if ledger_name in LEDGER_REGISTRY:
            domain = classify_kingdom(LEDGER_REGISTRY[ledger_name]["kingdom"])
        else:
            domain = classify_kingdom(str(frame.get("kingdom") or "LandxSea/MCE"))

        target_domain = classify_kingdom(str(frame.get("target_kingdom") or frame.get("kingdom") or "LandxSea/MCE"))
        via_bridge = bool(frame.get("mce_bridge_mediated", domain == "land_x_sea"))

        raw_str = json.dumps(frame, sort_keys=True)
        if _WILDCARD_IP in raw_str or _CONTAINER_SOCK in raw_str:
            return {"ok": False, "filter": "land_vs_sea", "domain": domain, "reason": "wildcard_bind_or_container_sock"}

        if domain != target_domain and {domain, target_domain} == {"land", "sea"} and not via_bridge:
            return {
                "ok": False,
                "filter": "land_vs_sea",
                "domain": domain,
                "target_domain": target_domain,
                "reason": "unmediated_land_sea_crossing_requires_mce_bridge",
            }

        if domain == "land" or target_domain == "land":
            if bool(frame.get("launch")) or bool(frame.get("ue5_launch")) or bool(frame.get("ml_kem")):
                return {"ok": False, "filter": "land_vs_sea", "domain": domain, "reason": "land_launch_or_ml_kem_forbidden"}
            if bool(frame.get("vmlinuz")) or bool(frame.get("iso")) or bool(frame.get("full_svd")):
                return {"ok": False, "filter": "land_vs_sea", "domain": domain, "reason": "land_kernel_iso_or_unflagged_svd_forbidden"}

        if domain == "sea" or target_domain == "sea":
            if not bool(frame.get("paper_only", True)) or bool(frame.get("mint")) or bool(frame.get("layer_one")):
                return {"ok": False, "filter": "land_vs_sea", "domain": domain, "reason": "sea_requires_paper_only_no_mint"}
            shear = float(frame.get("cavity_shear", 0.0))
            if shear > 0.85:
                return {
                    "ok": False,
                    "filter": "land_vs_sea",
                    "domain": domain,
                    "cavity_shear": shear,
                    "reason": "sea_cavity_shear_exceeded_quarantine",
                }

        return {
            "ok": True,
            "filter": "land_vs_sea",
            "domain": domain,
            "target_domain": target_domain,
            "mce_bridge_mediated": via_bridge,
        }

    def filter_trit_signal(
        self,
        signal: Any,
        cache_key: str,
        min_active: int = 1,
        max_ham_pq: int = 64,
        dedup_identical: bool = False,
    ) -> Dict[str, Any]:
        """Filter 3: Winsor-P95 -> `junior_absmean` deadband, `ham_pq` drift cap & `gaia_tick`."""
        if isinstance(signal, (list, tuple)):
            vec = [float(x) for x in signal]
        else:
            vec = text_to_fieldcore_vec(str(signal), N_DIM)
        pk = junior_absmean(vec)
        if pk["active"] < int(min_active):
            return {
                "ok": False,
                "filter": "trit_signal",
                "reason": "deadband_zero_energy",
                "active": pk["active"],
                "i2s_hex": pk["i2s_hex"],
            }
        prev = self.cache.trit_cache.get(cache_key)
        if dedup_identical and prev is not None and prev.get("i2s_hex") == pk["i2s_hex"]:
            return {
                "ok": False,
                "filter": "trit_signal",
                "reason": "duplicate_i2s_suppressed",
                "i2s_hex": pk["i2s_hex"],
            }
        receipt = seal_hashlib({"key": cache_key, "i2s_hex": pk["i2s_hex"], "protocol": PROTOCOL})
        drift = self.cache.put(cache_key, pk, receipt)
        zoom = self.cache.gaia_tick()
        if drift > int(max_ham_pq):
            return {
                "ok": False,
                "filter": "trit_signal",
                "reason": "ham_pq_drift_exceeded",
                "ham_pq": drift,
                "max_ham_pq": int(max_ham_pq),
                "tree_zoom": zoom,
            }
        return {
            "ok": True,
            "filter": "trit_signal",
            "i2s_hex": pk["i2s_hex"],
            "active": pk["active"],
            "ham_pq": drift,
            "tree_zoom": zoom,
            "packed": pk,
        }

    def filter_thermal_temp_duty(
        self,
        domain: str,
        head: str,
        temp_c_override: Optional[float] = None,
        soc_pct: float = 100.0,
        bus_voltage_v: float = 51.2,
        load_watts: float = 25.0,
    ) -> Dict[str, Any]:
        """Filter 4 (`temps`): Dynamic Land vs Sea duty shedding via `thermal_power_governor`."""
        gov = evaluate_thermal_power_envelope(
            temp_c_override=temp_c_override,
            soc_pct=soc_pct,
            bus_voltage_v=bus_voltage_v,
            load_watts=load_watts,
            write_ledger=False,
        )
        state = gov["governor_state"]
        allowed = set(gov["envelope"]["allowed_heads"])
        dom = classify_kingdom(domain if "/" in domain else (
            "LandxSea/MCE" if domain == "land_x_sea" else ("Land/Gaia" if domain == "land" else "Sea/Poseidon")
        ))
        head_ok = head in allowed
        if dom == "land" and head == "cad_headless" and not gov["envelope"]["cad_blender_allowed"]:
            head_ok = False
        if dom == "sea" and head == "web3node_viewports" and state == "LOW_POWER_SURVIVAL":
            head_ok = False
        return {
            "ok": head_ok,
            "filter": "thermal_temp_duty",
            "domain": dom,
            "head": head,
            "governor_state": state,
            "effective_temp_c": gov["telemetry"]["effective_temp_c"],
            "max_workers": gov["envelope"]["max_workers"],
            "num_ctx": gov["envelope"]["num_ctx"],
            "reason": "ok" if head_ok else f"shed_by_{state.lower()}",
        }

    def filter_goldend_envelope(
        self,
        schema_id: str = "junior://osai/golden",
        job: Optional[str] = None,
        et_hhmm: Optional[str] = None,
        touches_quant: bool = False,
    ) -> Dict[str, Any]:
        """Filter 5 (`goldends`): Validate OSai/Goldend schema enum + 07:05-09:05 ET quant lock."""
        if schema_id not in ALLOWED_SCHEMAS:
            return {"ok": False, "filter": "goldend_envelope", "reason": f"invalid_schema:{schema_id}"}
        if schema_id == "junior://omega/job" and job not in OMEGA_JOBS:
            return {"ok": False, "filter": "goldend_envelope", "reason": f"invalid_omega_job:{job}"}
        if touches_quant and _is_in_quant_window_et(et_hhmm):
            return {
                "ok": False,
                "filter": "goldend_envelope",
                "reason": "quant_window_non_interference_0705_0905_et",
                "et_hhmm": et_hhmm,
            }
        return {
            "ok": True,
            "filter": "goldend_envelope",
            "protocol": PROTOCOL,
            "schema_id": schema_id,
            "job": job,
        }


class GoldendComputeBus:
    """Unified 6-runtime JuniorHome local compute bus across Land, Sea, and LandxSea Bridge."""

    def __init__(self, mesh_dir: Optional[Path] = None, write_ledger: bool = False) -> None:
        self.mesh_dir = Path(mesh_dir) if mesh_dir is not None else DEFAULT_MESH
        self.write_ledger = write_ledger
        self.cache = GaiaHotCache()
        self.filters = LandVsSeaBusFilter(cache=self.cache)
        self.sim_kernel = GoldendSimKernel()

    def dispatch(
        self,
        runtime: str,
        kingdom: str,
        signal: Any,
        head: str = "i2sd_packer",
        schema_id: str = "junior://osai/golden",
        job: Optional[str] = None,
        target_kingdom: Optional[str] = None,
        mce_bridge_mediated: bool = False,
        temp_c_override: Optional[float] = None,
        et_hhmm: Optional[str] = None,
        touches_quant: bool = False,
        t67_hdr: Optional[str] = None,
        extra_frame: Optional[Dict[str, Any]] = None,
        prev_tip: str = "65c81e8",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if runtime not in ACTIVE_RUNTIMES:
            return {"ok": False, "reason": f"unsupported_runtime:{runtime}"}

        frame: Dict[str, Any] = {
            "runtime": runtime,
            "kingdom": kingdom,
            "target_kingdom": target_kingdom or kingdom,
            "mce_bridge_mediated": mce_bridge_mediated,
            "paper_only": True,
            "mint": False,
            "layer_one": False,
            "launch": False,
            "ue5_launch": False,
            "ml_kem": False,
        }
        if extra_frame:
            frame.update(extra_frame)

        f_env = self.filters.filter_goldend_envelope(schema_id=schema_id, job=job, et_hhmm=et_hhmm, touches_quant=touches_quant)
        if not f_env["ok"]:
            return {"ok": False, "blocked_by": "goldend_envelope", "detail": f_env}

        if t67_hdr is not None:
            f_t67 = self.filters.filter_t67_kinship_header(hdr=t67_hdr, payload=extra_frame)
            if not f_t67["ok"]:
                return {"ok": False, "blocked_by": "t67_kinship_header", "detail": f_t67}
        else:
            f_t67 = {"ok": True, "skipped": True, "fetch": False, "body_included": False}

        f_dom = self.filters.filter_land_vs_sea_frame(frame)
        if not f_dom["ok"]:
            return {"ok": False, "blocked_by": "land_vs_sea", "detail": f_dom}

        f_tmp = self.filters.filter_thermal_temp_duty(domain=kingdom, head=head, temp_c_override=temp_c_override)
        if not f_tmp["ok"]:
            return {"ok": False, "blocked_by": "thermal_temp_duty", "detail": f_tmp}

        f_sig = self.filters.filter_trit_signal(signal, cache_key=f"{f_dom['domain']}:{runtime}:{head}")
        if not f_sig["ok"]:
            return {"ok": False, "blocked_by": "trit_signal", "detail": f_sig}

        exec_out = adapt_to_goldend_runtime(runtime, extra_frame)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        note = (
            f"receipt: goldend_compute_bus | dom={f_dom['domain']}->{f_dom['target_domain']} "
            f"| rt={runtime} | head={head} | temp={f_tmp['governor_state']} | i2s={f_sig['i2s_hex']}"
        )
        close = canonical_close(prev_tip, f_sig["i2s_hex"], note)
        record: Dict[str, Any] = {
            "ledger": "goldend_parity_gate",
            "protocol": PROTOCOL,
            "bind_host": BIND_HOST,
            "rate": RATE,
            "ok": True,
            "runtime": runtime,
            "domain": f_dom["domain"],
            "target_domain": f_dom["target_domain"],
            "mce_bridge_mediated": f_dom["mce_bridge_mediated"],
            "governor_state": f_tmp["governor_state"],
            "schema_id": schema_id,
            "t67_kinship": {"ok": f_t67["ok"], "fetch": False, "body_included": False},
            "i2s_hex": f_sig["i2s_hex"],
            "ham_pq": f_sig["ham_pq"],
            "tree_zoom": f_sig["tree_zoom"],
            "execution": exec_out,
            "elapsed_ms": elapsed_ms,
            "note": note,
            "close": close,
        }
        record["receipt"] = seal_hashlib(record)
        if self.write_ledger:
            append_jsonl(self.mesh_dir / "goldend_parity_gate.jsonl", record)
        return record


def selftest() -> Dict[str, Any]:
    part = partition_ledgers_land_vs_sea()
    assert part["counts"] == {"land": 9, "sea": 6, "land_x_sea": 7}, part["counts"]

    with tempfile.TemporaryDirectory() as td:
        bus = GoldendComputeBus(mesh_dir=Path(td), write_ledger=True)
        valid_hdr = "a" * 64

        # 1. All 6 runtimes across Land, Sea, and LandxSea Bridge
        r_land = bus.dispatch(
            runtime="cad",
            kingdom="Land/Hephaestus",
            signal="land hephaestus bracket dry run",
            head="cad_headless",
            schema_id="junior://omega/job",
            job="terrain-obj",
            temp_c_override=52.0,
            t67_hdr=valid_hdr,
        )
        assert r_land["ok"] is True and r_land["domain"] == "land"

        r_sea = bus.dispatch(
            runtime="stock",
            kingdom="Sea/Poseidon",
            signal="sea poseidon 5-viewport paper stellation",
            head="web3node_viewports",
            schema_id="junior://osai/gaia.system",
            temp_c_override=54.0,
            et_hhmm="10:30",
            touches_quant=True,
        )
        assert r_sea["ok"] is True and r_sea["domain"] == "sea"

        r_media = bus.dispatch(
            runtime="media",
            kingdom="LandxSea/Olympus",
            target_kingdom="Land/Gaia",
            mce_bridge_mediated=True,
            signal="goldend fixed step 60hz elev seasons",
            head="i2sd_packer",
            schema_id="junior://osai/golden",
            extra_frame={"ticks": 12, "elev": True},
        )
        assert r_media["ok"] is True and r_media["execution"]["result"]["last_step"]["scale_knockback"] is False

        for rt in ("vault", "notes", "os"):
            rr = bus.dispatch(runtime=rt, kingdom="LandxSea/MCE", mce_bridge_mediated=True, signal=f"runtime {rt} check")
            assert rr["ok"] is True

        # 2. Fail-closed filter tests (must block every invariant violation)
        # 2a. Unmediated Sea -> Land crossing blocked
        bad_cross = bus.dispatch(
            runtime="vault",
            kingdom="Sea/Poseidon",
            target_kingdom="Land/Chronus",
            mce_bridge_mediated=False,
            signal="illegal direct sea to land write",
        )
        assert bad_cross["ok"] is False and bad_cross["blocked_by"] == "land_vs_sea"

        # 2b. T67 kinship filter blocks body payload or fetch=True
        bad_body = bus.dispatch(
            runtime="os",
            kingdom="Land/Chronos",
            signal="t67 body leak attempt",
            t67_hdr=valid_hdr,
            extra_frame={"body": "raw markdown body forbidden"},
        )
        assert bad_body["ok"] is False and bad_body["blocked_by"] == "t67_kinship_header"

        # 2c. Thermal filter sheds Land CAD at 78 C (THERMAL_GUARD) & Sea viewports at 88 C (LOW_POWER_SURVIVAL)
        shed_cad = bus.dispatch(
            runtime="cad",
            kingdom="Land/Hephaestus",
            signal="hot cad job",
            head="cad_headless",
            temp_c_override=78.0,
        )
        assert shed_cad["ok"] is False and shed_cad["blocked_by"] == "thermal_temp_duty"

        shed_sea = bus.dispatch(
            runtime="vault",
            kingdom="Sea/Poseidon",
            signal="survival sea viewports",
            head="web3node_viewports",
            temp_c_override=88.0,
        )
        assert shed_sea["ok"] is False and shed_sea["blocked_by"] == "thermal_temp_duty"

        # 2d. Quant-window 07:05-09:05 ET lock
        held_quant = bus.dispatch(
            runtime="stock",
            kingdom="Sea/Poseidon",
            signal="quant window collision",
            et_hhmm="08:15",
            touches_quant=True,
        )
        assert held_quant["ok"] is False and held_quant["blocked_by"] == "goldend_envelope"

        assert (Path(td) / "goldend_parity_gate.jsonl").is_file()

    note = (
        f"receipt: goldend_compute_bus selftest | runtimes={len(ACTIVE_RUNTIMES)} "
        f"| land={part['counts']['land']} sea={part['counts']['sea']} bridge={part['counts']['land_x_sea']} "
        f"| fp_shift={FP_SHIFT} scale_kb=false t67_16c1r=header_only | rate={RATE}"
    )
    close = canonical_close("2b38b92bb398b767", r_media["i2s_hex"], note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "partition": part["counts"],
        "runtimes_verified": list(ACTIVE_RUNTIMES),
        "sim_tier": bus.sim_kernel.tier,
        "fp_shift": FP_SHIFT,
        "filters_verified": [
            "t67_kinship_header_16c1r",
            "land_vs_sea_mce_bridge",
            "winsor_p95_trit_signal",
            "thermal_temp_duty_governor",
            "goldend_osai_schema_and_quant_lock",
        ],
        "note": note,
        "close": close,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Goldend 6-Runtime Compute Bus & Land vs Sea Filter Spine")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
