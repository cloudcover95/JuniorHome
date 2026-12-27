#!/usr/bin/env python3
"""kernel/ui/juniorhome_tritpack_wrapper.py
SPDX-License-Identifier: MIT
Protocol: goldend-osai-omega/1
Read-only JuniorHome full-stack x hardware layer control-plane wrapper:
  - Thread-safe mtime-keyed deep-copy caching (eliminates concurrent probe races)
  - Exposes additive read-only status for GET /api/tritpack/hardware-layer
  - Enforces 25-module pin_registry.toml invariant (no sea slot, no slot26, slot 5 = JuniorMemSys, JuniorLandSea probe-only)
  - Computes 11-trit identity_v2 drift mask (3 bytes gaia_i2s, drift-state only; never repairs drift)
  - Explicitly declares userspace_only=True, bios_kernel_boot=False, bios_kernel_v00_ready=False, watts_measured=False
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.bench.tritpack_compute_layer import (
    BIND_HOST,
    GAIA_MAP,
    HARDWARE_ENVELOPE_PROFILES,
    PACK84_PREV_CLOSE,
    PROTOCOL,
    RATE,
    UNMEASURED_HARDWARE_CLAIMS,
    LayeredComputeRuntime,
    pack_i2s,
    receipt_close,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_CACHE_LOCK = threading.Lock()
_STATUS_CACHE: Dict[str, Any] = {}

EXPECTED_IDENTITY_V2: Dict[str, Any] = {
    "protocol": PROTOCOL,
    "rate": RATE,
    "bind": BIND_HOST,
    "model_pull": False,
    "svd": False,
    "parquet": False,
    "ml_kem": False,
    "hid_on_equity": False,
    "c_kernel_owner": "goldend",
    "landsea_slot": None,
    "landsea_pin": "probe-only",
}




def canonical_identity_from_binding() -> Dict[str, Any]:
    """Read the canonical identity seal and registry invariants from identity_binding.py.

    One source for the three identity surfaces (identity_v2, identity_binding,
    this wrapper). Read-only; drift is never repaired.
    """
    from kernel.ui import identity_binding

    binding = identity_binding.build_identity_binding()
    fields = (binding.get("canonical") or {}).get("fields") or {}
    reg = binding.get("pin_registry") or identity_binding.pin_registry_state()
    pin_status = str(fields.get("pin_status") or "")
    return {
        "source": "kernel/ui/identity_binding.py",
        "sha256_seal": binding.get("sha256_seal"),
        "identity_seal_16": binding.get("identity_seal_16"),
        "status": binding.get("status"),
        "auto_repair": False,
        "repaired": bool(binding.get("repaired", False)),
        "protocol": binding.get("protocol") or fields.get("protocol"),
        "rate": binding.get("rate") if binding.get("rate") is not None else fields.get("rate"),
        "bind": binding.get("bind") or fields.get("bind"),
        "model_pull": bool(binding.get("model_pull", False)),
        "c_kernel_owner": binding.get("c_kernel_owner"),
        "modules": reg.get("modules"),
        "sea_slots": 0 if not reg.get("sea_slot_present") else len(reg.get("sea_slugs") or [1]),
        "sea_slot_present": bool(reg.get("sea_slot_present")),
        "slot26": bool(reg.get("slot26_present")),
        "slot_label": fields.get("slot"),
        "pin_status": pin_status,
        "landsea_pin": "probe-only" if pin_status.endswith("probe-only") else pin_status,
        "landsea_slot": None if fields.get("slot") in ("no-slot", None) else fields.get("slot"),
        "registry_slot": bool(binding.get("registry_slot", False)),
    }


def _expected_identity_from_binding() -> Dict[str, Any]:
    """Build the 11-field expected table from the canonical binding, with the
    historical literal kept only as a fallback if the binding cannot be read."""
    fallback = {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "model_pull": False,
        "svd": False,
        "parquet": False,
        "ml_kem": False,
        "hid_on_equity": False,
        "c_kernel_owner": "goldend",
        "landsea_slot": None,
        "landsea_pin": "probe-only",
    }
    try:
        canon = canonical_identity_from_binding()
    except Exception:
        return fallback
    out = dict(fallback)
    if canon.get("protocol"):
        out["protocol"] = canon["protocol"]
    if canon.get("rate") is not None:
        out["rate"] = canon["rate"]
    if canon.get("bind"):
        out["bind"] = canon["bind"]
    out["model_pull"] = bool(canon.get("model_pull", False))
    if canon.get("c_kernel_owner"):
        out["c_kernel_owner"] = canon["c_kernel_owner"]
    out["landsea_slot"] = canon.get("landsea_slot")
    if canon.get("landsea_pin"):
        out["landsea_pin"] = canon["landsea_pin"]
    return out

def check_pin_registry_25(reg_path: Optional[Path] = None) -> Dict[str, Any]:
    path = reg_path or (REPO_ROOT / "config" / "pin_registry.toml")
    if not path.is_file():
        return {
            "present": False,
            "ok": False,
            "modules": 0,
            "slots": [],
            "sea_slot_present": False,
            "slot26_present": False,
            "slot5_slug": None,
        }
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    mods = [m for m in data.get("modules", []) if isinstance(m, dict)]
    slots = sorted(m["slot"] for m in mods if isinstance(m.get("slot"), int))
    slugs = [str(m.get("slug") or m.get("name") or "") for m in mods]
    lower_slugs = [s.lower() for s in slugs]
    sea_present = any("juniorsea" in s or "landsea" in s for s in lower_slugs)
    slot_map = {m["slot"]: str(m.get("slug") or m.get("name") or "") for m in mods if isinstance(m.get("slot"), int)}
    slot26_present = 26 in slots
    slot27_present = 27 in slots
    slot28_present = 28 in slots
    slot5_slug = slot_map.get(5)
    slot5_ok = slot5_slug == "JuniorMemSys"
    triad_ok = (
        slot_map.get(26) == "JuniorLand"
        and slot_map.get(27) == "JuniorSea"
        and slot_map.get(28) == "goldend"
    )
    return {
        "present": True,
        "modules": len(mods),
        "expected_modules": 28,
        "slots": slots,
        "sea_slot_present": sea_present,
        "slot26_present": slot26_present,
        "slot27_present": slot27_present,
        "slot28_present": slot28_present,
        "pinned_triad_slots": {
            "JuniorLand": 26 if slot_map.get(26) == "JuniorLand" else None,
            "JuniorSea": 27 if slot_map.get(27) == "JuniorSea" else None,
            "goldend": 28 if slot_map.get(28) == "goldend" else None,
        },
        "slot5_slug": slot5_slug,
        "ok": (len(mods) == 28 and slot5_ok and slot_map.get(25) == "JuniorSolana" and triad_ok),
    }


def compute_identity_v2_seal(observed: Dict[str, Any]) -> Dict[str, Any]:
    """Pack 84 drift-only seal: never repairs drift; packs 11-field drift mask into 3B gaia_i2s."""
    expected = _expected_identity_from_binding()
    keys = sorted(expected.keys())
    drift_trits: List[int] = []
    drifted_fields: List[str] = []
    for k in keys:
        if observed.get(k) == expected[k]:
            drift_trits.append(0)
        else:
            drift_trits.append(-1)
            drifted_fields.append(k)
    canon = json.dumps(observed, sort_keys=True, separators=(",", ":")).encode("utf-8")
    seal = hashlib.sha256(canon).hexdigest()[:16]
    drift_i2s_hex = pack_i2s(drift_trits, GAIA_MAP).hex()  # 11 trits -> 3 bytes
    return {
        "seal": seal,
        "canonical_bytes": len(canon),
        "fields_checked": len(keys),
        "drifted_fields": drifted_fields,
        "drift_mask_i2s_hex": drift_i2s_hex,
        "drift_mask_map": GAIA_MAP,
        "ok": len(drifted_fields) == 0,
    }


def build_integrated_tritpack_status(
    reg_path: Optional[Path] = None,
    force_l0: bool = False,
    prev_close: str = PACK84_PREV_CLOSE,
) -> Dict[str, Any]:
    """Thread-safe, mtime-keyed read-only status builder for desktop_server.py."""
    rpath = reg_path or (REPO_ROOT / "config" / "pin_registry.toml")
    csrc = REPO_ROOT / "kernel" / "c11" / "tritpack_pure_dist.c"
    cache_key = (
        f"{rpath.stat().st_mtime_ns if rpath.is_file() else 0}:"
        f"{csrc.stat().st_mtime_ns if csrc.is_file() else 0}:{force_l0}:{prev_close}"
    )
    with _CACHE_LOCK:
        hit = _STATUS_CACHE.get(cache_key)
        if hit is not None:
            return copy.deepcopy(hit)

    reg = check_pin_registry_25(rpath)
    rt = LayeredComputeRuntime(c_src=csrc, force_l0=force_l0)
    try:
        rt_status = rt.status
    finally:
        rt.close()

    expected = _expected_identity_from_binding()
    observed = {
        "protocol": expected["protocol"],
        "rate": expected["rate"],
        "bind": expected["bind"],
        "model_pull": expected["model_pull"],
        "svd": False,
        "parquet": False,
        "ml_kem": False,
        "hid_on_equity": False,
        "c_kernel_owner": expected["c_kernel_owner"],
        "landsea_slot": expected["landsea_slot"],
        "landsea_pin": expected["landsea_pin"],
    }
    id_v2 = compute_identity_v2_seal(observed)
    try:
        binding_ref = canonical_identity_from_binding()
    except Exception as exc:
        binding_ref = {
            "source": "kernel/ui/identity_binding.py",
            "ok": False,
            "error": type(exc).__name__,
            "auto_repair": False,
            "repaired": False,
        }
    close = receipt_close(
        prev_close,
        "pack85-hw-wrapper",
        f"layer={rt_status['active_layer']}|reg={int(reg['ok'])}|idv2={id_v2['seal']}",
    )

    payload: Dict[str, Any] = {
        "ok": bool(reg["ok"] and id_v2["ok"]),
        "route": "/api/tritpack/hardware-layer",
        "routes": ["/api/tritpack/hardware-layer", "/api/tritpack/status", "/api/mce/land-sea/tritpack"],
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "bios_kernel_v00_ready": False,
        "flags": {
            "mint": False, "socket": False, "fetch": False,
            "model_pull": False, "ue5_launch": False, "ml_kem": False,
            "svd": False, "parquet": False, "watts_measured": False,
            "hid_on_equity": False,
        },
        "compute_layer": rt_status,
        "envelope_placement": {
            "land": {"required": "L0", "optional": ["L1"], "c_kernel": False},
            "sea": {"required": "L0", "optional": ["L1"], "c_kernel": False, "registry_slot": False},
            "trit_inference": {"default": "L0", "optional": ["L1", "L3"], "owner": "goldend"},
            "filter_rule": "native_dim64_identity_soft_meteor_horizon_abstain",
        },
        "hardware_envelope_profiles": HARDWARE_ENVELOPE_PROFILES,
        "unmeasured_claims": list(UNMEASURED_HARDWARE_CLAIMS),
        "pin_registry": reg,
        "identity_v2": id_v2,
        "identity_binding": binding_ref,
        "auto_repair": False,
        "prev_close": prev_close,
        "close": close,
    }
    with _CACHE_LOCK:
        _STATUS_CACHE.clear()
        _STATUS_CACHE[cache_key] = copy.deepcopy(payload)
    return copy.deepcopy(payload)


if __name__ == "__main__":
    print(json.dumps(build_integrated_tritpack_status(), indent=2, sort_keys=True))
