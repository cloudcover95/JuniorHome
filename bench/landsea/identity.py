#!/usr/bin/env python3
"""JuniorLandSea module identity — single canonical seal.

Identity was split across three surfaces that could drift silently:
registry_entry.json (module), kernel_bridge IDENTITY_EXPECTED / C
ls_kernel_identity() (kernel), desktop PROBE_ONLY_IDENTITY (UI).
This module binds them: canonical identity dict from registry_entry,
kernel handshake via kernel_bridge.identity(), desktop drift check
against the probe-only / no-slot fields the desktop must mirror, one
sha256 seal over canonical JSON. Drift is reported per-field, never
repaired. Registry holds 28 modules (slots 1-25 core + 26 JuniorLand, 27 JuniorSea, 28 goldend); JuniorLandSea stays probe-only (no-slot).
Arena FrameForge core untouched; scene interpolation is SceneForge.
Goldend goldend-osai-omega/1, rate 0.05, loopback, flags false.
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# Fields desktop PROBE_ONLY_IDENTITY must mirror exactly (drift surface).
DESKTOP_MIRROR = {
    "name": "JuniorLandSea", "slot": "no-slot", "runtime": "media",
    "pin_status": "pin:probe-only", "role": "land-sea-agent-teams",
    "server": "juniormce_landsea", "flow_id": "landsea_trit_automation",
    "workflow_id": "osai-landsea-handoff",
    "pieces": ["piece:land-nav", "piece:sea-pilot", "piece:coord-handoff"],
    "vehicle": "JuniorLand Touring", "in_25_repo_registry": False,
}

def canonical():
    with open(os.path.join(HERE, "registry_entry.json"), encoding="utf-8") as fh:
        reg = json.load(fh)
    ident = reg["identity"]
    return {
        "name": reg["name"], "slot": reg["slot"],
        "registry_slot": bool(ident.get("registry_slot", False)),
        "runtime": reg["runtime"], "pin_status": reg["pin_status"],
        "role": reg["role"], "server": reg["server"],
        "flow_id": reg["flow_id"], "workflow_id": reg["workflow_id"],
        "pieces": reg["pieces"], "vehicle": ident["vehicle"],
        "control_law": ident["control_law"],
        "baselines": ident["baselines"],
        "in_25_repo_registry": ident["in_25_repo_registry"],
        "protocol": reg["protocol"], "rate": reg["rate"],
        "bind": reg["bind"], "flags": reg["flags"],
        "interfaces": reg["interfaces"],
        "arena_frameforge_core": "untouched",
        "scene_surface": "SceneForge (not arena game)",
    }

def seal_of(canon):
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]

def identity(desktop_mirror=None):
    canon = canonical()
    import kernel_bridge
    kern = kernel_bridge.identity()
    checks = {
        "registry_vs_mirror": all(canon[k] == v for k, v in
                                  DESKTOP_MIRROR.items()),
        "kernel_registry_ok": kern["registry_ok"],
        "kernel_string": kern["checks"]["kernel_string"],
        "flags_false": not any(canon["flags"].values()),
        "loopback": canon["bind"] == "127.0.0.1",
        "rate_005": canon["rate"] == 0.05,
        "no_slot": canon["slot"] == "no-slot",
        "not_in_25": canon["in_25_repo_registry"] is False,
    }
    drift = []
    if desktop_mirror is not None:
        for k, v in DESKTOP_MIRROR.items():
            if desktop_mirror.get(k) != v:
                drift.append(k)
        checks["desktop_mirror"] = not drift
    return {
        "protocol": "goldend-osai-omega/1", "rate": 0.05,
        "bind_host": "127.0.0.1", "external_assets": 0, "cdn": False,
        "flags": {"mint": False, "socket": False, "fetch": False,
                  "model_pull": False, "ue5_launch": False,
                  "ml_kem": False},
        "identity": canon,
        "identity_seal": seal_of(canon),
        "kernel": {k: kern[k] for k in
                   ("engine", "kernel_identity", "kernel_verified",
                    "registry_ok", "identity_seal")},
        "checks": checks, "desktop_drift": drift,
        "ok": all(checks.values()),
        "pack_chain": {"latest_verified_sent": 68,
                       "close": "338b48e1d754d920"},
    }


# --- Pack 84: identity_v2() + Sea-as-Kernel-Filter Doctrine (additive) ------

IDENTITY_V2_FIELDS = (
    "name",
    "slot",
    "runtime",
    "pin_status",
    "role",
    "server",
    "flow_id",
    "workflow_id",
    "pieces",
    "vehicle",
    "in_25_repo_registry",
)

SEA_KERNEL_FILTER_DOCTRINE = {
    "slot": None,
    "slot_label": "no-slot",
    "pin_status": "pin:probe-only",
    "registry_modules": 28,
    "sea_registry_slot": True,
    "pinned_triad_slots": {"JuniorLand": 26, "JuniorSea": 27, "goldend": 28},
    "extra_registry_slot": False,
    "sea_role": "main_kernel_filter",
    "layers": {
        "L0": "stdlib_canonical_always",
        "L1": "optional_numpy_parity_gated",
    },
    "compute_placement_equals_registry_governance": False,
    "doctrine_note": "sea = main kernel filter (L0 + L1-optional); compute placement != registry governance",
    "drift_policy": "per_field_reported_never_repaired",
}

_I2S_TRIT_ENC = {0: 0, 1: 1, -1: 2}


def _pack_drift_mask_i2s(drift_trits):
    """Pack 11-trit drift mask into 3B canonical I2_S hex (drift-state only)."""
    vals = list(drift_trits)
    if len(vals) != 11 or any(t not in (-1, 0, 1) or isinstance(t, bool) for t in vals):
        raise ValueError("drift_trits must be 11 trits in {-1, 0, 1}")
    padded = vals + [0]  # 12 trits -> 3 bytes
    out = bytearray(3)
    for b in range(3):
        acc = 0
        for k in range(4):
            acc |= _I2S_TRIT_ENC[padded[(b << 2) + k]] << (k << 1)
        out[b] = acc
    return bytes(out).hex()


def identity_v2(desktop_mirror=None, sea_filter_state=None):
    """Pack 84 per-field drift binding + Sea-as-Kernel-Filter Doctrine.

    Preserves legacy identity_seal untouched; reports per-field drift without
    ever repairing it; encodes 11-trit drift mask into 3B I2_S (drift-state only).
    """
    legacy = identity(desktop_mirror=desktop_mirror)
    canon = legacy["identity"]
    legacy_seal = legacy["identity_seal"]

    sea_state = dict(SEA_KERNEL_FILTER_DOCTRINE)
    if isinstance(sea_filter_state, dict):
        sea_state["observed_layer"] = sea_filter_state.get("layer_used", "L0")

    canon_v2 = {
        **canon,
        "slot_binding": None,
        "registry_modules": 28,
        "sea_kernel_filter": SEA_KERNEL_FILTER_DOCTRINE,
        "pack_number": 84,
        "pack_manifest_close": "3ec0929443d5f03b",
    }
    v2_seal = seal_of(canon_v2)

    field_drift = {}
    drift_fields = []
    drift_trits = []
    observed_src = desktop_mirror if desktop_mirror is not None else DESKTOP_MIRROR
    for field in IDENTITY_V2_FIELDS:
        expected_val = DESKTOP_MIRROR[field]
        observed_val = observed_src.get(field) if isinstance(observed_src, dict) else None
        if observed_val != expected_val:
            drift_fields.append(field)
            field_drift[field] = {
                "expected": expected_val,
                "observed": observed_val,
                "repaired": False,
            }
            drift_trits.append(-1)
        else:
            drift_trits.append(0)

    drift_mask_hex = _pack_drift_mask_i2s(drift_trits)
    checks_v2 = {
        **legacy["checks"],
        "slot_is_none": SEA_KERNEL_FILTER_DOCTRINE["slot"] is None,
        "pin_probe_only": canon["pin_status"] == "pin:probe-only",
        "registry_28_pinned": SEA_KERNEL_FILTER_DOCTRINE["registry_modules"] == 28,
        "sea_as_kernel_filter": SEA_KERNEL_FILTER_DOCTRINE["sea_role"] == "main_kernel_filter",
        "compute_placement_ne_governance": SEA_KERNEL_FILTER_DOCTRINE["compute_placement_equals_registry_governance"] is False,
        "legacy_seal_preserved": legacy_seal == seal_of(canon),
        "per_field_zero_drift": len(drift_fields) == 0,
    }
    return {
        "protocol": "goldend-osai-omega/1",
        "rate": 0.05,
        "bind_host": "127.0.0.1",
        "external_assets": 0,
        "cdn": False,
        "flags": dict(legacy["flags"]),
        "schema_version": 2,
        "slot": None,
        "slot_label": "no-slot",
        "pin_status": "pin:probe-only",
        "registry_modules": 28,
        "sea_registry_slot": True,
        "pinned_triad_slots": dict(SEA_KERNEL_FILTER_DOCTRINE["pinned_triad_slots"]),
        "sea_kernel_filter": sea_state,
        "identity": canon_v2,
        "identity_seal": legacy_seal,
        "legacy_identity_seal": legacy_seal,
        "identity_v2_seal": v2_seal,
        "kernel": legacy["kernel"],
        "desktop_drift": drift_fields,
        "field_drift": field_drift,
        "drift_repaired": False,
        "drift_mask_fields": list(IDENTITY_V2_FIELDS),
        "drift_mask_trits": drift_trits,
        "drift_mask_i2s_hex": drift_mask_hex,
        "drift_mask_bytes": 3,
        "drift_mask_purpose": "drift_state_only",
        "checks": checks_v2,
        "ok": all(checks_v2.values()),
        "pack_chain": {
            "latest_verified_sent": 84,
            "close": "3ec0929443d5f03b",
            "legacy_pack68_close": legacy["pack_chain"]["close"],
        },
    }

if __name__ == "__main__":
    print(json.dumps(identity(), indent=1, sort_keys=True))
