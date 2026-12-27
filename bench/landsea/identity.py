#!/usr/bin/env python3
"""JuniorLandSea module identity — single canonical seal.

Identity was split across three surfaces that could drift silently:
registry_entry.json (module), kernel_bridge IDENTITY_EXPECTED / C
ls_kernel_identity() (kernel), desktop PROBE_ONLY_IDENTITY (UI).
This module binds them: canonical identity dict from registry_entry,
kernel handshake via kernel_bridge.identity(), desktop drift check
against the probe-only / no-slot fields the desktop must mirror, one
sha256 seal over canonical JSON. Drift is reported per-field, never
repaired. Registry stays 25 modules (slots 1-25) with no sea slot.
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

if __name__ == "__main__":
    print(json.dumps(identity(), indent=1, sort_keys=True))
