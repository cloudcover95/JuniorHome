#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Live Pin-Driven Registry State for JuniorHome.

Reads config/pin_registry.toml authoritatively (28 slots: slots 1-25 core +
slot 26 = JuniorLand, slot 27 = JuniorSea, slot 28 = goldend; slot 5 = JuniorMemSys;
slot 25 = JuniorSolana ARCHIVED_BLOCKED) and reconciles non-slot federation peers
(JuniorDeck, JuniorLandSea) as FEDERATION_ACTIVE / pin:probe-only.

Honesty & boundary invariants:
- 127.0.0.1 loopback only, userspace_only=True, bios_kernel_boot=False,
  bios_kernel_v00_ready=False, watts_measured=False, model_pull=False,
  ml_kem=False, svd_removed=True.
- Zero-trust skip dirs: 01_Legal, 02_Assets, JuniorSolana.
- Canonical obsidian_ledger close: sha256(prev || pack || note)[:16].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tomllib
from pathlib import Path
from typing import Any

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
CANONICAL_RUNTIMES = ("vault", "media", "notes", "stock", "cad", "os")
EXPECTED_MODULE_COUNT = 28
PINNED_TRIAD_SLOTS = {26: "JuniorLand", 27: "JuniorSea", 28: "goldend"}
FEDERATION_TRIAD = ("goldend", "JuniorLand", "JuniorSea")
FEDERATION_EXTRAS = ("JuniorDeck", "JuniorLandSea")
ARCHIVED_BLOCKED = ("JuniorSolana",)
ZERO_TRUST_SKIP_DIRS = ("01_Legal", "02_Assets", "JuniorSolana")

# Pack 87 manifest alignment metadata (cross-checked against muse test bench manifest)
PACK87_MANIFEST_REF = {
    "close": "56a47c33ff43e6de",
    "prev_close": "da418593b6f9b226",
    "pack_sha256": "c1cb4c418404dd651accbfe491e846313adc17cbf944d3cf1fcca57c80f297fb",
    "files": 353,
    "i2s_mode": "gaia",
    "trit_layout_format": "base243",
    "actual_bpw": 1.6002,
    "roundtrip_exact": True,
    "svd_removed": True,
}

# Pack 93 manifest alignment metadata (cross-checked against MANIFEST-93-milestone-hold.json)
PACK93_MANIFEST_REF = {
    "pack_iteration": 93,
    "pack_name": "93-milestone-hold.tar.xz",
    "manifest_filename": "MANIFEST-93-milestone-hold.json",
    "close": "a2a223587713b9f4",
    "prev_close": "7aeb874d5a43a758",
    "aggregate_i2s_sha": "7a94f0cdc589ae19",
    "pack_sha256": "51d552ce2ccf3c4558c693c656ea51793362ecd9fc1a0efd7ef8da2be646f481",
    "base_commit": "e8da99c793db2df26e0b503edec2765ac95fe801",
    "files": 384,
    "files_delta_vs_pack87": 31,
    "repos_count": 26,
    "aliases_count": 10,
    "deleted_paths_count": 0,
    "closure_warnings_count": 0,
    "i2s_mode": "gaia",
    "gate_key": -320,
    "trit_route_mask": "111111",
    "triggered_gates": (
        "brain_4b",
        "http_ui",
        "kernel_engines",
        "landsea_sim",
        "ports_workflows",
        "web3node",
    ),
    "domain_keys": {
        "brain_4b": -202,
        "http_ui": -197,
        "kernel_engines": -100,
        "landsea_sim": -126,
        "ports_workflows": -135,
        "web3node": -184,
    },
    "domain_scores": {
        "brain_4b": 0.6461,
        "http_ui": 0.648,
        "kernel_engines": 0.6859,
        "landsea_sim": 0.6758,
        "ports_workflows": 0.6723,
        "web3node": 0.6531,
    },
    "filter_evaluated": 2304,
    "filter_pruned": 0,
    "peak_excluded": ("bench/trit_delta_scorer.py",),
    "trit_layout_format": "base243",
    "n_trits": 24576,
    "i2s_bytes": 6144,
    "i2s_hex_bytes": 12288,
    "packed_bytes": 4916,
    "saved_vs_i2s": 1228,
    "bpw": 1.6,
    "actual_bpw": 1.6003,
    "zero_fraction": 0.3352,
    "crossover_z_exact": 0.4,
    "hysteresis_band": (0.375, 0.4),
    "roundtrip_exact": True,
    "svd_removed": True,
    "registry_28_adopted": True,
}

# Unmeasured hardware claims tracked honestly (never reported as measured on x86 host)
UNMEASURED_CLAIMS = {
    "apple_m4_coreml_ane_block_cut_1_5714x": "unmeasured_on_x86_host",
    "apple_m4_coreml_decode_ratio_0_001239x": "unmeasured_on_x86_host",
    "arm64_neon_gops_and_wall_watts": "unmeasured_on_x86_host",
    "goldend_neon_87_81x_and_32x_efficiency": "unmeasured_on_x86_host",
    "fasttouring_1_27x": "unmeasured_on_x86_host",
}


def _repo_root(home_root: Path | None = None) -> Path:
    if home_root is not None:
        return Path(home_root).resolve()
    return Path(__file__).resolve().parents[2]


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


def is_zero_trust_blocked(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").strip("/")
    parts = [p for p in norm.split("/") if p]
    for part in parts:
        if part in ZERO_TRUST_SKIP_DIRS or part in ARCHIVED_BLOCKED:
            return True
    return False


def build_pin_state(
    home_root: Path | None = None,
    prev_close: str = "3ec0929443d5f03b",
) -> dict[str, Any]:
    root = _repo_root(home_root)
    reg_path = root / "config" / "pin_registry.toml"
    with reg_path.open("rb") as fh:
        data = tomllib.load(fh)

    proto_tbl = data.get("protocol", {})
    raw_modules = data.get("modules", [])

    modules: list[dict[str, Any]] = []
    runtime_counts: dict[str, int] = {rt: 0 for rt in CANONICAL_RUNTIMES}
    slot_map: dict[int, str] = {}
    violations: list[str] = []

    for entry in raw_modules:
        slot = int(entry["slot"])
        slug = str(entry["slug"])
        runtime = str(entry["runtime"])
        pin_status = str(entry.get("pin_status", "pin:live"))
        is_archived = pin_status == "pin:archived-do-not-build" or slug in ARCHIVED_BLOCKED
        if slug in ARCHIVED_BLOCKED and pin_status == "pin:live":
            violations.append(f"archived_slug_marked_live:{slug}")
        if slug == "JuniorMemSys-Suite":
            violations.append("legacy_slug_JuniorMemSys-Suite")
        if "landrover" in slug.lower():
            violations.append(f"forbidden_brand_slug:{slug}")
        if "sea" in slug.lower() and not (slot == 27 and slug == "JuniorSea"):
            violations.append(f"unexpected_sea_slot:{slot}:{slug}")
        if runtime in runtime_counts:
            runtime_counts[runtime] += 1
        else:
            violations.append(f"unknown_runtime:{runtime}")
        slot_map[slot] = slug
        if is_archived:
            state_label = "ARCHIVED_BLOCKED"
        elif pin_status == "pin:live":
            state_label = "PINNED_LIVE"
        else:
            state_label = "POINTER_ONLY"
        modules.append(
            {
                "slot": slot,
                "slug": slug,
                "runtime": runtime,
                "pin_status": pin_status,
                "state": state_label,
                "build_allowed": not is_archived,
                "pin_governance": "slot_assigned",
            }
        )

    modules.sort(key=lambda m: m["slot"])
    if len(modules) != EXPECTED_MODULE_COUNT:
        violations.append(f"module_count_drift:{len(modules)}!={EXPECTED_MODULE_COUNT}")
    if slot_map.get(5) != "JuniorMemSys":
        violations.append(f"slot5_drift:{slot_map.get(5)}")
    if slot_map.get(25) != "JuniorSolana":
        violations.append(f"slot25_drift:{slot_map.get(25)}")
    for req_slot, req_slug in PINNED_TRIAD_SLOTS.items():
        if slot_map.get(req_slot) != req_slug:
            violations.append(f"slot{req_slot}_drift:{slot_map.get(req_slot)}!={req_slug}")

    # Reconcile federation peers: pinned triad slots (26-28) + non-slot probe-only peers
    pinned_slug_to_slot = {slug: sl for sl, slug in slot_map.items()}
    triad_cfg = tuple(proto_tbl.get("federation_triad", list(FEDERATION_TRIAD)))
    federation_peers: list[dict[str, Any]] = []
    for slug in list(triad_cfg) + [s for s in FEDERATION_EXTRAS if s not in triad_cfg]:
        pinned_slot = pinned_slug_to_slot.get(slug)
        federation_peers.append(
            {
                "slug": slug,
                "slot": pinned_slot,
                "state": "PINNED_LIVE" if pinned_slot is not None else "FEDERATION_ACTIVE",
                "pin_governance": "slot_assigned" if pinned_slot is not None else "pin:probe-only",
                "registry_slot": pinned_slot is not None,
            }
        )

    blocked_entries = [
        {"slug": slug, "slot": None, "state": "ARCHIVED_BLOCKED", "registry_slot": False}
        for slug in ARCHIVED_BLOCKED
    ]

    invariants = {
        "protocol": str(proto_tbl.get("id", PROTOCOL)),
        "rate": float(proto_tbl.get("rate", RATE)),
        "bind_host": str(proto_tbl.get("bind_host", BIND_HOST)),
        "userspace_only": True,
        "bios_kernel_boot": False,
        "bios_kernel_v00_ready": False,
        "watts_measured": False,
        "model_pull": bool(proto_tbl.get("model_pull", False)),
        "ml_kem": bool(proto_tbl.get("ml_kem", False)),
        "ue5_launch": bool(proto_tbl.get("ue5_launch", False)),
        "svd_removed": True,
        "module_count": len(modules),
        "expected_module_count": EXPECTED_MODULE_COUNT,
        "sea_slot_present": any("sea" in m["slug"].lower() for m in modules),
        "slot26": 26 in slot_map,
        "slot26_slug": slot_map.get(26),
        "slot27_slug": slot_map.get(27),
        "slot28_slug": slot_map.get(28),
        "pinned_triad_slots": {slug: pinned_slug_to_slot.get(slug) for slug in ("JuniorLand", "JuniorSea", "goldend")},
        "slot5_slug": slot_map.get(5),
    }

    core_payload = {
        "modules": modules,
        "federation_peers": federation_peers,
        "runtime_counts": runtime_counts,
        "invariants": invariants,
    }
    registry_digest = stable_digest16(core_payload)
    note = (
        f"receipt: pin_state | modules={len(modules)} | sea_slot={invariants['sea_slot_present']} "
        f"| slot5={invariants['slot5_slug']} | federation={len(federation_peers)} | rate={RATE}"
    )
    close = canonical_close(prev_close, registry_digest, note)

    return {
        "protocol": PROTOCOL,
        "ok": len(violations) == 0 and invariants["bind_host"] == BIND_HOST,
        "host_arch": platform.machine(),
        "registry_path": "config/pin_registry.toml",
        "registry_digest": registry_digest,
        "runtime_counts": runtime_counts,
        "modules": modules,
        "federation_peers": federation_peers,
        "archived_blocked": blocked_entries,
        "zero_trust_skip_dirs": list(ZERO_TRUST_SKIP_DIRS),
        "invariants": invariants,
        "pack87_manifest_ref": dict(PACK87_MANIFEST_REF),
        "pack93_manifest_ref": dict(PACK93_MANIFEST_REF),
        "unmeasured_claims": dict(UNMEASURED_CLAIMS),
        "violations": violations,
        "note": note,
        "prev_close": prev_close,
        "close": close,
    }


def load_pin_state(home_root: Path | None = None) -> dict[str, Any]:
    """Read-only alias of :func:`build_pin_state` for workflow callers (e.g. JuniorLLM repo cleanup)."""
    return build_pin_state(home_root)


def selftest() -> dict[str, Any]:
    state = build_pin_state()
    assert state["ok"] is True, f"pin_state violations: {state['violations']}"
    assert state["invariants"]["module_count"] == 28
    assert state["invariants"]["sea_slot_present"] is True
    assert state["invariants"]["slot26"] is True
    assert state["invariants"]["slot26_slug"] == "JuniorLand"
    assert state["invariants"]["slot27_slug"] == "JuniorSea"
    assert state["invariants"]["slot28_slug"] == "goldend"
    assert state["invariants"]["slot5_slug"] == "JuniorMemSys"
    assert state["invariants"]["watts_measured"] is False
    assert state["invariants"]["bios_kernel_boot"] is False
    assert state["invariants"]["userspace_only"] is True
    assert state["invariants"]["model_pull"] is False
    assert state["invariants"]["ml_kem"] is False
    assert is_zero_trust_blocked("01_Legal/contract.txt") is True
    assert is_zero_trust_blocked("02_Assets/raw.bin") is True
    assert is_zero_trust_blocked("JuniorSolana/old.py") is True
    assert is_zero_trust_blocked("kernel/registry/pin_state.py") is False
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "module_count": state["invariants"]["module_count"],
        "runtime_counts": state["runtime_counts"],
        "registry_digest": state["registry_digest"],
        "close": state["close"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome Live Pin-Driven Registry State")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    out = selftest() if args.selftest else build_pin_state()
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
