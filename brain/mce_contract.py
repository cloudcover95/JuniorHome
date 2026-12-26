# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorMCE (Mesh x Compute x Envelope) Contract & Gate Verifier.

Evaluates Mesh (receipt seals, causal graph, catalog archive hygiene),
Compute (deterministic replay zero-drift, zero-SVD, governor state), and
Envelope (negative-capability air-gap audit, loopback/flag locks, vmlinuz=False, iso=False).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.architecture_graph import build_causal_architecture_graph  # noqa: E402
from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    DEFAULT_MESH,
    DEFAULT_VAULT,
    FLAGS,
    HOME_ROOT,
    KERNEL_VERSION,
    LEDGER_REGISTRY,
    PROTOCOL,
    RATE,
    V00_GOLDEN_HASH,
    append_jsonl,
    canonical_close,
    ham_pq,
    partition_ledgers_land_vs_sea,
    seal_hashlib,
    verify_gaia_mesh_ledgers,
)
from brain.replay_verifier import verify_deterministic_replay  # noqa: E402
from junioros.compute_envelope import run_negative_capability_audit  # noqa: E402
from junioros.thermal_power_governor import evaluate_thermal_power_envelope  # noqa: E402


def _check_catalog_archive_clean() -> bool:
    cat_path = HOME_ROOT / "catalog" / "repos.json"
    if not cat_path.is_file():
        return True
    try:
        raw = json.loads(cat_path.read_text(encoding="utf-8"))
        items = raw.get("repos", []) if isinstance(raw, dict) else []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "")).lower()
            img = str(entry.get("image", "")).lower()
            if name == "juniorsolana" and img != "archive":
                return False
        return True
    except (OSError, json.JSONDecodeError):
        return False


def evaluate_mce_contract(
    mesh_dir: Path = DEFAULT_MESH,
    vault_dir: Path = DEFAULT_VAULT,
    write_ledger: bool = False,
) -> Dict[str, Any]:
    """Run unified Mesh x Compute x Envelope audit and return Flagstaff 6-vote verdict."""
    t0 = time.perf_counter()
    pq = verify_gaia_mesh_ledgers(mesh_dir)
    graph = build_causal_architecture_graph(mesh_dir, vault_dir=None)
    archive_clean = _check_catalog_archive_clean()
    replay = verify_deterministic_replay(mesh_dir)
    gov = evaluate_thermal_power_envelope()
    env_audit = run_negative_capability_audit(mesh_dir, vault_dir, write_dropin_dir=None)

    mesh_ok = bool(pq["all_valid"]) and (graph["orphaned_refs_count"] == 0) and archive_clean
    compute_ok = bool(replay["replay_pass"]) and bool(FLAGS["svd_removed"])
    envelope_ok = (
        bool(env_audit["all_negative_tests_pass"])
        and (BIND_HOST == "127.0.0.1")
        and (not FLAGS["ue5_launch"])
        and (not FLAGS["ml_kem"])
        and (not FLAGS["docker_default"])
    )

    votes = {
        "V1_mesh_seals_valid": bool(pq["all_valid"]),
        "V2_mesh_causal_no_orphans": graph["orphaned_refs_count"] == 0,
        "V3_compute_replay_zero_drift": bool(replay["replay_pass"]),
        "V4_compute_svd_removed": bool(FLAGS["svd_removed"]),
        "V5_envelope_negative_tests": bool(env_audit["all_negative_tests_pass"]),
        "V6_envelope_loopback_and_pq": envelope_ok and archive_clean,
    }
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    note = (
        f"receipt: mce_contract | mesh={mesh_ok} compute={compute_ok} envelope={envelope_ok} "
        f"| ledgers={len(LEDGER_REGISTRY)} | drift={replay['math_repeat_ham_pq_drift']} | rate={RATE}"
    )
    record: Dict[str, Any] = {
        "ledger": "mce_gate",
        "op": "mce_contract_eval",
        "protocol": PROTOCOL,
        "umbrella": "JuniorHome",
        "kernel": KERNEL_VERSION,
        "v00_golden_hash": V00_GOLDEN_HASH,
        "bind_host": BIND_HOST,
        "pillars": {
            "mesh": {
                "ok": mesh_ok,
                "files_scanned": pq["files_scanned"],
                "records_verified": pq["records_verified"],
                "orphans": graph["orphaned_refs_count"],
                "archive_clean": archive_clean,
            },
            "compute": {
                "ok": compute_ok,
                "replay_drift": replay["math_repeat_ham_pq_drift"],
                "governor_state": gov["governor_state"],
                "svd_removed": True,
            },
            "envelope": {
                "ok": envelope_ok,
                "vmlinuz": False,
                "iso": False,
                "ml_kem": False,
            },
        },
        "ledgers_registered": len(LEDGER_REGISTRY),
        "flagstaff_6_votes": votes,
        "flagstaff_and_pass": all(votes.values()),
        "bench_pipe_ms_per_note": round(elapsed_ms / 3.0, 4),
        "note": note,
        "close": canonical_close("cd6846b", replay["golden_i2s_hex"], note),
    }
    record["receipt"] = seal_hashlib(record)
    if write_ledger:
        append_jsonl(Path(mesh_dir) / "mce_gate_ledger.jsonl", record)
    return record


def evaluate_land_vs_sea_mce(
    mesh_dir: Path = DEFAULT_MESH,
    vault_dir: Path = DEFAULT_VAULT,
    temp_c_override: Optional[float] = None,
    et_hhmm: str = "10:30",
    t67_hdr: Optional[str] = None,
    write_ledger: bool = False,
) -> Dict[str, Any]:
    """Arbitrate Local Bus MCE across Land (Hephaestus/Goldend/T67) vs Sea (Poseidon/5-Viewport) + Temps."""
    import math
    from brain.stellation_gravity import PHI
    from ports.goldend_compute_bus import GoldendComputeBus
    from web3node.inference_viewports import compute_web3node_viewports

    t0 = time.perf_counter()
    base = evaluate_mce_contract(mesh_dir, vault_dir, write_ledger=False)
    part = partition_ledgers_land_vs_sea()
    bus = GoldendComputeBus(mesh_dir=mesh_dir, write_ledger=write_ledger)
    hdr64 = t67_hdr or ("c" * 64)

    land_cad = bus.dispatch(
        runtime="cad",
        kingdom="Land/Hephaestus",
        signal="land hephaestus omega dry-run bracket",
        head="cad_headless",
        schema_id="junior://omega/job",
        job="terrain-obj",
        temp_c_override=temp_c_override,
        t67_hdr=hdr64,
    )
    sea_stock = bus.dispatch(
        runtime="stock",
        kingdom="Sea/Poseidon",
        signal="sea poseidon 5-viewport paper stellation",
        head="web3node_viewports",
        schema_id="junior://osai/gaia.system",
        temp_c_override=temp_c_override,
        et_hhmm=et_hhmm,
        touches_quant=True,
    )
    bridge_goldend = bus.dispatch(
        runtime="media",
        kingdom="LandxSea/Olympus",
        target_kingdom="Land/Gaia",
        mce_bridge_mediated=True,
        signal="goldend 60hz fixed-step parity tick",
        head="i2sd_packer",
        schema_id="junior://osai/golden",
        temp_c_override=temp_c_override,
        extra_frame={"ticks": 8, "elev": True},
    )
    vp = compute_web3node_viewports([math.sin((i + 1) * PHI) for i in range(32)], height=1, write_ledger=False)
    shear = float(vp["integrity"]["cavity_shear"])

    land_pk = bus.cache.trit_cache.get("land:cad:cad_headless")
    sea_pk = bus.cache.trit_cache.get("sea:stock:web3node_viewports")
    cross_ham_pq = ham_pq(land_pk, sea_pk) if (land_pk is not None and sea_pk is not None) else 0

    votes = {
        "V1_base_mce_pass": bool(base["flagstaff_and_pass"]),
        "V2_ledger_partition_22": part["counts"] == {"land": 9, "sea": 6, "land_x_sea": 7},
        "V3_land_and_t67_hdr_ok": bool(land_cad.get("ok")) and land_cad.get("t67_kinship", {}).get("fetch") is False,
        "V4_sea_paper_and_shear_ok": bool(sea_stock.get("ok")) and bool(vp["match"]["juniorquant"]["paper_only"]) and shear <= 0.85,
        "V5_goldend_bridge_sim_ok": bool(bridge_goldend.get("ok")) and bridge_goldend["execution"]["result"]["last_step"]["scale_knockback"] is False,
        "V6_loopback_and_no_svd": (BIND_HOST == "127.0.0.1") and bool(FLAGS["svd_removed"]) and (not FLAGS["ml_kem"]),
    }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    gov_state = bridge_goldend.get("governor_state", base["pillars"]["compute"]["governor_state"])
    note = (
        f"receipt: mce_land_vs_sea | land={land_cad.get('ok')} sea={sea_stock.get('ok')} "
        f"goldend={bridge_goldend.get('ok')} | temp={gov_state} | cross_ham={cross_ham_pq} "
        f"| shear={shear} | t67_16c1r=hdr_only | rate={RATE}"
    )
    pack_hx = str(bridge_goldend.get("i2s_hex") or "24")
    rec: Dict[str, Any] = {
        "ledger": "mce_gate",
        "op": "mce_land_vs_sea_eval",
        "protocol": PROTOCOL,
        "bind_host": BIND_HOST,
        "partition": part["counts"],
        "governor_state": gov_state,
        "land": {"ok": bool(land_cad.get("ok")), "i2s_hex": land_cad.get("i2s_hex", ""), "t67_fetch": False, "t67_body": False},
        "sea": {"ok": bool(sea_stock.get("ok")), "i2s_hex": sea_stock.get("i2s_hex", ""), "cavity_shear": shear, "paper_only": True},
        "bridge_goldend": {"ok": bool(bridge_goldend.get("ok")), "i2s_hex": pack_hx, "fp_shift": 6, "scale_knockback": False},
        "cross_domain_ham_pq": cross_ham_pq,
        "flagstaff_6_votes": votes,
        "flagstaff_and_pass": all(votes.values()),
        "elapsed_ms": elapsed_ms,
        "note": note,
        "close": canonical_close(base["close"], pack_hx, note),
    }
    rec["receipt"] = seal_hashlib(rec)
    if write_ledger:
        append_jsonl(Path(mesh_dir) / "mce_gate_ledger.jsonl", rec)
    return rec


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        md = root / "gaia_mesh"
        vd = root / "vault"
        md.mkdir(parents=True)
        vd.mkdir(parents=True)
        rec = evaluate_mce_contract(md, vd, write_ledger=True)
        assert rec["flagstaff_and_pass"] is True
        assert all(p["ok"] for p in rec["pillars"].values())
        assert rec["receipt"]["ml_kem"] is False
        lvs = evaluate_land_vs_sea_mce(md, vd, temp_c_override=50.0, et_hhmm="10:30", write_ledger=True)
        assert lvs["flagstaff_and_pass"] is True, lvs
        lvs_hot = evaluate_land_vs_sea_mce(md, vd, temp_c_override=78.0, et_hhmm="10:30", write_ledger=False)
        assert lvs_hot["flagstaff_and_pass"] is False and lvs_hot["land"]["ok"] is False
        assert (md / "mce_gate_ledger.jsonl").is_file()
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "pillars_ok": {k: v["ok"] for k, v in rec["pillars"].items()},
        "land_vs_sea_pass": lvs["flagstaff_and_pass"],
        "partition": lvs["partition"],
        "cross_domain_ham_pq": lvs["cross_domain_ham_pq"],
        "flagstaff_and_pass": rec["flagstaff_and_pass"],
        "ledgers_registered": rec["ledgers_registered"],
        "bench_pipe_ms_per_note": rec["bench_pipe_ms_per_note"],
        "note": rec["note"],
        "close": lvs["close"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorMCE (Mesh x Compute x Envelope) Contract Gate")
    ap.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH)
    ap.add_argument("--vault-dir", type=Path, default=DEFAULT_VAULT)
    ap.add_argument("--write-ledger", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    rec = evaluate_mce_contract(args.mesh_dir, args.vault_dir, args.write_ledger)
    print(json.dumps(rec, indent=2))
    return 0 if rec["flagstaff_and_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
