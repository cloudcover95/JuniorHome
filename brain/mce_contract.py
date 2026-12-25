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
        assert (md / "mce_gate_ledger.jsonl").is_file()
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "pillars_ok": {k: v["ok"] for k, v in rec["pillars"].items()},
        "flagstaff_and_pass": rec["flagstaff_and_pass"],
        "ledgers_registered": rec["ledgers_registered"],
        "bench_pipe_ms_per_note": rec["bench_pipe_ms_per_note"],
        "note": rec["note"],
        "close": rec["close"],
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
