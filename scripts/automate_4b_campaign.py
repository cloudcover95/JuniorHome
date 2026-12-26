#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Automated 4B Local Model Campaign CLI (Tri-Pack x 5-Subagent Swarm x Temporal Replay x MCE).

Strictly offline-safe (127.0.0.1 loopback, model_pull=False, svd_removed=True, ml_kem=False).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import DEFAULT_MESH, DEFAULT_VAULT, PROTOCOL, RATE, append_jsonl, canonical_close, seal_hashlib  # noqa: E402
from brain.mce_contract import evaluate_mce_contract  # noqa: E402
from brain.subagent_4b_swarm import run_4b_swarm  # noqa: E402
from ports.workflows.tri_pack_orchestrator import (  # noqa: E402
    run_tri_pack_4b_pipeline,
    run_tri_pack_autonomy_maintenance,
)


def run_campaign(
    mode: str = "tripack",
    prefer: str = "fallback",
    mesh_dir: Optional[Path] = None,
    vault_dir: Optional[Path] = None,
    write_ledger: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        md = Path(mesh_dir) if mesh_dir is not None else (tmp / "mesh")
        vd = Path(vault_dir) if vault_dir is not None else (tmp / "vault")
        md.mkdir(parents=True, exist_ok=True)
        vd.mkdir(parents=True, exist_ok=True)

        if mode == "autonomy":
            tri = run_tri_pack_autonomy_maintenance(
                workflow_id=f"campaign-{mode}",
                mesh_dir=md,
                vault_dir=vd,
                db_path=tmp / "campaign_temporal.sqlite3",
                write_ledger=write_ledger,
            )
        else:
            tri = run_tri_pack_4b_pipeline(
                workflow_id=f"campaign-{mode}",
                mesh_dir=md,
                vault_dir=vd,
                db_path=tmp / "campaign_temporal.sqlite3",
                write_ledger=write_ledger,
            )
        swarm = run_4b_swarm(
            prompt=f"4B local campaign tick mode={mode}",
            prefer=prefer,
            max_rounds=2,
            mesh_dir=md,
            write_ledger=write_ledger,
        )
        mce = evaluate_mce_contract(md, vd, write_ledger=False)

    ok = bool(tri["ok"]) and bool(swarm["ok"]) and bool(mce["flagstaff_and_pass"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    note = (
        f"receipt: automate_4b_campaign | mode={mode} | prefer={prefer} "
        f"| tripack={tri['ok']} | swarm={swarm['ok']} | mce={mce['flagstaff_and_pass']} | rate={RATE}"
    )
    out: Dict[str, Any] = {
        "protocol": PROTOCOL,
        "ok": ok,
        "mode": mode,
        "prefer": prefer,
        "tripack_close": tri["close"],
        "swarm_close": swarm["close"],
        "mce_close": mce["close"],
        "temporal_replay_drift": tri["temporal"]["replay_ham_pq_drift"],
        "model_pull": False,
        "elapsed_ms": round(elapsed_ms, 3),
        "note": note,
        "close": canonical_close(tri["close"], swarm["close"], note),
    }
    out["receipt"] = seal_hashlib(out)
    if write_ledger and mesh_dir is not None:
        append_jsonl(Path(mesh_dir) / "model_router_ledger.jsonl", out)
    return out


def selftest() -> Dict[str, Any]:
    res = run_campaign(mode="selftest", prefer="fallback", write_ledger=False)
    assert res["ok"] is True and res["temporal_replay_drift"] == 0 and res["model_pull"] is False
    aut = run_campaign(mode="autonomy", prefer="fallback", write_ledger=False)
    assert aut["ok"] is True and aut["temporal_replay_drift"] == 0 and aut["model_pull"] is False
    res["autonomy_mode_close"] = aut["close"]
    res["selftest"] = "PASS"
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Automated 4B Local Model Campaign Runner")
    ap.add_argument("--mode", default="tripack")
    ap.add_argument("--prefer", choices=("fallback", "bitnetd", "llama", "ollama"), default="fallback")
    ap.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH)
    ap.add_argument("--vault-dir", type=Path, default=DEFAULT_VAULT)
    ap.add_argument("--write-ledger", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    res = run_campaign(args.mode, args.prefer, args.mesh_dir, args.vault_dir, args.write_ledger)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
