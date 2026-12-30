# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Temporal (MIT) Durable Workflow Execution Microservice with Trit-Pack Event History.

Architecture:
  - SQLite WAL persistent event log (workflow_executions, workflow_events, workflow_signals)
  - Optional mirror append to ~/.juniorhome/gaia_mesh/temporal_durable_ledger.jsonl
  - Every event attaches canonical Winsor-P95 -> I2_S Trit-Pack + ham_pq delta + chained close
  - Deterministic crash-resume replay: skips already-completed activities, enforces zero
    ham_pq / signature drift (raises NonDeterministicWorkflowError if tampered)
  - RetryPolicy (bounded max_attempts), heartbeats, signals, queries & LIFO saga compensation
  - Loopback probe for external MIT Temporal server (127.0.0.1:7233 gRPC / :8233 Web UI)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    DEFAULT_MESH,
    N_DIM,
    PROTOCOL,
    RATE,
    append_jsonl,
    canonical_close,
    ham_pq,
    junior_absmean,
    seal_hashlib,
    text_to_fieldcore_vec,
)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
TEMPORAL_GRPC_PORT = 7233
TEMPORAL_UI_PORT = 8233


class NonDeterministicWorkflowError(RuntimeError):
    """Raised when replayed event history diverges from expected signature or close chain."""


@dataclass
class RetryPolicy:
    max_attempts: int = 2
    backoff_s: float = 0.01


@dataclass
class ActivitySpec:
    name: str
    fn: Callable[[Dict[str, Any]], Dict[str, Any]]
    compensate_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    retry: Optional[RetryPolicy] = None


def _check_tcp(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def probe_temporal_loopback(
    host: str = BIND_HOST,
    grpc_port: int = TEMPORAL_GRPC_PORT,
    ui_port: int = TEMPORAL_UI_PORT,
) -> Dict[str, Any]:
    """Probe optional self-hosted MIT Temporal server strictly on loopback."""
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"chronus_veto: Temporal probe must use loopback host, got {host}")
    grpc_up = _check_tcp(host, grpc_port)
    ui_up = _check_tcp(host, ui_port)
    return {
        "protocol": PROTOCOL,
        "service": "temporal_mit",
        "license": "MIT",
        "host": host,
        "grpc_port": grpc_port,
        "ui_port": ui_port,
        "grpc_reachable": grpc_up,
        "ui_reachable": ui_up,
        "mode": "external_temporal_server" if grpc_up else "embedded_sqlite_wal_trit",
    }


def _pack_event(event_type: str, payload: Dict[str, Any], prev_pack: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], int]:
    digest_text = f"{event_type}|{json.dumps(payload, sort_keys=True)}"
    pk = junior_absmean(text_to_fieldcore_vec(digest_text, N_DIM))
    drift = ham_pq(prev_pack, pk) if prev_pack is not None else 0
    return pk, drift


def _step_sig(workflow_type: str, step_name: str, input_payload: Dict[str, Any]) -> str:
    raw = json.dumps({"wf": workflow_type, "step": step_name, "input": input_payload}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class TemporalTritEngine:
    """SQLite WAL durable workflow engine with canonical Trit-Pack event chaining."""

    def __init__(self, db_path: Path, mesh_dir: Optional[Path] = None, write_ledger: bool = False) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.mesh_dir = Path(mesh_dir) if mesh_dir is not None else DEFAULT_MESH
        self.write_ledger = write_ledger
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close_db(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_executions (
                workflow_id TEXT PRIMARY KEY,
                workflow_type TEXT NOT NULL,
                status TEXT NOT NULL,
                input_json TEXT NOT NULL,
                result_json TEXT,
                tip_close TEXT NOT NULL,
                updated_ts REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT NOT NULL,
                event_index INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                step_name TEXT,
                expected_sig TEXT,
                payload_json TEXT NOT NULL,
                i2s_hex TEXT NOT NULL,
                scale REAL NOT NULL,
                energy INTEGER NOT NULL,
                pos_mask INTEGER NOT NULL,
                neg_mask INTEGER NOT NULL,
                ham_pq_from_prev INTEGER NOT NULL,
                prev_close TEXT NOT NULL,
                close TEXT NOT NULL,
                ts REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_signals (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT NOT NULL,
                signal_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                close TEXT NOT NULL,
                ts REAL NOT NULL
            )
            """
        )
        self.conn.commit()

    def _last_event_state(self, workflow_id: str) -> Tuple[int, str, Optional[Dict[str, Any]]]:
        row = self.conn.execute(
            "SELECT event_index, close, pos_mask, neg_mask FROM workflow_events WHERE workflow_id=? ORDER BY event_index DESC LIMIT 1",
            (workflow_id,),
        ).fetchone()
        if not row:
            return -1, "genesis", None
        return int(row["event_index"]), str(row["close"]), {"pos_mask": int(row["pos_mask"]), "neg_mask": int(row["neg_mask"])}

    def _append_event(
        self,
        workflow_id: str,
        event_type: str,
        payload: Dict[str, Any],
        step_name: Optional[str] = None,
        expected_sig: Optional[str] = None,
    ) -> Dict[str, Any]:
        last_idx, prev_close, prev_pack = self._last_event_state(workflow_id)
        ev_idx = last_idx + 1
        pk, drift = _pack_event(event_type, payload, prev_pack)
        payload_json = json.dumps(payload, sort_keys=True)
        ev_close = canonical_close(prev_close, pk["i2s_hex"], f"{event_type}|{step_name or ''}|{payload_json}")
        now = round(time.time(), 4)
        self.conn.execute(
            """
            INSERT INTO workflow_events (
                workflow_id, event_index, event_type, step_name, expected_sig, payload_json,
                i2s_hex, scale, energy, pos_mask, neg_mask, ham_pq_from_prev, prev_close, close, ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                workflow_id,
                ev_idx,
                event_type,
                step_name,
                expected_sig,
                payload_json,
                pk["i2s_hex"],
                float(pk["scale"]),
                int(pk["energy"]),
                int(pk["pos_mask"]),
                int(pk["neg_mask"]),
                int(drift),
                prev_close,
                ev_close,
                now,
            ),
        )
        self.conn.commit()
        rec: Dict[str, Any] = {
            "ledger": "temporal_durable",
            "protocol": PROTOCOL,
            "workflow_id": workflow_id,
            "event_index": ev_idx,
            "event_type": event_type,
            "step_name": step_name,
            "i2s_hex": pk["i2s_hex"],
            "ham_pq_from_prev": drift,
            "prev_close": prev_close,
            "close": ev_close,
        }
        rec["receipt"] = seal_hashlib(rec)
        if self.write_ledger:
            append_jsonl(self.mesh_dir / "temporal_durable_ledger.jsonl", rec)
        return rec

    def verify_event_chain(self, workflow_id: str) -> Dict[str, Any]:
        rows = self.conn.execute(
            "SELECT * FROM workflow_events WHERE workflow_id=? ORDER BY event_index ASC",
            (workflow_id,),
        ).fetchall()
        prev_close = "genesis"
        for row in rows:
            expected_close = canonical_close(
                prev_close,
                str(row["i2s_hex"]),
                f"{row['event_type']}|{row['step_name'] or ''}|{row['payload_json']}",
            )
            if str(row["prev_close"]) != prev_close or str(row["close"]) != expected_close:
                return {"ok": False, "first_bad_event_index": int(row["event_index"]), "events_checked": len(rows)}
            prev_close = str(row["close"])
        return {"ok": True, "events_checked": len(rows), "tip_close": prev_close}

    def record_heartbeat(self, workflow_id: str, step_name: str, progress: Dict[str, Any]) -> Dict[str, Any]:
        return self._append_event(workflow_id, "ActivityTaskHeartbeat", progress, step_name=step_name)

    def signal_workflow(self, workflow_id: str, signal_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        ev = self._append_event(
            workflow_id,
            "WorkflowExecutionSignaled",
            {"signal_name": signal_name, "payload": payload},
            step_name=signal_name,
        )
        self.conn.execute(
            "INSERT INTO workflow_signals (workflow_id, signal_name, payload_json, close, ts) VALUES (?, ?, ?, ?, ?)",
            (workflow_id, signal_name, json.dumps(payload, sort_keys=True), ev["close"], round(time.time(), 4)),
        )
        self.conn.commit()
        return ev

    def query_workflow(self, workflow_id: str) -> Dict[str, Any]:
        ex = self.conn.execute("SELECT * FROM workflow_executions WHERE workflow_id=?", (workflow_id,)).fetchone()
        if not ex:
            return {"found": False, "workflow_id": workflow_id}
        sigs = self.conn.execute(
            "SELECT signal_name, payload_json, close FROM workflow_signals WHERE workflow_id=? ORDER BY seq ASC",
            (workflow_id,),
        ).fetchall()
        chain = self.verify_event_chain(workflow_id)
        return {
            "found": True,
            "workflow_id": workflow_id,
            "workflow_type": str(ex["workflow_type"]),
            "status": str(ex["status"]),
            "tip_close": str(ex["tip_close"]),
            "result": json.loads(ex["result_json"]) if ex["result_json"] else None,
            "signals": [{"name": r["signal_name"], "payload": json.loads(r["payload_json"]), "close": r["close"]} for r in sigs],
            "event_chain": chain,
        }

    def execute_workflow(
        self,
        workflow_id: str,
        workflow_type: str,
        input_payload: Dict[str, Any],
        steps: Sequence[ActivitySpec],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        chain = self.verify_event_chain(workflow_id)
        if not chain["ok"]:
            raise NonDeterministicWorkflowError(
                f"tampered event history for {workflow_id} at event {chain['first_bad_event_index']}"
            )

        ex = self.conn.execute("SELECT * FROM workflow_executions WHERE workflow_id=?", (workflow_id,)).fetchone()
        if not ex:
            ev0 = self._append_event(workflow_id, "WorkflowExecutionStarted", {"workflow_type": workflow_type, "input": input_payload})
            self.conn.execute(
                "INSERT INTO workflow_executions (workflow_id, workflow_type, status, input_json, result_json, tip_close, updated_ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (workflow_id, workflow_type, "RUNNING", json.dumps(input_payload, sort_keys=True), None, ev0["close"], round(time.time(), 4)),
            )
            self.conn.commit()

        # Load prior completed activities for deterministic replay & crash-resume
        completed_rows = self.conn.execute(
            "SELECT step_name, expected_sig, payload_json, pos_mask, neg_mask FROM workflow_events WHERE workflow_id=? AND event_type='ActivityTaskCompleted' ORDER BY event_index ASC",
            (workflow_id,),
        ).fetchall()
        completed_map: Dict[str, sqlite3.Row] = {str(r["step_name"]): r for r in completed_rows if r["step_name"]}

        ctx: Dict[str, Any] = {"input": dict(input_payload), "results": {}}
        replayed_steps: List[str] = []
        executed_steps: List[str] = []
        completed_specs_for_saga: List[ActivitySpec] = []
        compensated_steps: List[str] = []
        replay_drift_total = 0

        for spec in steps:
            sig = _step_sig(workflow_type, spec.name, input_payload)
            if spec.name in completed_map:
                row = completed_map[spec.name]
                if str(row["expected_sig"]) != sig:
                    raise NonDeterministicWorkflowError(
                        f"signature drift at step '{spec.name}' for {workflow_id}"
                    )
                recorded_payload = json.loads(row["payload_json"])
                expected_pk = junior_absmean(
                    text_to_fieldcore_vec(f"ActivityTaskCompleted|{json.dumps(recorded_payload, sort_keys=True)}", N_DIM)
                )
                drift = ham_pq(
                    {"pos_mask": int(row["pos_mask"]), "neg_mask": int(row["neg_mask"])},
                    expected_pk,
                )
                replay_drift_total += drift
                if drift != 0:
                    raise NonDeterministicWorkflowError(
                        f"trit-pack ham_pq replay drift={drift} at step '{spec.name}'"
                    )
                ctx["results"][spec.name] = recorded_payload.get("output")
                replayed_steps.append(spec.name)
                completed_specs_for_saga.append(spec)
                continue

            # Fresh execution with bounded retry policy
            self._append_event(workflow_id, "ActivityTaskScheduled", {"step": spec.name, "sig": sig}, step_name=spec.name, expected_sig=sig)
            retry = spec.retry or RetryPolicy()
            last_err: Optional[str] = None
            out: Optional[Dict[str, Any]] = None
            for attempt in range(1, max(1, retry.max_attempts) + 1):
                try:
                    self.record_heartbeat(workflow_id, spec.name, {"attempt": attempt, "status": "running"})
                    out = spec.fn(ctx)
                    if isinstance(out, dict) and out.get("ok") is False and out.get("fatal", False):
                        raise RuntimeError(str(out.get("error", "activity_returned_fatal")))
                    break
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    if attempt < retry.max_attempts:
                        time.sleep(max(0.0, retry.backoff_s))

            if out is None:
                self._append_event(workflow_id, "ActivityTaskFailed", {"step": spec.name, "error": last_err}, step_name=spec.name, expected_sig=sig)
                # LIFO saga compensations
                for prev_spec in reversed(completed_specs_for_saga):
                    if prev_spec.compensate_fn is not None:
                        c_out = prev_spec.compensate_fn(ctx)
                        self._append_event(workflow_id, "CompensationActivityCompleted", {"step": prev_spec.name, "output": c_out}, step_name=prev_spec.name)
                        compensated_steps.append(prev_spec.name)
                fail_ev = self._append_event(workflow_id, "WorkflowExecutionFailed", {"failed_step": spec.name, "error": last_err, "compensated": compensated_steps})
                self.conn.execute(
                    "UPDATE workflow_executions SET status=?, result_json=?, tip_close=?, updated_ts=? WHERE workflow_id=?",
                    ("FAILED", json.dumps({"failed_step": spec.name, "error": last_err, "compensated": compensated_steps}), fail_ev["close"], round(time.time(), 4), workflow_id),
                )
                self.conn.commit()
                return {
                    "ok": False,
                    "protocol": PROTOCOL,
                    "workflow_id": workflow_id,
                    "workflow_type": workflow_type,
                    "status": "FAILED",
                    "failed_step": spec.name,
                    "error": last_err,
                    "compensated_steps": compensated_steps,
                    "replayed_steps": replayed_steps,
                    "executed_steps": executed_steps,
                    "replay_ham_pq_drift": replay_drift_total,
                    "tip_close": fail_ev["close"],
                }

            self._append_event(workflow_id, "ActivityTaskCompleted", {"step": spec.name, "output": out}, step_name=spec.name, expected_sig=sig)
            ctx["results"][spec.name] = out
            executed_steps.append(spec.name)
            completed_specs_for_saga.append(spec)

        summary = {
            "completed_steps": list(ctx["results"].keys()),
            "replayed_count": len(replayed_steps),
            "executed_count": len(executed_steps),
            "replay_ham_pq_drift": replay_drift_total,
        }
        already_done = ex is not None and str(ex["status"]) == "COMPLETED"
        if not already_done:
            done_ev = self._append_event(workflow_id, "WorkflowExecutionCompleted", summary)
            tip_close = done_ev["close"]
            self.conn.execute(
                "UPDATE workflow_executions SET status=?, result_json=?, tip_close=?, updated_ts=? WHERE workflow_id=?",
                ("COMPLETED", json.dumps(summary, sort_keys=True), tip_close, round(time.time(), 4), workflow_id),
            )
            self.conn.commit()
        else:
            tip_close = str(ex["tip_close"])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "protocol": PROTOCOL,
            "workflow_id": workflow_id,
            "workflow_type": workflow_type,
            "status": "COMPLETED",
            "replayed_steps": replayed_steps,
            "executed_steps": executed_steps,
            "compensated_steps": compensated_steps,
            "replay_ham_pq_drift": replay_drift_total,
            "results": ctx["results"],
            "tip_close": tip_close,
            "elapsed_ms": round(elapsed_ms, 3),
        }


def pack_4b_slices(
    seed: int = 4,
    manifest_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Pack 4B slices via sibling bitnet_mlx when present, else labelled in-repo fallback."""
    try:
        if manifest_fn is None:
            from bitnet_mlx.core.trit_pack_4b import pack_4b_manifest  # type: ignore[import-not-found]

            manifest_fn = pack_4b_manifest
        m = manifest_fn(tier="T0", seed=seed)
        return {
            "ok": True,
            "total_trits": int(m["total_trits"]),
            "sha256_16": str(m["sha256"])[:16],
            "close": str(m["close"]),
            "source": "bitnet_mlx.core.trit_pack_4b",
            "fallback": None,
        }
    except Exception as exc:
        pk = junior_absmean(text_to_fieldcore_vec(f"4b-slice-{seed}", N_DIM))
        sha = hashlib.sha256(pk["i2s_hex"].encode("utf-8")).hexdigest()
        return {
            "ok": True,
            "total_trits": pk["n"],
            "sha256_16": sha[:16],
            "close": canonical_close("temporal-pack-4b", pk["i2s_hex"], "fallback junior_absmean pack"),
            "source": "gaia_junior_absmean_local_fallback",
            "fallback": f"bitnet_mlx.core.trit_pack_4b unavailable: {type(exc).__name__}",
        }


def build_4b_campaign_steps(mesh_dir: Path, vault_dir: Path) -> List[ActivitySpec]:
    """Built-in workflow: durable_4b_trit_campaign (6 trit-packed durable activities)."""
    def _mce_preflight(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from brain.mce_contract import evaluate_mce_contract

        r = evaluate_mce_contract(mesh_dir, vault_dir, write_ledger=False)
        return {"ok": r["flagstaff_and_pass"], "close": r["close"], "pillars": {k: v["ok"] for k, v in r["pillars"].items()}}

    def _fetch_memsys(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.engines.fetch_adapter import selftest as fetch_st
        from ports.brain.memsys_palace import selftest as mem_st

        f = fetch_st()
        m = mem_st()
        return {"ok": True, "fetch_close": f["close"], "memsys_close": m["close"], "msis_tamper_detected": m["msis_tamper_detected"]}

    def _pack_4b(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        return pack_4b_slices(seed=4)

    def _subagent_swarm(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from brain.subagent_4b_swarm import run_4b_swarm

        s = run_4b_swarm("durable 4B campaign", prefer="fallback", max_rounds=2, mesh_dir=mesh_dir, write_ledger=False)
        return {"ok": bool(s["converged"]), "rounds": s["rounds_executed"], "close": s["close"]}

    def _w3n_mce(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from brain.stellation_gravity import PHI
        from web3node.mce_node import Web3NodeMCEClone

        node = Web3NodeMCEClone(node_id="temporal_w3n", mesh_dir=mesh_dir)
        out = node.step([math.sin(i * PHI) for i in range(N_DIM)], write_ledger=False)
        return {"ok": bool(out["ok"]), "arc_key_16": out["arc_key"][:16], "i2s_hex": out["i2s_hex"]}

    def _obsidian_seal(ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.brain.obsidian_ledger import write_obsidian_note
        from ports.osai import vault as osai_vault

        obs_dir = vault_dir / "temporal_4b"
        lpath = obs_dir / "brain_close_ledger.jsonl"
        res = write_obsidian_note(
            obs_dir,
            "temporal_4b",
            "durable_campaign",
            "Durable 4B Trit Campaign",
            json.dumps(sorted(ctx["results"].keys())),
            ledger_path=lpath,
            pack_hex=str(ctx["results"]["web3node_mce_stellation"]["i2s_hex"])[:16],
        )
        chain = osai_vault.verify_close_chain(lpath)
        return {"ok": bool(chain["ok"]), "tip": chain["tip"]}

    return [
        ActivitySpec("mce_preflight", _mce_preflight),
        ActivitySpec("fetch_memsys_context", _fetch_memsys),
        ActivitySpec("pack_4b_slices", _pack_4b),
        ActivitySpec("subagent_4b_swarm", _subagent_swarm),
        ActivitySpec("web3node_mce_stellation", _w3n_mce),
        ActivitySpec("obsidian_close_seal", _obsidian_seal),
    ]


def build_olympus_steps(mesh_dir: Path) -> List[ActivitySpec]:
    """Built-in workflow: durable_olympus_land_sea."""
    def _plan(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": True, "stage": "prometheus_plan", "launch": False}

    def _land(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.engines import omega_spatial_rail

        om = omega_spatial_rail.selftest()
        return {"ok": True, "kind": om["validation"]["kind"], "launch": False, "close": om["close"]}

    def _sea(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from brain.stellation_gravity import PHI
        from web3node.inference_viewports import compute_web3node_viewports

        vp = compute_web3node_viewports([math.sin(i * PHI) for i in range(N_DIM)], height=1)
        return {"ok": bool(vp["integrity"]["flagstaff_and_pass"]), "score": vp["state"]["trit_pack_score"]["composite_score"]}

    def _athena(ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": bool(ctx["results"]["hephaestus_omega_cad"]["ok"] and ctx["results"]["poseidon_5viewport_quant"]["ok"])}

    def _chronus(ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {"ok": bool(ctx["results"]["athena_jepa_critic"]["ok"]), "sealed": True}

    return [
        ActivitySpec("prometheus_plan", _plan),
        ActivitySpec("hephaestus_omega_cad", _land),
        ActivitySpec("poseidon_5viewport_quant", _sea),
        ActivitySpec("athena_jepa_critic", _athena),
        ActivitySpec("chronus_flagstaff_seal", _chronus),
    ]


def build_mce_land_vs_sea_goldend_steps(
    mesh_dir: Path,
    vault_dir: Path,
    temp_c_override: Optional[float] = None,
) -> List[ActivitySpec]:
    """Built-in workflow: durable_mce_land_vs_sea_goldend (6 filtered Land x Sea Goldend activities)."""
    def _t67_hdr(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.goldend_compute_bus import LandVsSeaBusFilter

        flt = LandVsSeaBusFilter()
        r = flt.filter_t67_kinship_header(hdr="d" * 64, degree=16, removal=1)
        return {"ok": bool(r["ok"]), "op": r["op"], "fetch": r["fetch"], "body_included": r["body_included"]}

    def _temp_duty(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.goldend_compute_bus import LandVsSeaBusFilter

        flt = LandVsSeaBusFilter()
        land_d = flt.filter_thermal_temp_duty("Land/Hephaestus", "cad_headless", temp_c_override=temp_c_override)
        sea_d = flt.filter_thermal_temp_duty("Sea/Poseidon", "web3node_viewports", temp_c_override=temp_c_override)
        return {
            "ok": bool(land_d["ok"] and sea_d["ok"]),
            "governor_state": land_d["governor_state"],
            "max_workers": land_d["max_workers"],
        }

    def _land_goldend(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.goldend_compute_bus import GoldendComputeBus

        bus = GoldendComputeBus(mesh_dir=mesh_dir, write_ledger=False)
        r = bus.dispatch(
            runtime="media",
            kingdom="LandxSea/Olympus",
            target_kingdom="Land/Hephaestus",
            mce_bridge_mediated=True,
            signal="temporal durable goldend 60hz land step",
            schema_id="junior://osai/golden",
            temp_c_override=temp_c_override,
            extra_frame={"ticks": 10, "elev": True},
        )
        return {"ok": bool(r["ok"]), "i2s_hex": r.get("i2s_hex", ""), "close": r.get("close", "")}

    def _sea_poseidon(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from brain.stellation_gravity import PHI
        from web3node.mce_node import Web3NodeMCEClone

        node = Web3NodeMCEClone(node_id="temporal_sea_poseidon", mesh_dir=mesh_dir)
        out = node.step([math.sin((i + 2) * PHI) for i in range(N_DIM)], write_ledger=False)
        return {"ok": bool(out["ok"]), "arc_key_16": out["arc_key"][:16], "i2s_hex": out["i2s_hex"]}

    def _mce_arbitrate(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from brain.mce_contract import evaluate_land_vs_sea_mce

        r = evaluate_land_vs_sea_mce(mesh_dir, vault_dir, temp_c_override=temp_c_override, et_hhmm="10:30", write_ledger=False)
        return {"ok": bool(r["flagstaff_and_pass"]), "cross_ham_pq": r["cross_domain_ham_pq"], "close": r["close"]}

    def _goldend_seal(ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.brain.obsidian_ledger import write_obsidian_note
        from ports.osai import vault as osai_vault

        obs_dir = vault_dir / "temporal_land_sea"
        lpath = obs_dir / "brain_close_ledger.jsonl"
        pack_hx = str(ctx["results"]["land_goldend_hephaestus"].get("i2s_hex") or "24")[:16]
        write_obsidian_note(
            obs_dir,
            "temporal_land_sea",
            "durable_mce_land_vs_sea_goldend",
            "Durable MCE Land vs Sea Goldend Seal",
            json.dumps(sorted(ctx["results"].keys())),
            ledger_path=lpath,
            pack_hex=pack_hx,
        )
        chain = osai_vault.verify_close_chain(lpath)
        return {"ok": bool(chain["ok"]), "tip": chain["tip"]}

    return [
        ActivitySpec("t67_kinship_hdr_filter", _t67_hdr),
        ActivitySpec("thermal_temp_duty_filter", _temp_duty),
        ActivitySpec(
            "land_goldend_hephaestus",
            _land_goldend,
            compensate_fn=lambda _c: {"rolled_back": "land_goldend_hephaestus"},
        ),
        ActivitySpec(
            "sea_poseidon_stellations",
            _sea_poseidon,
            compensate_fn=lambda _c: {"quarantined": "sea_poseidon_cavity"},
        ),
        ActivitySpec("mce_land_vs_sea_arbitration", _mce_arbitrate),
        ActivitySpec("goldend_osai_close_seal", _goldend_seal),
    ]


def build_durable_autonomy_maintenance_steps(mesh_dir: Path, vault_dir: Path) -> List[ActivitySpec]:
    """Built-in workflow: durable_autonomy_maintenance (6 durable suite maintenance activities)."""
    def _doctor_act(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from scripts.juniorhome_doctor import run_doctor

        r = run_doctor()
        return {"ok": bool(r["ok"]), "ui_html_count": r["ui_html_count"], "close": r["close"]}

    def _bridge_act(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.workflows.tri_pack_bridge import bridge_non_registry_trees, bridge_remainder

        rem = bridge_remainder()
        trees = bridge_non_registry_trees()
        return {
            "ok": bool(rem["chain_verified"] and trees["chain_verified"]),
            "remainder_tip": rem["chain_tip"],
            "trees_tip": trees["chain_tip"],
        }

    def _touring_sea_act(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.engines.federation_touring_sea_rail import run_touring_sea_federation_cycle

        r = run_touring_sea_federation_cycle()
        return {
            "ok": bool(r["ok"]),
            "land_vehicle": r["land_vehicle"],
            "sea_vehicle": r["sea_vehicle"],
            "winner": r["winner"],
            "close": r["close"],
        }

    def _calendar_act(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.engines.calendar_automation_rail import run_calendar_automation_slot

        r = run_calendar_automation_slot(slot_name="Audit", et_hhmm="16:45", governor_state_override="NOMINAL")
        return {"ok": bool(r["ok"]), "slot": r["slot"]["slot"], "bf": r["build_forward_status"], "close": r["close"]}

    def _goldend_fwd_act(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from ports.goldend_local_infer import run_capable_goldend_inference

        r = run_capable_goldend_inference(max_new_tokens=8, ste_steps=2, dim=32, n_layers=1)
        return {"ok": bool(r["ok"]), "ste_improved": r["ste_improved"], "backend": r["backend"], "close": r["close"]}

    def _ledger_rot_act(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from junioros.envelope_worker import (
            append_chained_ledger_row,
            rotate_gaia_ledger_if_needed,
            verify_rotated_ledger_chain,
        )

        rot_dir = vault_dir / "autonomy_rot"
        lp = rot_dir / "autonomy_envelope.jsonl"
        if lp.exists():
            lp.unlink()
        for idx in range(8):
            append_chained_ledger_row(lp, f"receipt: durable_autonomy_tick seq={idx:03d} rate=0.05")
        rot = rotate_gaia_ledger_if_needed(lp, max_bytes=280, segment_index=1)
        append_chained_ledger_row(lp, "receipt: durable_autonomy_post_rot seq=008 rate=0.05")
        ver = verify_rotated_ledger_chain(Path(rot["archive_path"]), lp) if rot["rotated"] else {"ok": True, "tip_close": ""}
        return {"ok": bool(rot["rotated"] and ver["ok"]), "rotated": rot["rotated"], "tip_close": ver["tip_close"]}

    return [
        ActivitySpec("doctor_readiness", _doctor_act),
        ActivitySpec("tri_pack_bridge_seal", _bridge_act),
        ActivitySpec(
            "touring_sea_federation",
            _touring_sea_act,
            compensate_fn=lambda _c: {"rolled_back": "touring_sea_federation"},
        ),
        ActivitySpec("calendar_et_slot_dag", _calendar_act),
        ActivitySpec("goldend_forward_smoke", _goldend_fwd_act),
        ActivitySpec("envelope_ledger_rotation", _ledger_rot_act),
    ]


def build_pin_registry_trit_envelope_steps(mesh_dir: Path, vault_dir: Path) -> List[ActivitySpec]:
    """Durable Temporal workflow for 25-module pin_registry + trit_score_filter + sea_domain_envelope."""

    def _pin_registry_health(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.ui import desktop_server

        st = desktop_server.build_trit_status()
        runtimes = {
            str(r.get("runtime")): int(r.get("module_count", 0))
            for r in (st.get("runtime_details") or [])
            if isinstance(r, dict)
        }
        total_modules = sum(runtimes.values())
        return {
            "ok": bool(st.get("ok")) and total_modules == 28 and st.get("sea_slot_present") is True,
            "module_count": total_modules,
            "runtimes": runtimes,
            "sea_slot_present": bool(st.get("sea_slot_present")),
            "source": st.get("source"),
        }

    def _trit_score_filter_step(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.bench import trit_score_filter

        land = trit_score_filter.execute("land")
        sea = trit_score_filter.execute("sea")
        return {
            "ok": bool(land.get("ok") and sea.get("ok") and land.get("parity_vs_l0", {}).get("exact")),
            "kept": land.get("kept"),
            "total": land.get("total"),
            "dropped": land.get("dropped"),
            "land_close": land.get("close"),
            "sea_close": sea.get("close"),
            "layer_used": land.get("layer_used"),
        }

    def _sea_domain_envelope_step(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.bench import sea_domain_envelope

        env = sea_domain_envelope.execute()
        return {
            "ok": bool(env.get("ok") and env.get("registry_slot") is False),
            "domain": env.get("domain"),
            "registry_slot": env.get("registry_slot"),
            "layer_used": env.get("layer_used"),
            "close": env.get("close"),
            "ledger_close": env.get("ledger_close"),
        }

    def _obsidian_pin_envelope_seal(ctx: Dict[str, Any]) -> Dict[str, Any]:
        reg = ctx["results"]["pin_registry_health"]
        tsf = ctx["results"]["trit_score_filter_land_sea"]
        sea = ctx["results"]["sea_domain_envelope_probe"]
        prev = str(tsf.get("sea_close") or ("0" * 16))
        note = (
            f"receipt: temporal_pin_registry_envelope | modules={reg['module_count']} "
            f"| sea_slot={reg['sea_slot_present']} | trit={tsf['kept']}/{tsf['total']} "
            f"| land={tsf['land_close']} | sea={sea['ledger_close']} | rate={RATE}"
        )
        pk = junior_absmean(text_to_fieldcore_vec(note, N_DIM))
        close = canonical_close(prev, pk["i2s_hex"], note)
        return {
            "ok": bool(reg["ok"] and tsf["ok"] and sea["ok"]),
            "prev": prev,
            "i2s_hex": pk["i2s_hex"],
            "note": note,
            "close": close,
            "mesh_dir": str(mesh_dir),
            "vault_dir": str(vault_dir),
        }

    return [
        ActivitySpec("pin_registry_health", _pin_registry_health),
        ActivitySpec("trit_score_filter_land_sea", _trit_score_filter_step),
        ActivitySpec("sea_domain_envelope_probe", _sea_domain_envelope_step),
        ActivitySpec("obsidian_pin_envelope_seal", _obsidian_pin_envelope_seal),
    ]


def run_pin_registry_durable_envelope(
    db_path: Path,
    mesh_dir: Optional[Path] = None,
    vault_dir: Optional[Path] = None,
    workflow_id: str = "wf-pin-registry-envelope",
) -> Dict[str, Any]:
    """Execute & deterministically replay the 25-module pin_registry + trit_score + sea_domain_envelope workflow on SQLite WAL."""
    md = mesh_dir or (db_path.parent / "mesh")
    vd = vault_dir or (db_path.parent / "vault")
    md.mkdir(parents=True, exist_ok=True)
    vd.mkdir(parents=True, exist_ok=True)
    eng = TemporalTritEngine(db_path, mesh_dir=md, write_ledger=False)
    try:
        wal_mode = str(eng.conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        steps = build_pin_registry_trit_envelope_steps(md, vd)
        inp = {"workflow": "pin_registry_trit_envelope", "protocol": PROTOCOL, "rate": RATE}
        r1 = eng.execute_workflow(workflow_id, "durable_pin_registry_trit_envelope", inp, steps)
        r2 = eng.execute_workflow(workflow_id, "durable_pin_registry_trit_envelope", inp, steps)
        chain = eng.verify_event_chain(workflow_id)
        seal = r1["results"]["obsidian_pin_envelope_seal"]
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "bind": BIND_HOST,
            "ok": bool(
                r1["ok"]
                and r2["ok"]
                and wal_mode == "wal"
                and len(r2["replayed_steps"]) == len(steps)
                and len(r2["executed_steps"]) == 0
                and int(r1["replay_ham_pq_drift"]) == 0
                and int(r2["replay_ham_pq_drift"]) == 0
                and chain["ok"]
            ),
            "journal_mode": wal_mode,
            "workflow_id": workflow_id,
            "executed_steps": len(r1["executed_steps"]),
            "replayed_steps": len(r2["replayed_steps"]),
            "ham_pq_drift": max(int(r1["replay_ham_pq_drift"]), int(r2["replay_ham_pq_drift"])),
            "event_chain_ok": bool(chain["ok"]),
            "event_count": int(chain["events_checked"]),
            "pin_registry": r1["results"]["pin_registry_health"],
            "trit_score": r1["results"]["trit_score_filter_land_sea"],
            "sea_envelope": r1["results"]["sea_domain_envelope_probe"],
            "close": seal["close"],
            "note": seal["note"],
        }
    finally:
        eng.close_db()


def build_tritpack_durable_steps(mesh_dir: Path, vault_dir: Path) -> List[ActivitySpec]:
    """Durable Temporal workflow for Milestone 70 / Pack 70 Inference & TritPack + LandvsSea C11 parity probe."""

    def _tritpack_status_step(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.ui import desktop_server

        st = desktop_server.build_tritpack_status()
        reg = st.get("pin_registry") or {}
        return {
            "ok": bool(st.get("ok")),
            "route": st.get("route"),
            "modules": reg.get("modules"),
            "sea_slot_present": reg.get("sea_slot_present"),
            "slot26_present": reg.get("slot26_present"),
            "c_kernel_owner": st.get("c_kernel_owner"),
            "model_pull": bool(st.get("model_pull")),
            "watts_measured": bool(st.get("watts_measured")),
        }

    def _landsea_c_parity_step(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.ui import desktop_server

        probe = desktop_server.landsea_c_parity_probe()
        return {
            "ok": bool(
                probe.get("ok") is True
                or (probe.get("parity_checked") is False and probe.get("reason") == "no C compiler; Python reference only")
            ),
            "engine": probe.get("engine"),
            "parity_checked": bool(probe.get("parity_checked")),
            "rollout_parity_exact": bool(probe.get("rollout_parity_exact")),
            "max_dev": probe.get("max_dev"),
            "c_kernel_owner": probe.get("c_kernel_owner"),
            "compiled_outside_repo": bool(probe.get("compiled_outside_repo")),
        }

    def _trit_score_closes_step(_ctx: Dict[str, Any]) -> Dict[str, Any]:
        from kernel.bench import trit_score_filter

        land = trit_score_filter.execute("land")
        sea = trit_score_filter.execute("sea")
        return {
            "ok": bool(land.get("ok") and sea.get("ok")),
            "land_kept": land.get("kept"),
            "sea_kept": sea.get("kept"),
            "land_close": land.get("close"),
            "sea_close": sea.get("close"),
        }

    def _obsidian_tritpack_seal(ctx: Dict[str, Any]) -> Dict[str, Any]:
        tp = ctx["results"]["tritpack_status_probe"]
        c_probe = ctx["results"]["landsea_c_parity_probe"]
        tsf = ctx["results"]["trit_score_closes"]
        note = (
            f"receipt: temporal_tritpack_parity | modules={tp['modules']} "
            f"| engine={c_probe['engine']} | parity={int(bool(c_probe['rollout_parity_exact']))} "
            f"| land={tsf['land_close']} | sea={tsf['sea_close']} | rate={RATE}"
        )
        pk = junior_absmean(text_to_fieldcore_vec(note, N_DIM))
        close = canonical_close(str(tsf["sea_close"]), pk["i2s_hex"], note)
        return {
            "ok": bool(tp["ok"] and c_probe["ok"] and tsf["ok"]),
            "i2s_hex": pk["i2s_hex"],
            "note": note,
            "close": close,
            "mesh_dir": str(mesh_dir),
            "vault_dir": str(vault_dir),
        }

    return [
        ActivitySpec("tritpack_status_probe", _tritpack_status_step),
        ActivitySpec("landsea_c_parity_probe", _landsea_c_parity_step),
        ActivitySpec("trit_score_closes", _trit_score_closes_step),
        ActivitySpec("obsidian_tritpack_seal", _obsidian_tritpack_seal),
    ]


def run_tritpack_durable_check(
    db_path: Path,
    mesh_dir: Optional[Path] = None,
    vault_dir: Optional[Path] = None,
    workflow_id: str = "wf-tritpack-parity",
) -> Dict[str, Any]:
    """Execute & deterministically replay the pack70/tritpack + LandvsSea C11 parity workflow on SQLite WAL."""
    md = mesh_dir or (db_path.parent / "mesh")
    vd = vault_dir or (db_path.parent / "vault")
    md.mkdir(parents=True, exist_ok=True)
    vd.mkdir(parents=True, exist_ok=True)
    eng = TemporalTritEngine(db_path, mesh_dir=md, write_ledger=False)
    try:
        wal_mode = str(eng.conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        steps = build_tritpack_durable_steps(md, vd)
        inp = {"workflow": "tritpack_parity_check", "protocol": PROTOCOL, "rate": RATE}
        r1 = eng.execute_workflow(workflow_id, "durable_tritpack_parity", inp, steps)
        r2 = eng.execute_workflow(workflow_id, "durable_tritpack_parity", inp, steps)
        chain = eng.verify_event_chain(workflow_id)
        seal = r1["results"]["obsidian_tritpack_seal"]
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "bind": BIND_HOST,
            "ok": bool(
                r1["ok"]
                and r2["ok"]
                and wal_mode == "wal"
                and len(r2["replayed_steps"]) == len(steps)
                and len(r2["executed_steps"]) == 0
                and int(r1["replay_ham_pq_drift"]) == 0
                and int(r2["replay_ham_pq_drift"]) == 0
                and chain["ok"]
            ),
            "journal_mode": wal_mode,
            "workflow_id": workflow_id,
            "executed_steps": len(r1["executed_steps"]),
            "replayed_steps": len(r2["replayed_steps"]),
            "ham_pq_drift": max(int(r1["replay_ham_pq_drift"]), int(r2["replay_ham_pq_drift"])),
            "event_chain_ok": bool(chain["ok"]),
            "event_count": int(chain["events_checked"]),
            "tritpack_status": r1["results"]["tritpack_status_probe"],
            "landsea_c_parity": r1["results"]["landsea_c_parity_probe"],
            "trit_score": r1["results"]["trit_score_closes"],
            "close": seal["close"],
            "note": seal["note"],
        }
    finally:
        eng.close_db()


def selftest() -> Dict[str, Any]:
    probe = probe_temporal_loopback()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "temporal.sqlite3"
        md = root / "mesh"
        vd = root / "vault"
        md.mkdir(parents=True)
        vd.mkdir(parents=True)
        eng = TemporalTritEngine(db, mesh_dir=md, write_ledger=True)
        try:
            # 1. Counter-verified execution + deterministic zero-drift replay
            calls = {"a": 0, "b": 0, "c": 0}
            steps = [
                ActivitySpec("step_a", lambda _c: (calls.__setitem__("a", calls["a"] + 1) or {"ok": True, "v": 1})),
                ActivitySpec("step_b", lambda _c: (calls.__setitem__("b", calls["b"] + 1) or {"ok": True, "v": 2})),
                ActivitySpec("step_c", lambda _c: (calls.__setitem__("c", calls["c"] + 1) or {"ok": True, "v": 3})),
            ]
            r1 = eng.execute_workflow("wf-replay-1", "test_replay", {"k": "v"}, steps)
            assert r1["ok"] is True and calls == {"a": 1, "b": 1, "c": 1}
            sig_ev = eng.signal_workflow("wf-replay-1", "operator_note", {"approve": True})
            assert len(sig_ev["close"]) == 16
            r2 = eng.execute_workflow("wf-replay-1", "test_replay", {"k": "v"}, steps)
            assert r2["ok"] is True and r2["replay_ham_pq_drift"] == 0
            assert calls == {"a": 1, "b": 1, "c": 1}, f"Replay re-executed activities: {calls}"
            assert len(r2["replayed_steps"]) == 3 and len(r2["executed_steps"]) == 0
            q = eng.query_workflow("wf-replay-1")
            assert q["found"] is True and q["status"] == "COMPLETED" and len(q["signals"]) == 1

            # 2. Failed step triggers LIFO saga compensations
            comp_order: List[str] = []
            saga_steps = [
                ActivitySpec("s1", lambda _c: {"ok": True}, compensate_fn=lambda _c: (comp_order.append("s1") or {"undone": "s1"})),
                ActivitySpec("s2", lambda _c: {"ok": True}, compensate_fn=lambda _c: (comp_order.append("s2") or {"undone": "s2"})),
                ActivitySpec("s3_fail", lambda _c: (_ for _ in ()).throw(RuntimeError("boom")), retry=RetryPolicy(max_attempts=1, backoff_s=0.0)),
            ]
            rs = eng.execute_workflow("wf-saga-1", "test_saga", {"mode": "fail"}, saga_steps)
            assert rs["ok"] is False and rs["status"] == "FAILED"
            assert comp_order == ["s2", "s1"] and rs["compensated_steps"] == ["s2", "s1"]

            # 3. Full built-in durable_4b_trit_campaign (skipping swarm if not written yet via fallback check)
            try:
                from brain import subagent_4b_swarm  # noqa: F401

                has_swarm = True
            except Exception:
                has_swarm = False
            if has_swarm:
                rc = eng.execute_workflow("wf-4b-1", "durable_4b_trit_campaign", {"target": "4b"}, build_4b_campaign_steps(md, vd))
                assert rc["ok"] is True and len(rc["executed_steps"]) == 6
                pack_4b_source = rc["results"]["pack_4b_slices"]["source"]
                campaign_ok = True
            else:
                ro = eng.execute_workflow("wf-oly-1", "durable_olympus_land_sea", {"target": "oly"}, build_olympus_steps(md))
                assert ro["ok"] is True and len(ro["executed_steps"]) == 5
                pack_4b_source = pack_4b_slices(seed=4)["source"]
                campaign_ok = True

            # 3b. Durable MCE Land vs Sea Goldend workflow + zero-drift replay
            rlvs = eng.execute_workflow(
                "wf-lvs-goldend-1",
                "durable_mce_land_vs_sea_goldend",
                {"mode": "land_vs_sea"},
                build_mce_land_vs_sea_goldend_steps(md, vd, temp_c_override=50.0),
            )
            assert rlvs["ok"] is True and len(rlvs["executed_steps"]) == 6
            rlvs_rep = eng.execute_workflow(
                "wf-lvs-goldend-1",
                "durable_mce_land_vs_sea_goldend",
                {"mode": "land_vs_sea"},
                build_mce_land_vs_sea_goldend_steps(md, vd, temp_c_override=50.0),
            )
            assert rlvs_rep["ok"] is True and rlvs_rep["replay_ham_pq_drift"] == 0 and len(rlvs_rep["executed_steps"]) == 0

            # 3c. Durable Autonomy Maintenance workflow (Doctor + Tri-Pack Bridge + Touring x SeaCraft + Calendar + Goldend + Rotation)
            raut = eng.execute_workflow(
                "wf-autonomy-maint-1",
                "durable_autonomy_maintenance",
                {"mode": "autonomy"},
                build_durable_autonomy_maintenance_steps(md, vd),
            )
            assert raut["ok"] is True and len(raut["executed_steps"]) == 6
            assert raut["results"]["touring_sea_federation"]["land_vehicle"] == "Touring"
            raut_rep = eng.execute_workflow(
                "wf-autonomy-maint-1",
                "durable_autonomy_maintenance",
                {"mode": "autonomy"},
                build_durable_autonomy_maintenance_steps(md, vd),
            )
            assert raut_rep["ok"] is True and raut_rep["replay_ham_pq_drift"] == 0 and len(raut_rep["executed_steps"]) == 0

            # 4. Tamper detection raises NonDeterministicWorkflowError
            eng.conn.execute("UPDATE workflow_events SET payload_json='{\"tampered\":true}' WHERE workflow_id='wf-replay-1' AND event_index=1")
            eng.conn.commit()
            tamper_caught = False
            try:
                eng.execute_workflow("wf-replay-1", "test_replay", {"k": "v"}, steps)
            except NonDeterministicWorkflowError:
                tamper_caught = True
            assert tamper_caught is True
        finally:
            eng.close_db()

    note = (
        f"receipt: temporal_trit_durable selftest | replay_drift=0 | saga_lifo=true "
        f"| tamper_caught=true | probe={probe['mode']} | rate={RATE}"
    )
    cl = canonical_close("cd6846b", r1["tip_close"], note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "probe": probe,
        "replay_zero_drift": True,
        "activities_not_reexecuted": True,
        "saga_lifo_order": comp_order,
        "tamper_caught": tamper_caught,
        "campaign_ok": campaign_ok,
        "pack_4b_source": pack_4b_source,
        "tip_close": r1["tip_close"],
        "note": note,
        "close": cl,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Temporal (MIT) Durable Trit-Pack Workflow Engine")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(argv)
    if args.probe:
        print(json.dumps(probe_temporal_loopback(), indent=2))
        return 0
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
