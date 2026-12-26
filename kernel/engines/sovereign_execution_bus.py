#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""SovereignExecutionBus: Decoupled Sub-2-Bit Compute Ring vs Batched Ledger Consensus.

Implements §3-§4 of `sovJuniorHome_techreportupv00001.txt` under JuniorHome storage rules
(`juniorcloud-stack.md`: JSONL + SQLite WAL only; `parquet=False` hard-locked):
  - Fast Compute Lane (`submit_compute`): In-memory bounded ring buffer (`cap=256`) packs
    tensors via Winsor-P95 -> `junior_absmean` -> `I2_S` with zero disk/consensus stall.
  - Consensus Flush Lane (`flush_consensus_batch`): Drains queued frames in one atomic
    SQLite WAL transaction + close-chained `~/.juniorhome/gaia_mesh/*.jsonl` append.
"""
from __future__ import annotations

from collections import deque
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


class SovereignExecutionBus:
    """Decouples sub-millisecond I2_S tensor compute from batched cryptographic consensus."""

    def __init__(
        self,
        mesh_dir: Optional[Path] = None,
        db_path: Optional[Path] = None,
        ring_cap: int = 256,
        prev_tip: str = "6bcc5991f8dd432f",
    ) -> None:
        self.mesh_dir = Path(mesh_dir) if mesh_dir is not None else DEFAULT_MESH
        self.db_path = Path(db_path) if db_path is not None else None
        self.ring_cap = max(8, int(ring_cap))
        self.compute_ring: Deque[Dict[str, Any]] = deque(maxlen=self.ring_cap)
        self.tip_close = prev_tip
        self.last_packed: Optional[Dict[str, Any]] = None
        self.total_submitted = 0
        self.total_flushed = 0

    def submit_compute(
        self,
        topic: str,
        tensor_or_text: Any,
        runtime: str = "os",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Zero-disk-I/O compute submission into the RAM I2_S ring buffer."""
        t0 = time.perf_counter()
        if isinstance(tensor_or_text, (list, tuple)):
            vec = [float(x) for x in tensor_or_text]
        else:
            vec = text_to_fieldcore_vec(str(tensor_or_text), dim=N_DIM)
        pk = junior_absmean(vec, winsor_p95=True)
        drift = ham_pq(self.last_packed, pk) if self.last_packed is not None else 0
        self.last_packed = pk
        self.total_submitted += 1
        frame = {
            "seq": self.total_submitted,
            "ts": round(time.time(), 6),
            "topic": topic,
            "runtime": runtime,
            "i2s_hex": pk["i2s_hex"],
            "active_trits": pk["active"],
            "ham_pq_delta": drift,
            "metadata": dict(metadata or {}),
            "compute_us": round((time.perf_counter() - t0) * 1e6, 2),
        }
        self.compute_ring.append(frame)
        return frame

    def flush_consensus_batch(self, max_items: int = 64, write_ledger: bool = True) -> Dict[str, Any]:
        """Drain up to `max_items` frames and commit one batched close-chained consensus seal."""
        t0 = time.perf_counter()
        batch: List[Dict[str, Any]] = []
        while self.compute_ring and len(batch) < max(1, int(max_items)):
            batch.append(self.compute_ring.popleft())

        if not batch:
            return {
                "ok": True,
                "protocol": PROTOCOL,
                "flushed": 0,
                "pending": len(self.compute_ring),
                "tip_close": self.tip_close,
                "parquet": False,
            }

        chained_closes: List[str] = []
        for item in batch:
            note = f"bus:{item['runtime']}:{item['topic']}:seq={item['seq']}"
            self.tip_close = canonical_close(self.tip_close, item["i2s_hex"], note)
            item["close"] = self.tip_close
            chained_closes.append(self.tip_close)

        self.total_flushed += len(batch)
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path))
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS bus_consensus ("
                    "seq INTEGER PRIMARY KEY, topic TEXT, runtime TEXT, i2s_hex TEXT, close TEXT, payload_json TEXT)"
                )
                conn.executemany(
                    "INSERT OR REPLACE INTO bus_consensus (seq, topic, runtime, i2s_hex, close, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (it["seq"], it["topic"], it["runtime"], it["i2s_hex"], it["close"], json.dumps(it, sort_keys=True))
                        for it in batch
                    ],
                )
                conn.commit()
            finally:
                conn.close()

        summary: Dict[str, Any] = {
            "ledger": "pipeline_runs",
            "op": "sovereign_execution_bus_flush",
            "protocol": PROTOCOL,
            "bind_host": BIND_HOST,
            "rate": RATE,
            "parquet": False,
            "flushed": len(batch),
            "pending": len(self.compute_ring),
            "first_seq": batch[0]["seq"],
            "last_seq": batch[-1]["seq"],
            "tip_close": self.tip_close,
            "flush_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }
        summary["receipt"] = seal_hashlib(summary)
        if write_ledger:
            append_jsonl(self.mesh_dir / "pipeline_runs_ledger.jsonl", summary)
        return summary


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bus = SovereignExecutionBus(mesh_dir=root / "mesh", db_path=root / "bus.sqlite3", ring_cap=32)
        f1 = bus.submit_compute("manifold_fold", [0.4, -0.9, 1.2, 0.0, -0.7, 0.8, 0.1, -0.3] * 4, runtime="os")
        f2 = bus.submit_compute("vision_zoom_tag", "story_zoom_tag:@cloudcover95", runtime="media")
        f3 = bus.submit_compute("stock_paper_atml", [0.2, 0.5, -0.6, 0.9] * 8, runtime="stock")
        assert len(bus.compute_ring) == 3 and f1["compute_us"] >= 0.0
        assert not (root / "mesh" / "pipeline_runs_ledger.jsonl").exists(), "Compute lane must not touch disk before flush"

        flushed = bus.flush_consensus_batch(max_items=16, write_ledger=True)
        assert flushed["flushed"] == 3 and flushed["pending"] == 0 and flushed["parquet"] is False
        assert flushed["receipt"]["ml_kem"] is False
        assert (root / "mesh" / "pipeline_runs_ledger.jsonl").is_file()
        assert (root / "bus.sqlite3").is_file()

    note = (
        f"receipt: sovereign_execution_bus selftest | submitted={bus.total_submitted} "
        f"| flushed={bus.total_flushed} | parquet=false | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "submitted": bus.total_submitted,
        "flushed": bus.total_flushed,
        "parquet": False,
        "tip_close": bus.tip_close,
        "note": note,
        "close": canonical_close(bus.tip_close, f3["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
