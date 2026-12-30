# SPDX-License-Identifier: MIT
"""ledger_pool — the active ledger pool (iteration 1).

Before this module, run outputs such as
web3node.inference_viewports existed only as paper
snapshots in reports: no ledger ingested them, the
data lake was a frozen historical extract, and the
quant feed was a seed string, not a pipe. This module
wires the pooling for real, inside the JuniorHome
clone, under goldend-osai-omega/1 semantics:

  ingest(payload) ->
    runs.jsonl       every run, sealed on a close
                     chain (sha256(prev||pack||note))
    lake.jsonl       one pooled row per run (scores,
                     viewports, paper_only as given)
    quant_feed.jsonl derived row for the quant brain
                     (arc_key + score triple)
    etched.jsonl     ONLY runs at composite >= 0.85
                     (the historical etch rule; below
                     threshold pools but never etches)

arc_key_16 follows goldend deferred.py:
sha256(canonical pack string)[:16]. When a payload
arrives carrying its own arc_key_16, the pool records
arc_verified honestly instead of assuming it.
Append-only JSONL. Stdlib only. Loopback era rules:
nothing is fetched, pulled, or sent anywhere.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ETCH_Q = 0.85
LEDGERS = ("runs", "lake", "quant_feed", "etched")


def _close(prev, pack, note):
    h = hashlib.sha256(f"{prev}|{pack}|{note}".encode())
    return h.hexdigest()[:16], h.hexdigest()


def arc_key_of(payload):
    pack = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(pack.encode()).hexdigest()[:16]


class LedgerPool:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        for name in LEDGERS:
            (self.root / f"{name}.jsonl").touch(exist_ok=True)
        self._tip = self._read_tip("runs")

    def _path(self, name):
        return self.root / f"{name}.jsonl"

    def _read_tip(self, name):
        lines = self._path(name).read_text().strip().splitlines()
        if not lines:
            return "0" * 16
        return json.loads(lines[-1])["close"]

    def _append(self, name, record):
        with self._path(name).open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def ingest(self, payload, ts=None):
        ts = time.time() if ts is None else ts
        pack = json.dumps(payload, sort_keys=True)
        arc = arc_key_of(payload)
        given = payload.get("arc_key_16")
        score = (payload.get("trit_pack_score") or {})
        composite = score.get("composite_score")
        note = f"ledger_pool ingest {payload.get('module', '?')}"
        close, close_256 = _close(self._tip, pack, note)
        record = {"ts": ts, "module": payload.get("module"),
                  "arc_key_16": arc,
                  "arc_given": given,
                  "arc_verified": (given == arc) if given else None,
                  "paper_only": payload.get("paper_only"),
                  "payload": payload,
                  "prev": self._tip, "close": close,
                  "close_256": close_256}
        self._append("runs", record)
        self._tip = close
        lake_row = {"ts": ts, "arc_key_16": arc,
                    "module": payload.get("module"),
                    "viewports": payload.get("viewports"),
                    "svd_removed": payload.get("svd_removed"),
                    "composite_score": composite,
                    "mean_ham_pq_coherence":
                        score.get("mean_ham_pq_coherence"),
                    "energy_density": score.get("energy_density"),
                    "paper_only": payload.get("paper_only")}
        self._append("lake", lake_row)
        quant_row = {"ts": ts, "arc_key_16": arc,
                     "composite_score": composite,
                     "mean_ham_pq_coherence":
                         score.get("mean_ham_pq_coherence"),
                     "energy_density": score.get("energy_density")}
        self._append("quant_feed", quant_row)
        etched = composite is not None and composite >= ETCH_Q
        if etched:
            self._append("etched", {**lake_row, "etch_q": ETCH_Q})
        return {"arc_key_16": arc, "arc_verified": record["arc_verified"],
                "close": close, "etched": etched,
                "pooled": ["runs", "lake", "quant_feed"]}

    def verify_chain(self):
        prev = "0" * 16
        n = 0
        for line in self._path("runs").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pack = json.dumps(r["payload"], sort_keys=True)
            note = f"ledger_pool ingest {r['module']}"
            close, _ = _close(prev, pack, note)
            if close != r["close"] or r["prev"] != prev:
                return {"ok": False, "at": n}
            prev = close
            n += 1
        return {"ok": True, "records": n, "tip": prev}

    def status(self):
        out = {}
        for name in LEDGERS:
            out[name] = sum(1 for ln in
                            self._path(name).read_text().splitlines()
                            if ln.strip())
        out["tip"] = self._tip
        out["etch_q"] = ETCH_Q
        return out


def default_root():
    """<clone>/data/ledgers — inside the JuniorHome
    clone an end user spins up. JUNIORHOME_LEDGER_ROOT
    overrides (tests, sandboxes)."""
    import os
    override = os.environ.get("JUNIORHOME_LEDGER_ROOT")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "data" / "ledgers"


if __name__ == "__main__":
    import sys
    pool = LedgerPool(default_root())
    if "--selftest" in sys.argv:
        demo = {"module": "web3node.inference_viewports",
                "viewports": ["rotations", "state", "phase",
                              "integrity", "match"],
                "svd_removed": True,
                "trit_pack_score": {"svd_removed": True,
                                    "mean_ham_pq_coherence": 0.5677,
                                    "energy_density": 0.6875,
                                    "composite_score": 0.6156},
                "paper_only": True,
                "arc_key_16": "637f2bd55fdede2f"}
        print(json.dumps(pool.ingest(demo), indent=2))
        print(json.dumps(pool.status(), indent=2))
        print(json.dumps(pool.verify_chain(), indent=2))
    else:
        print(json.dumps(pool.status(), indent=2))
