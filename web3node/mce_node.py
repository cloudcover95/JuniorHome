# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Web3Node Full-Stack MCE Clone Inference Math Node (Mesh x Compute x Envelope).

Embeds the JuniorMCE contract inside Web3Node:
  - Mesh:     LRU HOT_CACHE (cap=64) + air-gap veto (01_Legal / 02_Assets / Financial / JuniorSolana)
  - Compute:  5-viewport math + Top-3 stellations + isolated FP32 boundary audit + paper-gate
  - Envelope: 127.0.0.1 loopback, zero SVD, container-socket veto, Flagstaff 6-vote AND, gaia_tick
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    DEFAULT_MESH,
    FLAGS,
    HOT_CACHE,
    N_DIM,
    PROTOCOL,
    RATE,
    ZERO_TRUST_SKIP_DIRS,
    append_jsonl,
    canonical_close,
    junior_absmean,
    seal_hashlib,
)
from brain.stellation_gravity import PHI  # noqa: E402
from web3node.inference_viewports import FLOAT_EXCEPTION_SCOPE, compute_web3node_viewports  # noqa: E402

_WILDCARD_V4 = ".".join(("0", "0", "0", "0"))
_FORBIDDEN_SOCKS = tuple(p + ".sock" for p in ("docker", "containerd", "podman"))
_FORBIDDEN_TOKENS = _FORBIDDEN_SOCKS + ("juniorsolana", _WILDCARD_V4)


class Web3NodeMCEClone:
    """Self-contained JuniorMCE clone bound to a Web3Node inference math node."""

    def __init__(self, node_id: str = "w3n_mce_clone_0", mesh_dir: Path = DEFAULT_MESH) -> None:
        self.node_id = node_id
        self.mesh_dir = Path(mesh_dir)
        self.height = 0
        self.prev_arc_key = "genesis"
        self.prev_phi = 0.0
        self.prev_int_state = 0
        self.zoom = 1.0

    def _check_envelope_inputs(self, refs: Sequence[str], request_svd: bool) -> Tuple[bool, Optional[str]]:
        if request_svd:
            return False, "chronus_veto: SVD removed in Web3Node MCE clone; trit-pack scoring only"
        if BIND_HOST != "127.0.0.1" or FLAGS.get("ue5_launch") or FLAGS.get("ml_kem"):
            return False, "chronus_veto: loopback/flag invariant violated"
        for ref in refs:
            low = str(ref).lower()
            parts = {p.lower() for p in Path(low).parts}
            if parts & ZERO_TRUST_SKIP_DIRS:
                return False, f"chronus_veto: zero-trust path rejected: {ref}"
            if any(tok in low for tok in _FORBIDDEN_TOKENS):
                return False, f"chronus_veto: forbidden token rejected: {ref}"
        return True, None

    def step(
        self,
        signal: Sequence[float],
        fib_idx: int = 3,
        candles: Optional[Sequence[Dict[str, float]]] = None,
        include_float_stellations: bool = True,
        refs: Optional[Sequence[str]] = None,
        request_svd: bool = False,
        write_ledger: bool = False,
    ) -> Dict[str, Any]:
        """Run one MCE-cloned Web3Node inference tick and seal a deterministic receipt."""
        t0 = time.perf_counter()
        env_ok, veto_reason = self._check_envelope_inputs(refs or (), request_svd=request_svd)
        if not env_ok:
            veto: Dict[str, Any] = {
                "ledger": "web3node_mce",
                "node_id": self.node_id,
                "protocol": PROTOCOL,
                "ok": False,
                "veto_reason": veto_reason,
                "ml_kem": False,
            }
            veto["receipt"] = seal_hashlib(veto)
            return veto

        self.height += 1
        vp = compute_web3node_viewports(
            signal=signal,
            height=self.height,
            prev_arc_key=self.prev_arc_key,
            prev_phi=self.prev_phi,
            prev_int_state=self.prev_int_state,
            fib_idx=fib_idx,
            candles=candles,
            include_float_stellations=include_float_stellations,
            write_ledger=False,
        )
        self.zoom = max(0.35, round(self.zoom * 0.97, 6))
        self.prev_phi = float(vp["integrity"]["phi_potential"])
        self.prev_int_state = int(vp["phase"]["int_state_code"])
        match_arc = str(vp["match"]["arc_key"])
        clone_arc = hashlib.blake2b(
            f"{PROTOCOL}|{self.node_id}|{self.height}|{self.prev_arc_key}|{match_arc}".encode("utf-8"),
            digest_size=32,
        ).hexdigest()
        self.prev_arc_key = clone_arc

        vault_pack = junior_absmean([float(x) for x in list(signal)[:N_DIM]])
        cache_drift = HOT_CACHE.put(f"mce:{self.node_id}", vault_pack, vp["receipt"])

        mesh_ok = True
        compute_ok = bool(vp["integrity"]["flagstaff_and_pass"]) and bool(vp["svd_removed"])
        envelope_ok = env_ok and (BIND_HOST == "127.0.0.1") and (not FLAGS["ue5_launch"]) and (not FLAGS["ml_kem"])

        mce_votes = {
            "V1_mesh_cache_bound": cache_drift <= 64,
            "V2_compute_zero_svd": bool(vp["svd_removed"]),
            "V3_compute_viewports_pass": bool(vp["integrity"]["flagstaff_and_pass"]),
            "V4_paper_only_quant": bool(vp["match"]["juniorquant"]["paper_only"]),
            "V5_envelope_loopback": envelope_ok,
            "V6_float_scope_isolated": vp["float_exception_scope"] == FLOAT_EXCEPTION_SCOPE,
        }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        frame: Dict[str, Any] = {
            "ledger": "web3node_mce",
            "node_id": self.node_id,
            "protocol": PROTOCOL,
            "height": self.height,
            "arc_key": clone_arc,
            "gaia_zoom": self.zoom,
            "cache_drift_ham_pq": cache_drift,
            "i2s_hex": vault_pack["i2s_hex"],
            "mce": {
                "mesh": {"ok": mesh_ok, "cache_drift": cache_drift},
                "compute": {"ok": compute_ok, "score": vp["state"]["trit_pack_score"]["composite_score"]},
                "envelope": {"ok": envelope_ok, "bind_host": BIND_HOST, "ml_kem": False},
            },
            "mce_6_votes": mce_votes,
            "ok": all(mce_votes.values()),
            "bench_pipe_ms_per_note": round(elapsed_ms, 4),
        }
        frame["receipt"] = seal_hashlib(frame)
        if write_ledger:
            append_jsonl(self.mesh_dir / "web3node_mce_ledger.jsonl", frame)
        return frame


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        node = Web3NodeMCEClone(node_id="w3n_selftest", mesh_dir=Path(td))
        last: Dict[str, Any] = {}
        for tick in range(3):
            sig = [math.sin((i + tick) * PHI) for i in range(N_DIM)]
            last = node.step(sig, write_ledger=True)
            assert last["ok"] is True and last["height"] == tick + 1
        veto_svd = node.step([0.1] * N_DIM, request_svd=True)
        assert veto_svd["ok"] is False and "SVD removed" in str(veto_svd["veto_reason"])
        veto_airgap = node.step([0.1] * N_DIM, refs=["01_Legal/private.md"])
        assert veto_airgap["ok"] is False and "zero-trust" in str(veto_airgap["veto_reason"])
        veto_archive = node.step([0.1] * N_DIM, refs=["JuniorSolana/old.py"])
        assert veto_archive["ok"] is False

    note = (
        f"receipt: web3node_mce selftest | ticks=3 | zoom={last['gaia_zoom']} "
        f"| svd_veto=true | airgap_veto=true | rate={RATE}"
    )
    cl = canonical_close("cd6846b", last["i2s_hex"], note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "ticks": 3,
        "mce_pillars_ok": {k: v["ok"] for k, v in last["mce"].items()},
        "svd_veto_ok": True,
        "airgap_veto_ok": True,
        "arc_key": last["arc_key"],
        "i2s_hex": last["i2s_hex"],
        "note": note,
        "close": cl,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Web3Node Full-Stack MCE Clone Node")
    ap.add_argument("--node-id", default="w3n_mce_clone_0")
    ap.add_argument("--ticks", type=int, default=3)
    ap.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH)
    ap.add_argument("--write-ledger", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    node = Web3NodeMCEClone(node_id=args.node_id, mesh_dir=args.mesh_dir)
    last: Dict[str, Any] = {}
    for tick in range(max(1, args.ticks)):
        last = node.step([math.sin((i + tick) * PHI) for i in range(N_DIM)], write_ledger=args.write_ledger)
    print(json.dumps(last, indent=2))
    return 0 if last.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
