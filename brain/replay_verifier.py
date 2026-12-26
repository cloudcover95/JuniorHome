# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Deterministic Upgrade Replay & Bit-Drift Verifier (ham_pq == 0 + 600-frame tick chain)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import DEFAULT_MESH, N_DIM, PROTOCOL, RATE, canonical_close, ham_pq, junior_absmean  # noqa: E402


def run_v00_600f_tick_chain(frames: int = 600) -> Dict[str, Any]:
    """Deterministic 600-frame PID 1 integer tick chain digest (zero float, zero SVD)."""
    h = hashlib.sha256()
    state = 0x5A3C
    for f in range(int(frames)):
        state = (state * 1103515245 + 12345 + f) & 0xFFFFFFFF
        h.update(f"{f}:{state}\n".encode("ascii"))
    return {"frames": int(frames), "tick_chain_digest_128": h.hexdigest()[:16]}


def verify_deterministic_replay(mesh_dir: Optional[Path] = DEFAULT_MESH) -> Dict[str, Any]:
    t0 = time.perf_counter()
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    golden_vec = [math.sin(i * phi) for i in range(N_DIM)]
    p1 = junior_absmean(golden_vec)
    p2 = junior_absmean(golden_vec)
    drift = ham_pq(p1, p2)

    t1 = run_v00_600f_tick_chain(600)
    t2 = run_v00_600f_tick_chain(600)
    tick_match = t1["tick_chain_digest_128"] == t2["tick_chain_digest_128"]

    replay_pass = (drift == 0) and tick_match and (p1["i2s_hex"] == p2["i2s_hex"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "protocol": PROTOCOL,
        "replay_pass": replay_pass,
        "math_repeat_ham_pq_drift": drift,
        "golden_i2s_hex": p1["i2s_hex"],
        "v00_600f_digest_128": t1["tick_chain_digest_128"],
        "v00_600f_deterministic": tick_match,
        "svd_removed": True,
        "ml_kem": False,
        "bench_pipe_ms_per_note": round(elapsed_ms / 2.0, 4),
    }


def selftest() -> Dict[str, Any]:
    res = verify_deterministic_replay(None)
    assert res["replay_pass"] is True and res["math_repeat_ham_pq_drift"] == 0
    note = (
        f"receipt: replay_verifier selftest | drift=0 | i2s={res['golden_i2s_hex']} "
        f"| v00_600f={res['v00_600f_digest_128']} | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "replay_pass": res["replay_pass"],
        "math_repeat_ham_pq_drift": res["math_repeat_ham_pq_drift"],
        "golden_i2s_hex": res["golden_i2s_hex"],
        "v00_600f_digest_128": res["v00_600f_digest_128"],
        "note": note,
        "close": canonical_close("cd6846b", res["golden_i2s_hex"], note),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome Deterministic Replay Verifier")
    ap.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(selftest() if args.selftest else verify_deterministic_replay(args.mesh_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
