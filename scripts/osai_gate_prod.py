#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Local Flagstaff 6-vote AND gate derived across JuniorHome runtimes & deck port (127.0.0.1 only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "web3node") not in sys.path:
    sys.path.insert(0, str(ROOT / "web3node"))

from brain.gaia_bus import BIND_HOST, FLAGS, PROTOCOL, RATE  # noqa: E402
from deck_port import gate, log_note  # noqa: E402
from kernel.runtimes.orchestrator import session  # noqa: E402


def evaluate_osai_gate() -> dict:
    sess = session()
    row = log_note("osai gate")
    rt_names = {r.get("runtime") for r in sess.get("runtimes", [])}
    votes_map = {
        "v1_protocol": PROTOCOL == "goldend-osai-omega/1" and sess.get("protocol") == PROTOCOL,
        "v2_rate_005": abs(RATE - 0.05) < 1e-9,
        "v3_flags_locked": all(
            FLAGS[k] is False for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch", "ml_kem")
        ),
        "v4_loopback_127_only": BIND_HOST == "127.0.0.1" and row.get("bind") == "127.0.0.1",
        "v5_six_runtimes_ready": rt_names == {"vault", "media", "notes", "stock", "cad", "os"},
        "v6_deck_port_verified": bool(row.get("flagstaff")) and bool(row.get("analog_ok")),
    }
    passed = gate(list(votes_map.values()))
    return {"flagstaff": passed, "votes": votes_map, "row": row}


if __name__ == "__main__":
    out = evaluate_osai_gate()
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if out["flagstaff"] else 1)
