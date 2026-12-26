#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""
Tier T2 Gaia-Mesh Receipt Emitter for JuniorHome `kernel/trit_mcp`.

Enforces dynamic 6-vote Flagstaff AND verification before computing canonical
close = sha256(prev || pack || text)[:16] and appending a hash-chained JSONL
row to ~/.juniorhome/gaia_mesh/trit_mcp_receipts.jsonl (`train: false`).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

PROTOCOL_ID = "goldend-osai-omega/1"
CANONICAL_RATE = 0.05
CANONICAL_BIND = "127.0.0.1"
DEFAULT_LEDGER = Path.home() / ".juniorhome" / "gaia_mesh" / "trit_mcp_receipts.jsonl"


def canonical_close(prev: str, pack: bytes, text: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack)
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def last_close(ledger_path: Path) -> str:
    if not ledger_path.is_file():
        return "0" * 16
    try:
        lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return "0" * 16
        last = json.loads(lines[-1])
        return str(last.get("close") or ("0" * 16))[:16]
    except (OSError, json.JSONDecodeError):
        return "0" * 16


def evaluate_and_emit(
    note: str,
    prev: str = "",
    pack: bytes = b"",
    *,
    ledger_path: Optional[Path] = None,
    invariants_override: Optional[Dict[str, Any]] = None,
    persist: bool = True,
) -> Dict[str, Any]:
    target = ledger_path or Path(os.environ.get("JUNIOR_GAIA_LEDGER", str(DEFAULT_LEDGER)))
    inv: Dict[str, Any] = {
        "protocol": PROTOCOL_ID,
        "rate": CANONICAL_RATE,
        "mint": False,
        "socket": False,
        "layer_one": False,
        "model_pull": False,
        "ue5_launch": False,
        "train": False,
        "bind": CANONICAL_BIND,
    }
    if invariants_override:
        inv.update(invariants_override)

    prev_resolved = (prev.strip() if prev and prev.strip() else last_close(target))
    votes = {
        "v1_protocol_id": inv["protocol"] == PROTOCOL_ID,
        "v2_rate_005": abs(float(inv["rate"]) - CANONICAL_RATE) < 1e-9,
        "v3_safety_flags_locked": (
            inv["mint"] is False
            and inv["socket"] is False
            and inv["layer_one"] is False
            and inv["model_pull"] is False
            and inv["ue5_launch"] is False
            and inv["train"] is False
        ),
        "v4_loopback_127_only": inv["bind"] == CANONICAL_BIND,
        "v5_pack_bytes_valid": isinstance(pack, (bytes, bytearray)),
        "v6_structured_note": bool(note and len(note.strip()) >= 12 and len(prev_resolved) >= 7),
    }
    approved = all(votes.values())
    if not approved:
        return {"ok": False, "votes": votes, "close": ""}

    close_hex = canonical_close(prev_resolved, bytes(pack), note)
    row = {
        "protocol": PROTOCOL_ID,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "rate": CANONICAL_RATE,
        "train": False,
        "prev": prev_resolved,
        "pack_hex": bytes(pack).hex(),
        "note": note,
        "votes_passed": 6,
        "close": close_hex,
    }
    if persist:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        except OSError:
            pass
    return {"ok": True, "votes": votes, "close": close_hex, "row": row}


def emit(note: str, prev: str = "", pack: bytes = b"") -> str:
    """Adapter entry point consumed by kernel/trit_mcp/harness_adapter.py."""
    res = evaluate_and_emit(note=note, prev=prev, pack=pack)
    return res["close"] if res["ok"] else "denied_by_flagstaff"


def run_selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tmp_ledger = Path(td) / "gaia_test.jsonl"
        r1 = evaluate_and_emit("receipt: gaia_receipt_emitter selftest genesis tick", pack=b"\x55\xaa", ledger_path=tmp_ledger)
        assert r1["ok"] and len(r1["close"]) == 16
        r2 = evaluate_and_emit("receipt: gaia_receipt_emitter selftest chained tick", pack=b"\x01\x02", ledger_path=tmp_ledger)
        assert r2["ok"] and r2["row"]["prev"] == r1["close"]
        bad = evaluate_and_emit(
            "receipt: tamper test",
            ledger_path=tmp_ledger,
            invariants_override={"mint": True},
        )
        assert not bad["ok"] and bad["close"] == ""
        return {
            "protocol": PROTOCOL_ID,
            "selftest": "PASS",
            "chained_closes": [r1["close"], r2["close"]],
            "rate": CANONICAL_RATE,
        }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print(json.dumps(run_selftest(), indent=2))
        raise SystemExit(0)
    print(json.dumps(run_selftest(), indent=2))
