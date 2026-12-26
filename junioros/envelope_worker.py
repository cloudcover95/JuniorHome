#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""AHome Iteration 15 — Isolated Envelope Worker & Hash-Chained Ledger Rotation.

Provides:
  1. `run_isolated_compute_head()`: Spawns a confined child Python worker with sanitized
     environment variables (zero tokens/keys leaked), `OMP_NUM_THREADS=1`, POSIX `resource`
     rlimits (`RLIMIT_NOFILE`, `RLIMIT_CPU`), strict wall-clock timeout, and governor
     state admission check (`NOMINAL` / `THERMAL_GUARD` / `LOW_POWER_SURVIVAL`).
  2. `rotate_gaia_ledger_if_needed()` & `verify_rotated_ledger_chain()`: Bounded JSONL
     ledger rotation preserving `prev` -> `close` hash continuity across rotated segments.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    canonical_close,
    junior_absmean,
    text_to_fieldcore_vec,
)
from junioros.thermal_power_governor import ENVELOPE_PROFILES  # noqa: E402

SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "TMPDIR", "HOME", "USER", "SYSTEMROOT")

_CHILD_ENTRY = """
import importlib, json, resource, sys
payload = json.loads(sys.stdin.read())
nofile = int(payload.get("nofile_soft", 256))
try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(nofile, hard), hard))
except Exception:
    pass
try:
    cpu_lim = int(payload.get("cpu_seconds", 15))
    soft_c, hard_c = resource.getrlimit(resource.RLIMIT_CPU)
    target_c = cpu_lim if hard_c < 0 else min(cpu_lim, hard_c)
    resource.setrlimit(resource.RLIMIT_CPU, (target_c, hard_c))
except Exception:
    pass
mod = importlib.import_module(payload["module"])
fn = getattr(mod, payload["callable"])
res = fn(*payload.get("args", []), **payload.get("kwargs", {}))
sys.stdout.write(json.dumps({"ok": True, "result": res}))
"""


def build_sanitized_worker_env(extra_pythonpath: Optional[Path] = None) -> Dict[str, str]:
    """Strip ambient tokens, proxy vars, and cloud keys from child worker environment."""
    env: Dict[str, str] = {}
    for k in SAFE_ENV_KEYS:
        v = os.environ.get(k)
        if v:
            env[k] = v
    env["OMP_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["JUNIOR_SVD"] = "0"
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    py_root = str(extra_pythonpath or REPO_ROOT)
    env["PYTHONPATH"] = py_root
    return env


def run_isolated_compute_head(
    head_id: str,
    module_name: str,
    callable_name: str = "selftest",
    args: Optional[List[Any]] = None,
    kwargs: Optional[Dict[str, Any]] = None,
    governor_state: str = "NOMINAL",
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Execute an admitted ComputeHead inside a resource-confined child process."""
    t0 = time.perf_counter()
    prof = ENVELOPE_PROFILES.get(governor_state)
    if prof is None:
        return {"ok": False, "error": f"unknown_governor_state:{governor_state}"}
    if head_id not in prof["allowed_heads"]:
        return {
            "ok": False,
            "admitted": False,
            "governor_state": governor_state,
            "head_id": head_id,
            "reason": f"head_shed_under_{governor_state.lower()}",
        }

    req = {
        "module": module_name,
        "callable": callable_name,
        "args": list(args or []),
        "kwargs": dict(kwargs or {}),
        "nofile_soft": 128 if governor_state != "NOMINAL" else 256,
        "cpu_seconds": max(2, int(math.ceil(timeout_s))) if "math" in globals() else max(2, int(timeout_s) + 1),
    }
    env = build_sanitized_worker_env(REPO_ROOT)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD_ENTRY],
            input=json.dumps(req),
            text=True,
            capture_output=True,
            env=env,
            cwd=str(REPO_ROOT),
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "admitted": True,
            "governor_state": governor_state,
            "head_id": head_id,
            "error": "worker_timeout_expired",
        }

    if proc.returncode != 0:
        return {
            "ok": False,
            "admitted": True,
            "governor_state": governor_state,
            "head_id": head_id,
            "returncode": proc.returncode,
            "error": proc.stderr.strip()[-400:],
        }

    out = json.loads(proc.stdout.strip().splitlines()[-1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": bool(out.get("ok")),
        "admitted": True,
        "protocol": PROTOCOL,
        "bind_host": BIND_HOST,
        "governor_state": governor_state,
        "head_id": head_id,
        "elapsed_ms": round(elapsed_ms, 3),
        "result": out.get("result"),
    }


def append_chained_ledger_row(ledger_path: Path, note: str, pack_hex: str = "24", prev_seed: str = "0" * 16) -> Dict[str, Any]:
    """Append a prev->close chained JSONL row to `ledger_path`."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    prev = prev_seed
    if ledger_path.is_file():
        lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            prev = str(json.loads(lines[-1])["close"])
    close = canonical_close(prev, pack_hex, note)
    row = {"protocol": PROTOCOL, "rate": RATE, "prev": prev, "pack_hex": pack_hex, "note": note, "close": close}
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def rotate_gaia_ledger_if_needed(ledger_path: Path, max_bytes: int = 1024, segment_index: int = 1) -> Dict[str, Any]:
    """Rotate `ledger_path` to deterministic `.segNNNN.jsonl.gz` while seeding next file with tip close."""
    if not ledger_path.is_file() or ledger_path.stat().st_size <= max_bytes:
        return {"rotated": False, "active_path": str(ledger_path)}

    raw = ledger_path.read_bytes()
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    tip_close = str(json.loads(lines[-1])["close"])
    gz_path = ledger_path.with_name(f"{ledger_path.stem}.seg{segment_index:04d}.jsonl.gz")
    with gz_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
            gz.write(raw)

    anchor_note = f"receipt: ledger_rotation_anchor seg={segment_index:04d} prev_tip={tip_close}"
    anchor_close = canonical_close(tip_close, "24", anchor_note)
    anchor_row = {
        "protocol": PROTOCOL,
        "rate": RATE,
        "prev": tip_close,
        "pack_hex": "24",
        "note": anchor_note,
        "close": anchor_close,
        "segment_anchor": segment_index,
    }
    ledger_path.write_text(json.dumps(anchor_row, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "rotated": True,
        "archive_path": str(gz_path),
        "archived_rows": len(lines),
        "bridge_prev_tip": tip_close,
        "active_tip": anchor_close,
    }


def verify_rotated_ledger_chain(archive_gz: Path, active_jsonl: Path, genesis: str = "0" * 16) -> Dict[str, Any]:
    """Verify uninterrupted `prev -> close` continuity across compressed archive + active JSONL."""
    with gzip.open(archive_gz, "rt", encoding="utf-8") as gz:
        arch_rows = [json.loads(ln) for ln in gz if ln.strip()]
    act_rows = [json.loads(ln) for ln in active_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_rows = arch_rows + act_rows
    cur = genesis
    for idx, row in enumerate(all_rows):
        exp = canonical_close(cur, str(row["pack_hex"]), str(row["note"]))
        if row.get("prev") != cur or row.get("close") != exp:
            return {"ok": False, "bad_index": idx, "rows_checked": len(all_rows)}
        cur = exp
    return {"ok": True, "rows_checked": len(all_rows), "tip_close": cur}


def selftest() -> Dict[str, Any]:
    # 1. Admitted isolated worker runs cleanly with stripped secrets
    os.environ["_JC_TEMP_SECRET_TEST"] = "must_not_leak"
    try:
        senv = build_sanitized_worker_env()
        assert "_JC_TEMP_SECRET_TEST" not in senv and senv["JUNIOR_SVD"] == "0"
    finally:
        os.environ.pop("_JC_TEMP_SECRET_TEST", None)

    ok_run = run_isolated_compute_head(
        head_id="i2sd_packer",
        module_name="ports.trit_gates",
        callable_name="gaia_receipt",
        governor_state="NOMINAL",
    )
    assert ok_run["ok"] is True and ok_run["admitted"] is True
    assert len(ok_run["result"]["close"]) == 16

    # 2. Shed head under LOW_POWER_SURVIVAL is rejected before fork
    shed_run = run_isolated_compute_head(
        head_id="cad_headless",
        module_name="ports.trit_gates",
        callable_name="gaia_receipt",
        governor_state="LOW_POWER_SURVIVAL",
    )
    assert shed_run["ok"] is False and shed_run["admitted"] is False

    # 3. Chained JSONL rotation preserves cross-segment prev->close continuity
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "gaia_envelope.jsonl"
        for i in range(12):
            append_chained_ledger_row(lp, f"receipt: envelope_tick seq={i:03d} rate=0.05")
        rot = rotate_gaia_ledger_if_needed(lp, max_bytes=400, segment_index=1)
        assert rot["rotated"] is True
        append_chained_ledger_row(lp, "receipt: post_rotation_tick seq=012 rate=0.05")
        ver = verify_rotated_ledger_chain(Path(rot["archive_path"]), lp)
        assert ver["ok"] is True and ver["rows_checked"] == 14

    pk = junior_absmean(text_to_fieldcore_vec("envelope_worker isolated rlimit rotation"))
    note = (
        f"receipt: envelope_worker selftest | isolated_ok=true | survival_shed=true "
        f"| rotated_rows={ver['rows_checked']} | tip={ver['tip_close']} | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "bind_host": BIND_HOST,
        "flags": {k: FLAGS[k] for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch")},
        "isolated_head_close": ok_run["result"]["close"],
        "survival_shed_verified": True,
        "rotated_chain_verified": True,
        "rotated_tip_close": ver["tip_close"],
        "note": note,
        "close": canonical_close(ver["tip_close"], pk["i2s_hex"], note),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorOS Isolated Envelope Worker & Ledger Rotator")
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args(argv)
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
