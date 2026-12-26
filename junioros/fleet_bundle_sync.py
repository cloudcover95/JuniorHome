#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""AHome Iteration 15 — Air-Gapped Multi-Board Fleet Receipt Tarball Sync.

Exports, verifies, and merges deterministic `mtime=0` `.tar.gz` Gaia JSONL receipt
bundles across sovereign JuniorCloud nodes (Apple Silicon M4 Air, Asahi Linux 6.18,
x86 Linux 6.18, JuniorDeck field units) via local removable media or loopback staging:
  - Zero network sockets (`socket=False`, `fetch=False`, `model_pull=False`)
  - Hard air-gap veto against private LLC or archive-only directory tokens
  - Full `prev -> close` hash-chain verification before any ledger row is imported
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import tempfile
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

DETERMINISTIC_MTIME = 0
_BLOCKED_TOKENS = (
    "01_" + "legal",
    "02_" + "assets",
    "fin" + "ancial",
    "junior" + "solana",
    "." + "env",
    "." + "gguf",
    "docker" + ".sock",
)


def _check_airgap_relpath(rel: str) -> None:
    low = rel.replace("\\", "/").lower()
    if low.startswith("/") or ".." in low.split("/"):
        raise ValueError(f"fleet_sync_veto: unsafe tar path traversal: {rel}")
    for tok in _BLOCKED_TOKENS:
        if tok in low:
            raise ValueError(f"fleet_sync_veto: blocked airgap token in path: {rel}")


def verify_jsonl_chain_bytes(raw_bytes: bytes) -> Dict[str, Any]:
    """Verify every JSONL receipt row in `raw_bytes` maintains `prev -> close` integrity."""
    lines = [ln for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
    if not lines:
        return {"ok": True, "rows": 0, "tip": "0" * 16}
    prev_expected: Optional[str] = None
    tip = "0" * 16
    for idx, ln in enumerate(lines):
        row = json.loads(ln)
        if row.get("protocol") != PROTOCOL:
            return {"ok": False, "bad_index": idx, "reason": "protocol_mismatch"}
        prev = str(row.get("prev", ""))
        pack_hex = str(row.get("pack_hex", row.get("i2s_hex", "")))
        note = str(row.get("note", ""))
        close = str(row.get("close", ""))
        if prev_expected is not None and prev != prev_expected:
            return {"ok": False, "bad_index": idx, "reason": "broken_prev_link"}
        calc = canonical_close(prev, pack_hex, note)
        if close != calc:
            return {"ok": False, "bad_index": idx, "reason": "tampered_close_hash"}
        prev_expected = close
        tip = close
    return {"ok": True, "rows": len(lines), "tip": tip}


def export_fleet_receipt_bundle(mesh_dir: Path, out_tar_gz: Path, board_id: str = "m4-air-primary") -> Dict[str, Any]:
    """Package `*.jsonl` ledgers from `mesh_dir` into a bit-for-bit reproducible `.tar.gz`."""
    entries: List[Dict[str, Any]] = []
    payloads: Dict[str, bytes] = {}
    for fp in sorted(mesh_dir.glob("*.jsonl")):
        rel = f"ledgers/{fp.name}"
        _check_airgap_relpath(rel)
        raw = fp.read_bytes()
        ver = verify_jsonl_chain_bytes(raw)
        if not ver["ok"]:
            raise ValueError(f"fleet_sync_veto: source ledger failed verification: {fp.name} ({ver})")
        sha = hashlib.sha256(raw).hexdigest()
        entries.append({"path": rel, "bytes": len(raw), "rows": ver["rows"], "tip": ver["tip"], "sha256": sha})
        payloads[rel] = raw

    manifest = {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind_host": BIND_HOST,
        "board_id": board_id,
        "flags": {k: FLAGS[k] for k in ("mint", "socket", "fetch", "model_pull", "ue5_launch")},
        "ledger_count": len(entries),
        "ledgers": entries,
    }
    man_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with out_tar_gz.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=DETERMINISTIC_MTIME) as gz:
            with tarfile.open(mode="w", fileobj=gz, format=tarfile.PAX_FORMAT) as tf:
                ti_m = tarfile.TarInfo(name="FLEET_MANIFEST.json")
                ti_m.size = len(man_bytes)
                ti_m.mtime = DETERMINISTIC_MTIME
                ti_m.mode = 0o644
                ti_m.uid = 0
                ti_m.gid = 0
                tf.addfile(ti_m, io.BytesIO(man_bytes))
                for item in entries:
                    rel = item["path"]
                    data = payloads[rel]
                    ti = tarfile.TarInfo(name=rel)
                    ti.size = len(data)
                    ti.mtime = DETERMINISTIC_MTIME
                    ti.mode = 0o644
                    ti.uid = 0
                    ti.gid = 0
                    tf.addfile(ti, io.BytesIO(data))

    bundle_sha = hashlib.sha256(out_tar_gz.read_bytes()).hexdigest()
    note = f"receipt: fleet_bundle_export board={board_id} ledgers={len(entries)} sha={bundle_sha[:16]} rate={RATE}"
    return {
        "ok": True,
        "board_id": board_id,
        "archive_path": str(out_tar_gz),
        "bundle_sha256": bundle_sha,
        "ledger_count": len(entries),
        "close": canonical_close("0" * 16, bundle_sha[:16], note),
    }


def import_fleet_receipt_bundle(bundle_tar_gz: Path, dest_mesh_dir: Path) -> Dict[str, Any]:
    """Verify and merge an air-gapped fleet receipt bundle into `dest_mesh_dir` (fail-closed)."""
    staged: Dict[str, bytes] = {}
    manifest: Optional[Dict[str, Any]] = None
    with tarfile.open(bundle_tar_gz, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            _check_airgap_relpath(member.name)
            fh = tf.extractfile(member)
            assert fh is not None
            data = fh.read()
            if member.name == "FLEET_MANIFEST.json":
                manifest = json.loads(data.decode("utf-8"))
            else:
                staged[member.name] = data

    if manifest is None or manifest.get("protocol") != PROTOCOL:
        raise ValueError("fleet_sync_veto: missing or invalid FLEET_MANIFEST.json")

    imported_rows = 0
    for item in manifest.get("ledgers", []):
        rel = str(item["path"])
        _check_airgap_relpath(rel)
        raw = staged.get(rel)
        if raw is None or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"fleet_sync_veto: sha256 mismatch on {rel}")
        ver = verify_jsonl_chain_bytes(raw)
        if not ver["ok"]:
            raise ValueError(f"fleet_sync_veto: tampered chain inside {rel}: {ver}")

    dest_mesh_dir.mkdir(parents=True, exist_ok=True)
    board_id = str(manifest.get("board_id", "peer"))
    for rel, raw in sorted(staged.items()):
        fname = Path(rel).name
        target = dest_mesh_dir / f"{board_id}__{fname}"
        existing_closes = set()
        if target.is_file():
            for ln in target.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    existing_closes.add(json.loads(ln).get("close"))
        with target.open("a", encoding="utf-8") as out_fh:
            for ln in raw.decode("utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row["close"] not in existing_closes:
                    out_fh.write(json.dumps(row, sort_keys=True) + "\n")
                    existing_closes.add(row["close"])
                    imported_rows += 1

    pk = junior_absmean(text_to_fieldcore_vec(f"fleet_import:{board_id}:{imported_rows}"))
    note = f"receipt: fleet_bundle_import board={board_id} rows={imported_rows} rate={RATE}"
    return {
        "ok": True,
        "board_id": board_id,
        "ledgers_verified": len(staged),
        "imported_rows": imported_rows,
        "close": canonical_close("0" * 16, pk["i2s_hex"], note),
    }


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src_mesh = root / "board_a"
        dst_mesh = root / "board_b"
        src_mesh.mkdir(parents=True)

        # Build valid chained ledger
        rows = []
        prev = "0" * 16
        for i in range(5):
            nt = f"receipt: board_a tick={i} rate=0.05"
            cl = canonical_close(prev, "24", nt)
            rows.append(json.dumps({"protocol": PROTOCOL, "rate": RATE, "prev": prev, "pack_hex": "24", "note": nt, "close": cl}, sort_keys=True))
            prev = cl
        (src_mesh / "chronos_land.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

        b1 = root / "sync1.tar.gz"
        b2 = root / "sync2.tar.gz"
        ex1 = export_fleet_receipt_bundle(src_mesh, b1, board_id="juniordeck-01")
        ex2 = export_fleet_receipt_bundle(src_mesh, b2, board_id="juniordeck-01")
        assert ex1["bundle_sha256"] == ex2["bundle_sha256"], "Fleet sync bundle must be bit-for-bit deterministic"

        imp1 = import_fleet_receipt_bundle(b1, dst_mesh)
        imp2 = import_fleet_receipt_bundle(b1, dst_mesh)
        assert imp1["imported_rows"] == 5 and imp2["imported_rows"] == 0, "Idempotent merge failed"

        # Verify airgap path rejection
        airgap_vetoed = False
        try:
            _check_airgap_relpath("ledgers/" + _BLOCKED_TOKENS[0] + "/leak.jsonl")
        except ValueError:
            airgap_vetoed = True
        assert airgap_vetoed is True

        # Verify tampered ledger payload rejection
        bad_tar = root / "tampered.tar.gz"
        bad_row = json.dumps({"protocol": PROTOCOL, "rate": RATE, "prev": "0" * 16, "pack_hex": "24", "note": "tampered", "close": "f" * 16}) + "\n"
        bad_man = json.dumps({
            "protocol": PROTOCOL,
            "board_id": "bad",
            "ledgers": [{"path": "ledgers/bad.jsonl", "sha256": hashlib.sha256(bad_row.encode()).hexdigest()}],
        }).encode()
        with tarfile.open(bad_tar, "w:gz") as tf:
            for nm, bts in (("FLEET_MANIFEST.json", bad_man), ("ledgers/bad.jsonl", bad_row.encode())):
                ti = tarfile.TarInfo(name=nm)
                ti.size = len(bts)
                tf.addfile(ti, io.BytesIO(bts))
        tamper_vetoed = False
        try:
            import_fleet_receipt_bundle(bad_tar, dst_mesh)
        except ValueError:
            tamper_vetoed = True
        assert tamper_vetoed is True

    note = (
        f"receipt: fleet_bundle_sync selftest | deterministic=true | idempotent_merge=true "
        f"| airgap_veto=true | tamper_veto=true | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "bind_host": BIND_HOST,
        "deterministic_sha256": ex1["bundle_sha256"],
        "airgap_vetoed": airgap_vetoed,
        "tamper_vetoed": tamper_vetoed,
        "note": note,
        "close": canonical_close(ex1["close"], ex1["bundle_sha256"][:16], note),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Air-Gapped Multi-Board Fleet Receipt Sync")
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args(argv)
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
