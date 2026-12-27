#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Modern Obsidian vault note writer & SHA-256 close-chained ledger.

Produces JSONL rows matching `ports.osai.vault.verify_close_chain()` bit-for-bit:
  close = sha256(prev || pack || text)[:16]
  {"seq": i, "prev": prev_16, "pack": pack_hex, "text": text, "close": close_16, "protocol": "goldend-osai-omega/1"}
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
CORE_TAGS = (
    "proto:goldend-osai-omega-1",
    "math:winsor-p95-trit-i2s",
    "tier:t0-t1-t2",
    "net:loopback-127-0-0-1",
    "mesh:gaia-jsonl",
    "pq:hashlib-now-mlkem-false",
    "iface:linux618-cli-mcp",
    "git:additive-no-actions",
)
VAULT_GROUPS = (
    "signals",
    "gates",
    "gaia",
    "icosa",
    "training",
    "runtime",
    "agent",
    "memsys",
    "fetch",
    "brain_4b",
)


def _last_seq_and_prev(ledger_path: Path) -> tuple[int, str]:
    if not ledger_path.is_file():
        return 0, "0" * 16
    lines = [ln for ln in ledger_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return 0, "0" * 16
    last = json.loads(lines[-1])
    return int(last.get("seq", len(lines) - 1)) + 1, str(last.get("close", "0" * 16))


def append_close_entry(
    ledger_path: Path,
    text: str,
    pack_hex: str = "",
    group: str = "brain_4b",
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append one hash-chained receipt compatible with ports.osai.vault.verify_close_chain."""
    seq, prev = _last_seq_and_prev(ledger_path)
    close_hex = hashlib.sha256((prev + str(pack_hex) + str(text)).encode("utf-8")).hexdigest()[:16]
    row = {
        "seq": seq,
        "prev": prev,
        "pack": str(pack_hex),
        "text": str(text),
        "close": close_hex,
        "group": group if group in VAULT_GROUPS else "runtime",
        "meta": meta or {},
        "ts": round(time.time(), 3),
        "protocol": PROTOCOL,
        "ml_kem": False,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    return row


def write_obsidian_note(
    vault_root: Path,
    group: str,
    slug: str,
    title: str,
    body: str,
    ledger_path: Optional[Path] = None,
    pack_hex: str = "",
) -> Dict[str, Any]:
    """Write a goldend-osai-omega/1 Markdown note with Core-Value Tags & chain ledger entry."""
    grp = group if group in VAULT_GROUPS else "runtime"
    gdir = vault_root / grp
    gdir.mkdir(parents=True, exist_ok=True)
    idx_file = gdir / "_index.md"
    if not idx_file.exists():
        idx_file.write_text(f"# {grp}\n\nProtocol: `{PROTOCOL}`\n", encoding="utf-8")

    lpath = ledger_path or (vault_root / "brain_close_ledger.jsonl")
    entry = append_close_entry(lpath, text=f"{grp}/{slug}: {title}", pack_hex=pack_hex, group=grp)
    safe_slug = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in slug)[:48] or "note"
    note_path = gdir / f"{safe_slug}_{entry['close'][:8]}.md"
    tags_yaml = "\n".join(f"  - {t}" for t in CORE_TAGS + (f"group:{grp}",))
    md = (
        "---\n"
        f"protocol: {PROTOCOL}\n"
        f"group: {grp}\n"
        f"seq: {entry['seq']}\n"
        f'prev: "{entry["prev"]}"\n'
        f'close: "{entry["close"]}"\n'
        "ml_kem: false\n"
        "tags:\n"
        f"{tags_yaml}\n"
        "---\n"
        f"# {title}\n\n"
        f"{body}\n\n"
        f"## Canvas\n[[Canvas/{safe_slug}-Architecture]]\n"
    )
    note_path.write_text(md, encoding="utf-8")
    return {"note_path": str(note_path), "ledger_path": str(lpath), "entry": entry}


def selftest() -> Dict[str, Any]:
    from ports.osai import vault as osai_vault

    with tempfile.TemporaryDirectory() as td:
        vroot = Path(td) / "obsidian"
        lpath = vroot / "brain_close_ledger.jsonl"
        r1 = write_obsidian_note(vroot, "fetch", "doc_idx", "JuniorFetch Index Ready", "Indexed 3 docs into I2_S.", lpath, pack_hex="55aa")
        r2 = write_obsidian_note(vroot, "brain_4b", "gate_4b", "4B Brain Harness Run", "GGUFv3 TQ2_0 verified.", lpath, pack_hex="0102")
        check = osai_vault.verify_close_chain(lpath)
        assert check["exists"] is True and check["ok"] is True and check["entries"] == 2
        assert check["tip"] == r2["entry"]["close"]

        # Tamper detection test
        bad_ledger = vroot / "tampered.jsonl"
        raw_lines = lpath.read_text(encoding="utf-8").splitlines()
        bad_row = json.loads(raw_lines[1])
        bad_row["text"] = "tampered"
        bad_ledger.write_text(raw_lines[0] + "\n" + json.dumps(bad_row) + "\n", encoding="utf-8")
        bad_check = osai_vault.verify_close_chain(bad_ledger)
        assert bad_check["ok"] is False and bad_check["first_bad"] == 1

    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "entries_verified": check["entries"],
        "verify_close_chain_parity": True,
        "tamper_detected": True,
        "note": f"receipt: obsidian_ledger selftest | entries=2 | tip={r2['entry']['close']} | ml_kem=false | rate={RATE}",
        "close": r2["entry"]["close"],
    }


def gaia_receipt(signal: str = "obsidian_ledger vault note close-chained ledger writer",
                 prev: str = "0" * 16) -> Dict[str, Any]:
    """Canonical Gaia bridge receipt (additive; no existing behavior changed).

    Deterministic pass per ports/workflows/tri_pack_bridge.py:
    text_to_fieldcore_vec -> Winsor-P95 junior_absmean I2_S pack ->
    canonical_close(prev, pack_hex, structured note). Protocol
    goldend-osai-omega/1, rate 0.05, loopback only; flags
    mint/socket/fetch/model_pull/ue5_launch stay False (hash-seal only,
    no network, no model pull, no UE5 launch).
    """
    from pathlib import Path as _Path

    _root = str(_Path(__file__).resolve().parents[2])
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from brain.gaia_bus import (  # noqa: E402
        BIND_HOST as _BIND_HOST,
        FLAGS as _FLAGS,
        PROTOCOL as _PROTOCOL,
        RATE as _RATE,
        canonical_close,
        junior_absmean,
        text_to_fieldcore_vec,
    )

    assert _PROTOCOL == "goldend-osai-omega/1" and _RATE == 0.05
    assert _BIND_HOST == "127.0.0.1"
    pack = junior_absmean(text_to_fieldcore_vec(signal))
    note = (f"gaia_receipt obsidian_ledger i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "obsidian_ledger",
        "rate": _RATE,
        "bind_host": _BIND_HOST,
        "flags": flags,
        "pack": {"i2s_hex": pack["i2s_hex"], "scale": pack["scale"],
                 "energy": pack["energy"], "active": pack["active"],
                 "n": pack["n"], "tier": pack["tier"]},
        "prev": prev,
        "note": note,
        "close": canonical_close(prev, pack["i2s_hex"], note),
    }




def canonical_ledger_close(prev_close: str, pack_hex: str, payload: str) -> str:
    """Canonical close hash matching ports.osai.vault.verify_close_chain: sha256(prev||pack||payload)[:16]."""
    return hashlib.sha256((str(prev_close) + str(pack_hex) + str(payload)).encode("utf-8")).hexdigest()[:16]


def build_inference_ledger_entry(
    *,
    seq: int,
    prev_close: str,
    pack_hex: str,
    payload: str,
    compute_profile: str,
    backend: str,
    hardware_envelope: Dict[str, Any],
    model_stage: str = "micro_gate",
    group: str = "agent",
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build one standardized hash-chained inference/workflow ledger entry.

    Includes Obsidian vault aliases (prev, text) alongside canonical fields
    (prev_close, payload) so the same JSONL file verifies under both
    verify_inference_chain() and ports.osai.vault.verify_close_chain().
    """
    prev_s = str(prev_close)
    pack_s = str(pack_hex)
    pay_s = str(payload)
    close_hex = canonical_ledger_close(prev_s, pack_s, pay_s)
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "seq": int(seq),
        "prev_close": prev_s,
        "prev": prev_s,
        "pack": pack_s,
        "payload": pay_s,
        "text": pay_s,
        "close": close_hex,
        "compute_profile": str(compute_profile),
        "backend": str(backend),
        "hardware_envelope": dict(hardware_envelope),
        "model_stage": str(model_stage),
        "userspace_only": True,
        "bios_kernel_boot": False,
        "paper_only": True,
        "ue5_launch": False,
        "ml_kem": False,
        "model_pull": False,
        "third_party_product_models": False,
        "group": group if group in VAULT_GROUPS else "runtime",
        "meta": dict(meta or {}),
        "ts": round(time.time(), 3),
    }


def append_inference_ledger_entry(
    ledger_path: Path,
    *,
    pack_hex: str,
    payload: str,
    compute_profile: str,
    backend: str,
    hardware_envelope: Dict[str, Any],
    model_stage: str = "micro_gate",
    group: str = "agent",
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append one standardized inference/workflow ledger entry to a JSONL file."""
    seq, prev = _last_seq_and_prev(ledger_path)
    row = build_inference_ledger_entry(
        seq=seq,
        prev_close=prev,
        pack_hex=pack_hex,
        payload=payload,
        compute_profile=compute_profile,
        backend=backend,
        hardware_envelope=hardware_envelope,
        model_stage=model_stage,
        group=group,
        meta=meta,
    )
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    return row


def verify_inference_chain(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tamper-evident verification of a canonical inference/workflow ledger chain."""
    prev = "0" * 16
    prev_seq: Optional[int] = None
    for i, r in enumerate(rows):
        row_prev = r.get("prev_close", r.get("prev"))
        if row_prev != prev:
            return {"ok": False, "length": len(rows), "head": prev, "broken_at": i, "error": "prev_close_mismatch"}
        pack_s = str(r.get("pack", ""))
        pay_s = str(r.get("payload", r.get("text", "")))
        expected = canonical_ledger_close(prev, pack_s, pay_s)
        if r.get("close") != expected:
            return {"ok": False, "length": len(rows), "head": prev, "broken_at": i, "error": "close_hash_mismatch"}
        seq = r.get("seq")
        if prev_seq is not None and seq != prev_seq + 1:
            return {"ok": False, "length": len(rows), "head": prev, "broken_at": i, "error": "seq_gap"}
        if (
            r.get("protocol") != PROTOCOL
            or r.get("rate") != RATE
            or r.get("userspace_only") is not True
            or r.get("bios_kernel_boot") is not False
            or r.get("model_pull") is not False
            or r.get("ml_kem") is not False
        ):
            return {"ok": False, "length": len(rows), "head": prev, "broken_at": i, "error": "invariant_violation"}
        prev = str(r["close"])
        prev_seq = int(seq) if seq is not None else i
    return {"ok": True, "length": len(rows), "head": prev, "broken_at": None, "error": None}


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
