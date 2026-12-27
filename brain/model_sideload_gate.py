# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Local model sideload gate (Phase 1): quarantine path hygiene, T3 GGUF v3
header probe, and a canonical sideload manifest with close_256 / close alias.

Stdlib only. Dry-run by default (apply=False): never writes files, never starts
a daemon, never calls the network, never downloads or pulls a model, and never
maps tensor payloads into RAM (only the GGUF header bytes up to
max_header_bytes are read).

Security-profile invariants (mirrors kernel/ui/security_profile.py):
  * close_256 is the full 64-hex sha256 of the canonical manifest JSON.
    close = close_256[:16] is a display/index alias only, never an
    authorization primitive.
  * I2_S / base243 / route_key are routing math only (ternary_as_key: False).
  * parity_on_secret: False (parity checks only on public state).
  * Cross-boundary auth stays not_implemented_here / off_path. No Ed25519,
    ML-DSA-65, or HMAC is implemented or claimed; the digest anchor pattern is
    kernel/ui/identity_binding.py sha256_seal.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Dict, Optional, Union

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"

DEFAULT_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_KV_COUNT = 1_000_000
_MAX_ARRAY_DEPTH = 4

FORBIDDEN_PATH_PARTS = ("01_legal", "02_assets", "juniorsolana")
_REMOTE_HOST_MARKERS = ("hf.co", "huggingface.co")
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGUF metadata value types -> (struct format, size)
_FIXED = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
    5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8),
    12: ("<d", 8),
}
_T_STRING = 8
_T_ARRAY = 9

# llama.cpp llama_ftype ids (general.file_type)
FILE_TYPES: Dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0",
}

STANDING_METADATA: Dict[str, Any] = {
    "protocol": PROTOCOL,
    "rate": RATE,
    "model_pull": False,
    "bind": BIND,
    "watts_measured": False,
    "m4_claimed": False,
    "home_is_linux_kernel_tree": False,
    "land_is_c_kernel": False,
    "sea_is_c_kernel": False,
    "c_kernel_owner": "goldend",
    "auto_repair": False,
}


def standing_metadata() -> Dict[str, Any]:
    return dict(STANDING_METADATA)


def security_invariants() -> Dict[str, Any]:
    """Security-profile invariants reported by every sideload manifest."""
    return {
        "close_16_is_auth_primitive": False,
        "close_16_scope": "display_index_prefix_only",
        "close_256_role": "full_64_hex_sha256_of_canonical_manifest",
        "ternary_as_key": False,
        "parity_on_secret": False,
        "parity_on_public_state_allowed": True,
        "routing_math_only": ["I2_S", "base243", "route_key"],
        "routing_math_kem_key_allowed": False,
        "routing_math_chain_address_allowed": False,
        "routing_math_mac_key_allowed": False,
        "routing_math_signing_key_allowed": False,
        "cross_boundary_auth": "not_implemented_here",
        "cross_boundary_auth_placement": "off_path",
        "implemented_auth_primitives": [],
        "auth_primitives_not_implemented": ["ML-DSA-65", "Ed25519", "HMAC"],
        "new_crypto_claimed": False,
        "digest_anchor_pattern": "kernel/ui/identity_binding.py:sha256_seal",
    }


# --- Quarantine path hygiene -------------------------------------------------

def _parts_lower(p: str) -> list:
    return [part.lower() for part in Path(p).parts]


def _forbidden_hit(p: str) -> Optional[str]:
    for part in _parts_lower(p):
        for bad in FORBIDDEN_PATH_PARTS:
            if bad in part:
                return bad
    return None


def _within(child: str, root: str) -> bool:
    try:
        return os.path.commonpath([child, root]) == root
    except ValueError:
        return False


def validate_quarantine_path(path: Union[str, os.PathLike], staging_root: Union[str, os.PathLike]) -> Dict[str, Any]:
    """Validate a local sideload candidate path against quarantine rules.

    Rejects remote URLs, paths under/containing 01_Legal, 02_Assets or
    JuniorSolana (lexical and resolved, case-insensitive), and any path whose
    resolved realpath escapes the staging root (including symlinks).
    Read-only: never creates, writes, or opens the file.
    """
    root_s = os.fspath(staging_root)
    raw = os.fspath(path) if path is not None else ""
    root_real = os.path.realpath(root_s)
    res: Dict[str, Any] = {
        "ok": False,
        "reason": "",
        "resolved_path": None,
        "staging_root": root_real,
        "rejected_rule": None,
        "is_symlink": False,
    }

    def reject(rule: str, reason: str) -> Dict[str, Any]:
        res.update({"ok": False, "rejected_rule": rule, "reason": reason})
        return res

    if not isinstance(raw, str) or not raw.strip():
        return reject("empty_path", "path is empty")
    stripped = raw.strip()
    low = stripped.lower()
    if _SCHEME_RE.match(low) or "://" in low:
        return reject("remote_url", "remote URL scheme rejected; local staged files only")
    if low.startswith("//"):
        return reject("remote_url", "UNC/network path rejected; local staged files only")
    for marker in _REMOTE_HOST_MARKERS:
        if low == marker or low.startswith(marker + "/") or ("/" + marker + "/") in low \
                or low.startswith(marker + ":") or ("@" + marker) in low:
            return reject("remote_url", f"remote model host {marker} rejected; no download")

    lexical = stripped if os.path.isabs(stripped) else os.path.join(root_s, stripped)
    lexical_norm = os.path.normpath(lexical)
    hit = _forbidden_hit(stripped) or _forbidden_hit(lexical_norm)
    if hit:
        return reject("forbidden_directory", f"path contains forbidden directory matching {hit}")

    resolved = os.path.realpath(lexical_norm)
    res["resolved_path"] = resolved
    res["is_symlink"] = os.path.islink(lexical_norm) or os.path.islink(stripped)
    hit = _forbidden_hit(resolved)
    if hit:
        return reject("forbidden_directory", f"resolved path contains forbidden directory matching {hit}")
    if not _within(resolved, root_real) or resolved == root_real:
        if resolved == root_real:
            return reject("not_a_file_path", "path resolves to the staging root itself")
        return reject("escapes_staging_root", "resolved path escapes the staging root (symlink or traversal)")
    if not _within(lexical_norm, os.path.normpath(os.path.abspath(root_s))) and not res["is_symlink"]:
        # Lexically outside but resolved inside is still suspicious; reject.
        return reject("escapes_staging_root", "lexical path is outside the staging root")
    res.update({"ok": True, "reason": "path accepted inside staging root", "rejected_rule": None})
    return res


# --- T3 GGUF v3 header probe -------------------------------------------------

class _HeaderError(Exception):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


class _BoundedReader:
    """Reads sequentially from a file handle, never past max_header_bytes."""

    def __init__(self, fh: Any, limit: int) -> None:
        self.fh = fh
        self.limit = int(limit)
        self.pos = 0
        self.bytes_read = 0

    def read(self, n: int) -> bytes:
        if n < 0:
            raise _HeaderError("bad_length", "negative length in GGUF header")
        if self.pos + n > self.limit:
            raise _HeaderError("header_exceeds_max_header_bytes",
                               f"header read would exceed max_header_bytes={self.limit}")
        b = self.fh.read(n)
        self.bytes_read += len(b)
        if len(b) != n:
            raise _HeaderError("truncated_header", "unexpected end of file inside GGUF header")
        self.pos += n
        return b

    def unpack(self, fmt: str, n: int) -> Any:
        return struct.unpack(fmt, self.read(n))[0]

    def u32(self) -> int:
        return self.unpack("<I", 4)

    def u64(self) -> int:
        return self.unpack("<Q", 8)

    def string(self) -> str:
        n = self.u64()
        if n > self.limit:
            raise _HeaderError("bad_length", "string length exceeds max_header_bytes")
        return self.read(n).decode("utf-8", "replace")

    def value(self, t: int, depth: int = 0) -> Any:
        if t in _FIXED:
            fmt, n = _FIXED[t]
            return self.unpack(fmt, n)
        if t == _T_STRING:
            return self.string()
        if t == _T_ARRAY:
            if depth >= _MAX_ARRAY_DEPTH:
                raise _HeaderError("array_nesting_too_deep", "nested GGUF arrays exceed depth limit")
            et = self.u32()
            n = self.u64()
            if et in _FIXED:
                _, sz = _FIXED[et]
                if sz * n > self.limit:
                    raise _HeaderError("bad_length", "array length exceeds max_header_bytes")
                self.read(sz * n)
                return {"array_len": n}
            if et == _T_STRING:
                if n > self.limit:
                    raise _HeaderError("bad_length", "array length exceeds max_header_bytes")
                for _ in range(n):
                    self.string()
                return {"array_len": n}
            if et == _T_ARRAY:
                if n > self.limit:
                    raise _HeaderError("bad_length", "array length exceeds max_header_bytes")
                for _ in range(n):
                    self.value(_T_ARRAY, depth + 1)
                return {"array_len": n}
            raise _HeaderError("unknown_value_type", f"unknown GGUF array element type {et}")
        raise _HeaderError("unknown_value_type", f"unknown GGUF value type {t}")


def quantization_label(file_type: Any) -> Optional[str]:
    if isinstance(file_type, bool) or file_type is None:
        return None
    if isinstance(file_type, int):
        return FILE_TYPES.get(file_type, f"unknown_{file_type}")
    if isinstance(file_type, str):
        return file_type
    return None


def probe_gguf_v3_header(path: Union[str, os.PathLike],
                         max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES) -> Dict[str, Any]:
    """Parse only the GGUF v3 header (magic, version, counts, KV metadata).

    Never maps or reads tensor payloads, never downloads, never writes.
    Returns status "ok" or "header_invalid" with a specific reason; never raises
    for malformed or unreadable files.
    """
    out: Dict[str, Any] = {
        "status": "header_invalid",
        "ok": False,
        "reason": None,
        "path": os.fspath(path),
        "magic": None,
        "magic_ok": False,
        "gguf_version": None,
        "tensor_count": None,
        "metadata_kv_count": None,
        "architecture": None,
        "file_type": None,
        "quantization": None,
        "header_bytes_read": 0,
        "kv_section_end_offset": None,
        "file_bytes": None,
        "max_header_bytes": int(max_header_bytes),
        "tensor_payload_read": False,
        "tensor_info_table_read": False,
        "mmap_used": False,
        "model_pull": False,
        "download": False,
    }

    def invalid(reason: str, detail: str) -> Dict[str, Any]:
        out.update({"status": "header_invalid", "ok": False, "reason": reason, "detail": detail})
        return out

    try:
        p = Path(path)
        if not p.is_file():
            return invalid("unreadable_file", "file not found or not a regular file")
        out["file_bytes"] = p.stat().st_size
        with p.open("rb") as fh:
            r = _BoundedReader(fh, max_header_bytes)
            try:
                magic = r.read(4)
                out["magic"] = magic.decode("latin-1")
                if magic != GGUF_MAGIC:
                    return invalid("bad_magic", "magic is not GGUF")
                out["magic_ok"] = True
                version = r.u32()
                out["gguf_version"] = version
                if version != GGUF_VERSION:
                    return invalid("unsupported_version", f"GGUF version {version} is not 3")
                n_tensors = r.u64()
                n_kv = r.u64()
                out["tensor_count"] = n_tensors
                out["metadata_kv_count"] = n_kv
                if n_kv > _MAX_KV_COUNT:
                    return invalid("implausible_counts", "metadata_kv_count too large")
                meta: Dict[str, Any] = {}
                for _ in range(n_kv):
                    key = r.string()
                    t = r.u32()
                    val = r.value(t)
                    if key in ("general.architecture", "general.file_type", "general.name"):
                        meta[key] = val
                out["kv_section_end_offset"] = r.pos
            except _HeaderError as e:
                return invalid(e.reason, e.detail)
            finally:
                out["header_bytes_read"] = r.bytes_read
    except OSError as e:
        return invalid("unreadable_file", f"{type(e).__name__}: {e.strerror or e}")
    except Exception as e:  # defensive: never crash on malformed input
        return invalid("parse_error", f"{type(e).__name__}: {e}")

    arch = meta.get("general.architecture")
    ft = meta.get("general.file_type")
    out.update({
        "status": "ok",
        "ok": True,
        "reason": None,
        "architecture": arch if isinstance(arch, str) else None,
        "file_type": ft if isinstance(ft, (int, str)) and not isinstance(ft, bool) else None,
        "quantization": quantization_label(ft),
        "name": meta.get("general.name") if isinstance(meta.get("general.name"), str) else None,
    })
    return out


# --- Canonical manifest & gate ----------------------------------------------

def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def close_256_of(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def is_full_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value.lower())) and len(value) == 64


def accept_close_as_authorization(candidate: Any) -> Dict[str, Any]:
    """A close is never an authorization primitive here; report why."""
    s = candidate if isinstance(candidate, str) else ""
    return {
        "accepted": False,
        "candidate_hex_chars": len(s),
        "is_16_hex_prefix": len(s) == 16,
        "reason": "closes are integrity/display digests, not authorization primitives; "
                  "cross_boundary_auth is not_implemented_here / off_path",
        "close_16_is_auth_primitive": False,
    }


def build_sideload_manifest(path_check: Dict[str, Any], header: Optional[Dict[str, Any]],
                            extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the canonical sideload manifest and attach close_256 + close alias."""
    payload: Dict[str, Any] = {
        "kind": "juniorhome_local_model_sideload_manifest",
        "phase": "phase1_local_sideload_gate",
        "path_hygiene": {
            "ok": path_check.get("ok") is True,
            "rejected_rule": path_check.get("rejected_rule"),
            "resolved_path": path_check.get("resolved_path"),
            "staging_root": path_check.get("staging_root"),
        },
        "gguf_header": None if header is None else {
            "status": header.get("status"),
            "reason": header.get("reason"),
            "magic_ok": header.get("magic_ok"),
            "gguf_version": header.get("gguf_version"),
            "tensor_count": header.get("tensor_count"),
            "metadata_kv_count": header.get("metadata_kv_count"),
            "architecture": header.get("architecture"),
            "file_type": header.get("file_type"),
            "quantization": header.get("quantization"),
            "file_bytes": header.get("file_bytes"),
            "tensor_payload_read": False,
        },
        "security_invariants": security_invariants(),
        "standing": standing_metadata(),
    }
    if extra:
        payload["extra"] = dict(extra)
    c256 = close_256_of(payload)
    manifest = dict(payload)
    manifest["close_256"] = c256
    manifest["close"] = c256[:16]
    manifest["close_16_is_auth_primitive"] = False
    manifest["close_16_scope"] = "display_index_prefix_only"
    return manifest


def evaluate_sideload_gate(path: Union[str, os.PathLike], staging_root: Union[str, os.PathLike],
                           apply: bool = False, manifest_out: Optional[Union[str, os.PathLike]] = None,
                           max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES) -> Dict[str, Any]:
    """Run path hygiene + T3 header probe + manifest. Dry-run unless apply=True.

    apply=False (default): no file writes, no daemon, no network.
    apply=True: writes only the manifest JSON to manifest_out, and only if that
    destination passes the same quarantine hygiene and does not already exist.
    """
    check = validate_quarantine_path(path, staging_root)
    header: Optional[Dict[str, Any]] = None
    if check["ok"]:
        header = probe_gguf_v3_header(check["resolved_path"], max_header_bytes=max_header_bytes)
    manifest = build_sideload_manifest(check, header)
    gate_ok = bool(check["ok"] and header is not None and header.get("status") == "ok")

    writes = 0
    write_report: Dict[str, Any] = {"requested": manifest_out is not None, "performed": False, "reason": None}
    if manifest_out is not None:
        if not apply:
            write_report["reason"] = "dry_run_apply_false_write_skipped"
        elif not gate_ok:
            write_report["reason"] = "gate_not_ok_write_skipped"
        else:
            dest_check = validate_quarantine_path(manifest_out, staging_root)
            if not dest_check["ok"]:
                write_report["reason"] = f"manifest_out_rejected:{dest_check['rejected_rule']}"
            elif os.path.exists(dest_check["resolved_path"]):
                write_report["reason"] = "manifest_out_exists_not_overwritten"
            else:
                with open(dest_check["resolved_path"], "x", encoding="utf-8") as fh:
                    fh.write(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
                writes = 1
                write_report.update({"performed": True, "reason": "manifest_written"})

    result: Dict[str, Any] = {
        "ok": gate_ok,
        "status": "accepted_local" if gate_ok else "rejected",
        "applied": bool(apply) and writes > 0,
        "apply_requested": bool(apply),
        "dry_run": not bool(apply),
        "writes_performed": writes,
        "network_calls": 0,
        "daemons_started": 0,
        "model_loaded": False,
        "manifest_write": write_report,
        "path_hygiene": check,
        "gguf_header": header,
        "manifest": manifest,
        "close_256": manifest["close_256"],
        "close": manifest["close"],
    }
    result.update(security_invariants())
    result.update(standing_metadata())
    return result


if __name__ == "__main__":
    import argparse
    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    ap = argparse.ArgumentParser(description="Dry-run local model sideload gate (never downloads).")
    ap.add_argument("path")
    ap.add_argument("--staging-root", required=True)
    args = ap.parse_args()
    print(json.dumps(evaluate_sideload_gate(args.path, args.staging_root), indent=1, sort_keys=True))
