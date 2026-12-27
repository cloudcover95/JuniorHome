#!/usr/bin/env python3
"""Canonical seal & advance registry for JuniorHome (pure user-space, stdlib only).

Consolidates the dated advance_*, *_named_*, and *_seal_* scripts into one
deterministic TSV manifest (ports/seal_manifest.tsv) and a single canonical
self_check() without repeating boilerplate across hundreds of files.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import sys

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
POOL = "held"
OPT_IN = True
ANTICON = True
PAPER = True
MINT = False
SOCKET = False
DOCKER_SOCK = False
MODEL_PULL = False
UE5_LAUNCH = False
RATE_POLL = False
USERSPACE_ONLY = True

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "seal_manifest.tsv"
_CACHE: dict[tuple[str, int, int], list[dict[str, object]]] = {}
_HEX_CHARS = frozenset("0123456789abcdef")


def _is_hex(value: str, length: int) -> bool:
    return len(value) == length and all(ch in _HEX_CHARS for ch in value)


def compute_pin(rel_path: str, sha256_hex: str) -> str:
    """Deterministic 16-hex seal pin for a consolidated script."""
    return hashlib.sha256(f"{rel_path}:{sha256_hex}".encode("utf-8")).hexdigest()[:16]


def identity_invariants() -> dict[str, object]:
    """Canonical goldend-osai-omega/1 protocol and safety flags."""
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND,
        "pool": POOL,
        "opt_in": OPT_IN,
        "anticon": ANTICON,
        "paper": PAPER,
        "mint": MINT,
        "socket": SOCKET,
        "docker_sock": DOCKER_SOCK,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "rate_poll": RATE_POLL,
        "userspace_only": USERSPACE_ONLY,
    }


def load_registry(manifest_path: Path | str | None = None) -> list[dict[str, object]]:
    """Load consolidated seal records from the TSV manifest."""
    path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    cached = _CACHE.get(key)
    if cached is not None:
        return [dict(row) for row in cached]

    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for raw in reader:
            rel = raw["path"]
            rows.append(
                {
                    "path": rel,
                    "name": Path(rel).name,
                    "bytes": int(raw["bytes"]),
                    "sha256": raw["sha256"],
                    "pin": raw["pin"],
                    "date": raw["date"],
                    "domain": raw["domain"],
                    "item": raw["item"],
                }
            )
    _CACHE[key] = rows
    return [dict(row) for row in rows]


def registry_close(records: list[dict[str, object]] | None = None) -> str:
    """Deterministic 16-hex SHA-256 close across all consolidated records."""
    rows = load_registry() if records is None else records
    h = hashlib.sha256()
    for row in sorted(rows, key=lambda r: str(r["path"])):
        h.update(f"{row['path']}|{row['sha256']}|{row['pin']}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def lookup(
    query: str,
    records: list[dict[str, object]] | None = None,
    *,
    limit: int = 25,
) -> list[dict[str, object]]:
    """Look up records by exact pin/sha256/path/name/stem, else substring."""
    q = query.strip()
    if not q:
        return []
    rows = load_registry() if records is None else records
    q_lo = q.lower()

    exact: list[dict[str, object]] = []
    for row in rows:
        path_str = str(row["path"])
        name_str = str(row["name"])
        stem_str = Path(name_str).stem
        if (
            q_lo == str(row["pin"]).lower()
            or q_lo == str(row["sha256"]).lower()
            or q == path_str
            or q == name_str
            or q == stem_str
        ):
            exact.append(dict(row))
    if exact:
        return exact[:limit]

    hits: list[dict[str, object]] = []
    for row in rows:
        hay = f"{row['path']} {row['domain']} {row['item']} {row['date']}".lower()
        if q_lo in hay:
            hits.append(dict(row))
            if len(hits) >= limit:
                break
    return hits


def stats(manifest_path: Path | str | None = None) -> dict[str, object]:
    """Return summary counts, byte savings, and close hash for the registry."""
    path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST
    rows = load_registry(path)
    orig_bytes = sum(int(r["bytes"]) for r in rows)
    manifest_bytes = path.stat().st_size
    by_dir: collections.Counter[str] = collections.Counter()
    bytes_by_dir: collections.Counter[str] = collections.Counter()
    by_domain: collections.Counter[str] = collections.Counter()
    for r in rows:
        parent = str(Path(str(r["path"])).parent)
        by_dir[parent] += 1
        bytes_by_dir[parent] += int(r["bytes"])
        by_domain[str(r["domain"])] += 1
    return {
        "protocol": PROTOCOL,
        "userspace_only": USERSPACE_ONLY,
        "count": len(rows),
        "original_bytes": orig_bytes,
        "manifest_bytes": manifest_bytes,
        "net_bytes_saved": orig_bytes - manifest_bytes,
        "close": registry_close(rows),
        "by_dir": dict(sorted(by_dir.items())),
        "bytes_by_dir": dict(sorted(bytes_by_dir.items())),
        "by_domain": dict(sorted(by_domain.items())),
    }


def self_check(manifest_path: Path | str | None = None) -> dict[str, object]:
    """Canonical self-check verifying protocol invariants and every manifest row."""
    inv = identity_invariants()
    errors: list[str] = []

    if inv["protocol"] != "goldend-osai-omega/1":
        errors.append("protocol_mismatch")
    if inv["rate"] != 0.05 or inv["bind"] != "127.0.0.1" or inv["paper"] is not True:
        errors.append("core_invariant_mismatch")
    for flag in ("mint", "socket", "docker_sock", "model_pull", "ue5_launch", "rate_poll"):
        if inv[flag] is not False:
            errors.append(f"flag_not_false:{flag}")
    if inv["userspace_only"] is not True:
        errors.append("userspace_only_must_be_true")

    rows = load_registry(manifest_path)
    if not rows:
        errors.append("empty_manifest")

    seen_paths: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        rel = str(row["path"])
        sha = str(row["sha256"])
        pin = str(row["pin"])
        sz = int(row["bytes"])
        if rel in seen_paths:
            errors.append(f"duplicate_path:{rel}")
        seen_paths.add(rel)
        if sz <= 0:
            errors.append(f"non_positive_bytes:row_{idx}")
        if not _is_hex(sha, 64):
            errors.append(f"bad_sha256:row_{idx}")
        expected_pin = compute_pin(rel, sha)
        if not _is_hex(pin, 16) or pin != expected_pin:
            errors.append(f"bad_pin:row_{idx}")

    return {
        "ok": len(errors) == 0,
        "count": len(rows),
        "close": registry_close(rows) if rows else "",
        "invariants": inv,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JuniorHome canonical seal registry")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--selftest", action="store_true", help="Run canonical self_check")
    parser.add_argument("--stats", action="store_true", help="Print registry statistics")
    parser.add_argument("--lookup", type=str, default=None, help="Lookup by pin, sha256, name, or keyword")
    parser.add_argument("--limit", type=int, default=25, help="Max lookup results")
    args = parser.parse_args(argv)

    if args.selftest:
        res = self_check(args.manifest)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 1
    if args.stats:
        print(json.dumps(stats(args.manifest), indent=2, sort_keys=True))
        return 0
    if args.lookup is not None:
        rows = load_registry(args.manifest)
        hits = lookup(args.lookup, rows, limit=args.limit)
        print(json.dumps({"query": args.lookup, "count": len(hits), "matches": hits}, indent=2, sort_keys=True))
        return 0 if hits else 1

    print(json.dumps(stats(args.manifest), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
