#!/usr/bin/env python3
"""Safely prune redundant seal/advance scripts recorded in ports/seal_manifest.tsv.

Pure user-space, stdlib only. Defaults to --dry-run so nothing is deleted
without explicit --apply. Verifies each file's SHA-256 against the manifest
before unlinking and skips any file whose content was modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ports import seal_registry  # noqa: E402


def prune_consolidated(
    repo_root: Path,
    manifest_path: Path | None = None,
    *,
    apply: bool = False,
    ports_only: bool = False,
) -> dict[str, object]:
    """Verify and optionally delete consolidated scripts listed in the manifest."""
    mpath = manifest_path if manifest_path is not None else (repo_root / "ports" / "seal_manifest.tsv")
    check = seal_registry.self_check(mpath)
    if not check["ok"]:
        raise ValueError(f"manifest failed self_check: {check['errors'][:5]}")

    rows = seal_registry.load_registry(mpath)
    if ports_only:
        rows = [r for r in rows if str(r["path"]).startswith("ports/")]

    matched = 0
    removed = 0
    already_absent = 0
    sha_mismatch: list[str] = []
    bytes_freed = 0

    for row in rows:
        rel = str(row["path"])
        target = repo_root / rel
        if not target.exists():
            already_absent += 1
            continue
        raw = target.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != str(row["sha256"]):
            sha_mismatch.append(rel)
            continue
        matched += 1
        bytes_freed += len(raw)
        if apply:
            target.unlink()
            removed += 1

    return {
        "protocol": seal_registry.PROTOCOL,
        "userspace_only": seal_registry.USERSPACE_ONLY,
        "dry_run": not apply,
        "ports_only": ports_only,
        "manifest_close": check["close"],
        "candidates": len(rows),
        "verified_matches": matched,
        "removed": removed,
        "already_absent": already_absent,
        "sha_mismatch": sha_mismatch,
        "bytes_freed": bytes_freed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune consolidated seal/advance scripts")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT, help="Path to JuniorHome checkout")
    parser.add_argument("--manifest", type=Path, default=None, help="Override path to seal_manifest.tsv")
    parser.add_argument("--apply", action="store_true", help="Actually remove verified files (default is dry-run)")
    parser.add_argument("--ports-only", action="store_true", help="Only process files under ports/")
    args = parser.parse_args(argv)

    summary = prune_consolidated(
        args.repo.resolve(),
        args.manifest,
        apply=args.apply,
        ports_only=args.ports_only,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not summary["sha_mismatch"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
