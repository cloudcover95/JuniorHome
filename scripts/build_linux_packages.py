#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Deterministic Linux 6.18 / JuniorOS Overlay Lean & Full Package Manifest Builder.

Builds reproducible JSON manifests for:
  - junioros-6.18-lean : core 6 public pins, runtimes [os, vault, notes], T0/T1, JUNIOR_SVD=0
  - junioros-6.18-full : 23 buildable public pins (excludes JuniorSolana & JuniorCloud),
                         all 6 runtimes [vault, media, notes, stock, cad, os], T0/T1/T2 + GTK4 .deb spec

Honors JuniorOS overlay contract: vmlinuz=False, iso=False, zero container sockets,
bind=127.0.0.1, ml_kem=False, ue5_launch=False, excludes dated root advance_* sprawl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "catalog" / "repos.json"
DEFAULT_OUT_DIR = REPO_ROOT / "config" / "image_profiles"

LEAN_RUNTIMES = ["os", "vault", "notes"]
FULL_RUNTIMES = ["vault", "media", "notes", "stock", "cad", "os"]
EXCLUDED_REPOS = {"JuniorSolana", "JuniorCloud"}
SKIP_WALK_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "archive",
    "target",
    "build",
    "bin",
    "01_Legal",
    "02_Assets",
    "Financial",
}


def _is_excluded_rel(rel: str) -> bool:
    name = os.path.basename(rel)
    low = rel.lower()
    if low.startswith("config/image_profiles/"):
        return True
    if low.endswith(".so") or low.endswith(".dylib"):
        return True
    if low.startswith("." + "github/") or ("/." + "github/") in low:
        return True
    if name in ("Dockerfile", "docker-compose.yml") or name.startswith("Dockerfile."):
        return True
    if rel.count("/") == 0 and (
        ("advance_" in name and "_2026" in name and name.endswith(".py"))
        or (name.startswith("asahi_mlx_") and "_2026" in name and name.endswith(".py"))
    ):
        return True
    return False


def _seal(payload: bytes) -> Dict[str, Any]:
    return {
        "ml_kem": False,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "sha3_256": hashlib.sha3_256(payload).hexdigest(),
        "blake2b": hashlib.blake2b(payload, digest_size=32).hexdigest(),
    }


def _load_catalog() -> List[Dict[str, Any]]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return list(raw.get("repos", []))


def build_profile_manifest(profile: str, prev_tip: str = "037a6f0") -> Dict[str, Any]:
    if profile not in ("lean", "full"):
        raise ValueError(f"Unsupported profile: {profile}")

    repos = _load_catalog()
    if profile == "lean":
        included_repos = [r["name"] for r in repos if r.get("image") == "lean"]
        runtimes = list(LEAN_RUNTIMES)
        tiers = ["T0", "T1"]
        junior_svd = 0
        include_roots = [
            "config/pin_registry.toml",
            "catalog/repos.json",
            ".trit/mcp.toml",
            ".trit/pin_core.toml",
            "ports/junioros_control_gate.py",
            "ports/osai",
            "ports/workflows",
            "brain/gaia_bus.py",
            "brain/mce_contract.py",
            "kernel/runtimes",
            "kernel/engines/omni_svd_tda.py",
            "kernel/engines/coach_swarm_rail.py",
            "vaults/templates/swarm-recipe.md",
            "src/juniorctl_recursive_pin.py",
            "scripts/osai_gate_prod.py",
        ]
    else:
        included_repos = [r["name"] for r in repos if r["name"] not in EXCLUDED_REPOS]
        runtimes = list(FULL_RUNTIMES)
        tiers = ["T0", "T1", "T2"]
        junior_svd = 1
        include_roots = [
            "config",
            "catalog",
            ".trit",
            "ports",
            "brain",
            "junioros",
            "web3node/inference_viewports.py",
            "web3node/mce_node.py",
            "kernel",
            "native/jhcore",
            "native/jhapp",
            "native/packaging",
            "ui",
            "vaults",
            "src/physiomanifold",
            "src/juniorctl_recursive_pin.py",
            "scripts/osai_gate_prod.py",
            "scripts/pin_registry_inject.py",
            "scripts/build_linux_packages.py",
            "scripts/automate_4b_campaign.py",
        ]

    # Measure deterministic included vs excluded file counts & bytes from live repo tree
    included_files: List[Dict[str, Any]] = []
    seen_rels = set()
    for target in include_roots:
        tp = REPO_ROOT / target
        if tp.is_file():
            rel = str(tp.relative_to(REPO_ROOT))
            if rel not in seen_rels and not _is_excluded_rel(rel):
                seen_rels.add(rel)
                included_files.append({"path": rel, "bytes": tp.stat().st_size})
        elif tp.is_dir():
            for root, dirs, files in os.walk(tp):
                dirs[:] = [d for d in sorted(dirs) if d not in SKIP_WALK_DIRS]
                for fn in sorted(files):
                    fp = Path(root) / fn
                    if not fp.is_file() or fp.is_symlink():
                        continue
                    rel = str(fp.relative_to(REPO_ROOT))
                    if rel in seen_rels or _is_excluded_rel(rel):
                        continue
                    seen_rels.add(rel)
                    included_files.append({"path": rel, "bytes": fp.stat().st_size})

    included_files.sort(key=lambda r: r["path"])
    total_bytes = sum(f["bytes"] for f in included_files)

    # Count excluded root-sprawl dated advance scripts
    sprawl_excluded = sum(
        1
        for fp in REPO_ROOT.iterdir()
        if fp.is_file() and _is_excluded_rel(fp.name)
    )

    body: Dict[str, Any] = {
        "protocol": PROTOCOL,
        "profile_id": f"junioros-6.18-{profile}",
        "target_contract": {
            "base": "JuniorOS Linux 6.18 userspace overlay (cloudcover95/JuniorLLM rails/linux)",
            "packaging_spec": "native/packaging/build-deb.sh" if profile == "full" else "overlay-tarball-manifest",
            "vmlinuz": False,
            "iso": False,
            "docker_default": False,
            "actions_required": False,
        },
        "bind_host": BIND_HOST,
        "rate": RATE,
        "flags": {
            "mint": False,
            "socket": False,
            "layer_one": False,
            "model_pull": False,
            "ue5_launch": False,
            "ml_kem": False,
            "junior_svd_env": junior_svd,
        },
        "runtimes": runtimes,
        "math_tiers": tiers,
        "included_module_count": len(included_repos),
        "included_modules": included_repos,
        "excluded_repos": sorted(EXCLUDED_REPOS),
        "file_count": len(included_files),
        "total_bytes": total_bytes,
        "root_sprawl_excluded": sprawl_excluded,
        "sample_files": [f["path"] for f in included_files[:20]],
    }
    digest_bytes = json.dumps(body, sort_keys=True).encode("utf-8")
    body["seal"] = _seal(digest_bytes)

    note = (
        f"receipt: build_linux_packages | profile=junioros-6.18-{profile} "
        f"| modules={len(included_repos)} | files={len(included_files)} "
        f"| bytes={total_bytes} | excluded_sprawl={sprawl_excluded} "
        f"| vmlinuz=false iso=false ml_kem=false"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(body["seal"]["sha256"][:16]))
    h.update(note.encode("utf-8"))
    body["note"] = note
    body["close"] = h.hexdigest()[:16]
    return body


def selftest() -> Dict[str, Any]:
    lean = build_profile_manifest("lean")
    full = build_profile_manifest("full")
    assert lean["included_module_count"] == 6, lean["included_module_count"]
    assert full["included_module_count"] == 23, full["included_module_count"]
    assert lean["total_bytes"] < full["total_bytes"]
    assert lean["target_contract"]["vmlinuz"] is False
    assert full["target_contract"]["iso"] is False
    assert lean["flags"]["ml_kem"] is False and full["flags"]["ue5_launch"] is False
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "lean": {
            "profile_id": lean["profile_id"],
            "modules": lean["included_module_count"],
            "files": lean["file_count"],
            "bytes": lean["total_bytes"],
            "root_sprawl_excluded": lean["root_sprawl_excluded"],
            "close": lean["close"],
        },
        "full": {
            "profile_id": full["profile_id"],
            "modules": full["included_module_count"],
            "files": full["file_count"],
            "bytes": full["total_bytes"],
            "root_sprawl_excluded": full["root_sprawl_excluded"],
            "close": full["close"],
        },
        "close": full["close"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build Lean & Full JuniorOS 6.18 overlay package manifests")
    ap.add_argument("--profile", choices=("lean", "full", "both"), default="both")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--write-manifests", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0

    targets = ["lean", "full"] if args.profile == "both" else [args.profile]
    out: Dict[str, Any] = {}
    for prof in targets:
        man = build_profile_manifest(prof)
        out[prof] = {
            "profile_id": man["profile_id"],
            "modules": man["included_module_count"],
            "files": man["file_count"],
            "bytes": man["total_bytes"],
            "root_sprawl_excluded": man["root_sprawl_excluded"],
            "sha256": man["seal"]["sha256"],
            "close": man["close"],
        }
        if args.write_manifests:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            dest = args.output_dir / f"junioros_618_{prof}.json"
            dest.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
            out[prof]["written_to"] = str(dest)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
