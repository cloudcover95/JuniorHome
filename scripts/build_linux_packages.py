#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Deterministic JuniorOS 6.18 & Complete JuniorHome Suite Package Builder.

Builds reproducible JSON manifests and optional deterministic `.tar.gz` bundles for:
  - junioros-6.18-lean        : core 6 public pins, runtimes [os, vault, notes], T0/T1, JUNIOR_SVD=0
  - junioros-6.18-full        : 23 buildable public pins, all 6 runtimes, T0/T1/T2 + GTK4 .deb spec
  - juniorhome-suite-complete : complete dual-target (Apple Silicon M1-M4 + JuniorOS 6.18) home suite
                                covering Tracks A-H, C11/NEON trit_mcp source tree, hardened loopback
                                desktop UI, R1 JuniorDeck CAD/DFM, benchmark suite, and JUNIOR_SVD=0.

Honors JuniorOS overlay contract: vmlinuz=False, iso=False, zero container sockets,
bind=127.0.0.1, ml_kem=False, ue5_launch=False, excludes dated root advance_* sprawl.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
DETERMINISTIC_MTIME = 1766620800  # 2025-12-25T00:00:00Z fixed epoch for reproducible archives
REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "catalog" / "repos.json"
DEFAULT_OUT_DIR = REPO_ROOT / "config" / "image_profiles"

LEAN_RUNTIMES = ["os", "vault", "notes"]
FULL_RUNTIMES = ["vault", "media", "notes", "stock", "cad", "os"]
EXCLUDED_REPOS = {"JuniorSolana", "JuniorCloud"}
WEB3NODE_GATE_FILES = [
    "web3node/deck_port.py",
    "web3node/deck_usb.py",
    "web3node/trit_wave.py",
    "web3node/trit_mesh.py",
    "web3node/trit_cache.py",
    "web3node/test_trit_cache.py",
    "web3node/pio_sm.py",
    "web3node/cli.py",
    "web3node/pick.py",
    "web3node/deck_cli.py",
    "web3node/lean.py",
    "web3node/os_shell.py",
    "web3node/digest.py",
    "web3node/engine.py",
    "web3node/web3_mesh.py",
    "app/serve.py",
    "ports/i2sd_home_hook_acceptance.py",
]
SKIP_WALK_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "archive",
    "dist",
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
    if low.startswith("config/image_profiles/") or low.startswith("dist/"):
        return True
    if low.endswith(".so") or low.endswith(".dylib") or low.endswith(".stl"):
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


def _collect_profile_files(include_roots: List[str]) -> List[Dict[str, Any]]:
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
    return included_files


def _profile_spec(profile: str, repos: List[Dict[str, Any]]) -> Tuple[str, List[str], List[str], List[str], int, List[str], Dict[str, Any]]:
    if profile == "lean":
        return (
            "junioros-6.18-lean",
            [r["name"] for r in repos if r.get("image") == "lean"],
            list(LEAN_RUNTIMES),
            ["T0", "T1"],
            0,
            [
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
                "kernel/ui",
                "kernel/engines/omni_svd_tda.py",
                "kernel/engines/coach_swarm_rail.py",
                "kernel/engines/fsd_drive_rail.py",
                "kernel/engines/omega_spatial_rail.py",
                "kernel/engines/federation_touring_sea_rail.py",
                "kernel/engines/calendar_automation_rail.py",
                "src/juniorhome/workflow_engine.py",
                "ui",
                *WEB3NODE_GATE_FILES,
                "vaults/templates/swarm-recipe.md",
                "src/juniorctl_recursive_pin.py",
                "scripts/osai_gate_prod.py",
            ],
            {
                "base": "JuniorOS Linux 6.18 userspace overlay (cloudcover95/JuniorLLM rails/linux)",
                "packaging_spec": "overlay-tarball-manifest",
                "vmlinuz": False,
                "iso": False,
                "docker_default": False,
                "actions_required": False,
            },
        )
    if profile == "full":
        return (
            "junioros-6.18-full",
            [r["name"] for r in repos if r["name"] not in EXCLUDED_REPOS],
            list(FULL_RUNTIMES),
            ["T0", "T1", "T2"],
            1,
            [
                "config",
                "catalog",
                ".trit",
                "ports",
                "brain",
                "junioros",
                "web3node/inference_viewports.py",
                "web3node/mce_node.py",
                *WEB3NODE_GATE_FILES,
                "kernel",
                "native/jhcore",
                "native/jhapp",
                "native/packaging",
                "ui",
                "vaults",
                "src/physiomanifold",
                "src/bitnet",
                "src/manifolds",
                "src/neuromorphic",
                "src/juniorhome/datalake.py",
                "src/juniorhome/datalake_manager.py",
                "src/juniorhome/datalake_integration.py",
                "src/juniorhome/workflow_engine.py",
                "src/tri_state_execution_engine.py",
                "src/sovereign_edge_orchestrator.py",
                "src/juniorctl_recursive_pin.py",
                "scripts/osai_gate_prod.py",
                "scripts/osai_suite_prod.py",
                "scripts/pin_registry_inject.py",
                "scripts/build_linux_packages.py",
                "scripts/automate_4b_campaign.py",
            ],
            {
                "base": "JuniorOS Linux 6.18 userspace overlay (cloudcover95/JuniorLLM rails/linux)",
                "packaging_spec": "native/packaging/build-deb.sh",
                "vmlinuz": False,
                "iso": False,
                "docker_default": False,
                "actions_required": False,
            },
        )
    if profile == "suite":
        return (
            "juniorhome-suite-complete",
            [r["name"] for r in repos if r["name"] not in EXCLUDED_REPOS],
            list(FULL_RUNTIMES),
            ["T0", "T1", "T2", "T3-header-only"],
            0,
            [
                "Makefile",
                "pyproject.toml",
                "README.md",
                "lean_read.py",
                "BitNet-Intel/WorkflowEngine.py",
                "app",
                "blender_ext",
                "config",
                "catalog",
                ".trit",
                "ports",
                "brain",
                "junioros",
                "cad",
                "packs",
                "surfaces",
                "trit_mcp",
                "web3node/inference_viewports.py",
                "web3node/mce_node.py",
                *WEB3NODE_GATE_FILES,
                "kernel",
                "native",
                "ui",
                "vaults",
                "docs/arch_state.toml",
                "docs/DECK_BOM.md",
                "docs/JUNIORHOME_COMPLETE_SUITE.md",
                "src/junioragi",
                "src/physiomanifold",
                "src/bitnet",
                "src/manifolds",
                "src/neuromorphic",
                "src/juniorhome/datalake.py",
                "src/juniorhome/datalake_manager.py",
                "src/juniorhome/datalake_integration.py",
                "src/juniorhome/workflow_engine.py",
                "src/tri_state_execution_engine.py",
                "src/sovereign_edge_orchestrator.py",
                "src/juniorctl_recursive_pin.py",
                "scripts/osai_gate_prod.py",
                "scripts/osai_suite_prod.py",
                "scripts/pin_registry_inject.py",
                "scripts/build_linux_packages.py",
                "scripts/test_build_linux_packages.py",
                "scripts/juniorhome_doctor.py",
                "scripts/automate_4b_campaign.py",
                "scripts/agy_local.py",
                "scripts/ollama_loopback_env.sh",
                "scripts/bench_juniorhome_architecture.py",
            ],
            {
                "base": "Dual-target Apple Silicon M1-M4 (arm64 macOS/Asahi) + JuniorOS Linux 6.18 userspace overlay",
                "packaging_spec": "reproducible-tar.gz + native/packaging/build-deb.sh",
                "host_targets": [
                    "apple-silicon-m1-m4-arm64",
                    "junioros-linux-6.18-userspace-overlay",
                ],
                "tracks_locked": ["A", "B", "C1", "C2", "D", "E", "F", "G", "H", "Gate1", "Gate3", "Gate5", "R1"],
                "svd_sole_fp32_exception": "web3node_stellations_only",
                "sibling_integrations": [
                    "JuniorLLM (T67+ juniorctl, rails/linux/i2sd :8767, rails/linux/hook :8770)",
                    "BitNet-mlx (TQ2_0 / trit_pack_4b ternary slices, model_pull=false)",
                    "FrameForge2D (v0.4.2 <80W 60Hz HTML5 Canvas, ?elev=1, scale_knockback=false)",
                    "JuniorClimbs (offline session gate, loopback 127.0.0.1 API)",
                    "JuniorMemSys-Suite (MSIS memory palace & close-chained vault)",
                ],
                "vmlinuz": False,
                "iso": False,
                "docker_default": False,
                "actions_required": False,
            },
        )
    raise ValueError(f"Unsupported profile: {profile}")


def build_profile_manifest(
    profile: str,
    prev_tip: str = "037a6f0",
    include_full_file_list: bool = False,
) -> Dict[str, Any]:
    repos = _load_catalog()
    profile_id, included_repos, runtimes, tiers, junior_svd, include_roots, target_contract = _profile_spec(profile, repos)
    included_files = _collect_profile_files(include_roots)
    total_bytes = sum(f["bytes"] for f in included_files)

    sprawl_excluded = sum(
        1
        for fp in REPO_ROOT.iterdir()
        if fp.is_file() and _is_excluded_rel(fp.name)
    )
    if sprawl_excluded == 0 and (REPO_ROOT / "SUITE_MANIFEST.json").is_file():
        try:
            sprawl_excluded = int(
                json.loads((REPO_ROOT / "SUITE_MANIFEST.json").read_text(encoding="utf-8")).get("root_sprawl_excluded", 0)
            )
        except Exception:
            sprawl_excluded = 0

    body: Dict[str, Any] = {
        "protocol": PROTOCOL,
        "profile_id": profile_id,
        "target_contract": target_contract,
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
        f"receipt: build_linux_packages | profile={profile_id} "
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
    if include_full_file_list:
        body["files"] = included_files
    return body


def build_deterministic_suite_tarball(out_tar_gz: Path, profile: str = "suite") -> Dict[str, Any]:
    """Write a bit-for-bit reproducible `.tar.gz` archive for the requested profile."""
    manifest = build_profile_manifest(profile, include_full_file_list=True)
    files: List[Dict[str, Any]] = manifest.pop("files", [])
    prefix = manifest["profile_id"]

    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    with out_tar_gz.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(mode="w", fileobj=gz_fh, format=tarfile.PAX_FORMAT) as tf:
                ti_man = tarfile.TarInfo(name=f"{prefix}/SUITE_MANIFEST.json")
                ti_man.size = len(manifest_bytes)
                ti_man.mtime = DETERMINISTIC_MTIME
                ti_man.mode = 0o644
                ti_man.uid = 0
                ti_man.gid = 0
                ti_man.uname = "cloudcover95"
                ti_man.gname = "cloudcover95"
                tf.addfile(ti_man, io.BytesIO(manifest_bytes))

                for entry in files:
                    rel = entry["path"]
                    src = REPO_ROOT / rel
                    data = src.read_bytes()
                    ti = tarfile.TarInfo(name=f"{prefix}/{rel}")
                    ti.size = len(data)
                    ti.mtime = DETERMINISTIC_MTIME
                    ti.mode = 0o755 if (os.access(src, os.X_OK) or rel.endswith(".sh")) else 0o644
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = "cloudcover95"
                    ti.gname = "cloudcover95"
                    tf.addfile(ti, io.BytesIO(data))

    archive_bytes = out_tar_gz.read_bytes()
    archive_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    return {
        "profile_id": prefix,
        "archive_path": str(out_tar_gz),
        "archive_bytes": len(archive_bytes),
        "packaged_files": len(files) + 1,
        "archive_sha256": archive_sha256,
        "manifest_close": manifest["close"],
    }


def selftest() -> Dict[str, Any]:
    lean = build_profile_manifest("lean")
    full = build_profile_manifest("full")
    suite = build_profile_manifest("suite")
    assert lean["included_module_count"] == 6, lean["included_module_count"]
    assert full["included_module_count"] == 23, full["included_module_count"]
    assert suite["included_module_count"] == 23, suite["included_module_count"]
    assert lean["total_bytes"] < full["total_bytes"] < suite["total_bytes"]
    assert lean["target_contract"]["vmlinuz"] is False
    assert full["target_contract"]["iso"] is False
    assert suite["flags"]["junior_svd_env"] == 0
    assert lean["flags"]["ml_kem"] is False and full["flags"]["ue5_launch"] is False

    with tempfile.TemporaryDirectory() as td:
        t1 = Path(td) / "s1.tar.gz"
        t2 = Path(td) / "s2.tar.gz"
        b1 = build_deterministic_suite_tarball(t1, profile="suite")
        b2 = build_deterministic_suite_tarball(t2, profile="suite")
        assert b1["archive_sha256"] == b2["archive_sha256"], "Suite tarball must be bit-for-bit reproducible"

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
        "suite": {
            "profile_id": suite["profile_id"],
            "modules": suite["included_module_count"],
            "files": suite["file_count"],
            "bytes": suite["total_bytes"],
            "archive_bytes": b1["archive_bytes"],
            "archive_sha256": b1["archive_sha256"],
            "reproducible_tarball": True,
            "close": suite["close"],
        },
        "close": suite["close"],
    }


def _manifest_filename(prof: str) -> str:
    if prof == "suite":
        return "juniorhome_suite_complete.json"
    return f"junioros_618_{prof}.json"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build Lean, Full & Complete Suite JuniorHome package manifests")
    ap.add_argument("--profile", choices=("lean", "full", "suite", "both", "all"), default="all")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--write-manifests", action="store_true")
    ap.add_argument("--bundle-tar", type=Path, default=None, help="Optional output path for reproducible suite .tar.gz")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0

    if args.profile == "both":
        targets = ["lean", "full"]
    elif args.profile == "all":
        targets = ["lean", "full", "suite"]
    else:
        targets = [args.profile]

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
            dest = args.output_dir / _manifest_filename(prof)
            dest.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
            out[prof]["written_to"] = str(dest)

    if args.bundle_tar is not None:
        tar_prof = "suite" if "suite" in targets else targets[-1]
        out["bundle"] = build_deterministic_suite_tarball(args.bundle_tar, profile=tar_prof)

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
