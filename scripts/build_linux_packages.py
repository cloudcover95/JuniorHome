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
  - goldend-osai-omega-software : canonical JuniorGOOS deployment of the complete suite (legacy
                                `juniorhome-suite-complete` content + `bench/landsea/`), carrying
                                `JuniorGOOS` / `goldend-osai-omega-software` identity metadata,
                                per-file SHA-256SUMS, and a DEPLOYMENT.json receipt.

Profiles `lean`, `full`, and `suite` keep their legacy `profile_id` values and artifact names;
they additionally carry the additive `deployment_identity` block. `--verify` checks manifest
seals, per-file SHA-256 digests, and `/tmp`-isolated extraction readiness.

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
OS_TARGET = "JuniorGOOS"
SOFTWARE_SUITE = "goldend-osai-omega-software"
PACKAGE_FAMILY = "goldend-osai-omega-software"
CANONICAL_PROFILE = "juniorgoos"
CANONICAL_PROFILE_ID = "goldend-osai-omega-software"
CANONICAL_ARTIFACT = "goldend-osai-omega-software.tar.gz"
CANONICAL_ALIAS_ARTIFACT = "juniorgoos.tar.gz"
LEGACY_SUITE_ARTIFACT = "juniorhome-suite-complete.tar.gz"
PROFILE_ALIASES = {
    "goos": "juniorgoos",
    "juniorgoos": "juniorgoos",
    "goldend-osai-omega-software": "juniorgoos",
    "goldend_osai_omega_software": "juniorgoos",
}
PROFILE_CHOICES = (
    "lean", "full", "suite", "both", "all",
    "juniorgoos", "goos", "goldend-osai-omega-software",
)
CORE_STACK_PATHS = [
    "kernel/ui/desktop_server.py",
    "ui/desktop.html",
    "ui/deck.html",
    "ui/DECK_MANIFEST.json",
    "ports/compute_env.py",
    "ports/mcp_os_mce_rail.py",
    "ports/goldend_agi_workflow.py",
    "ports/telemetry_rail.py",
    "ports/landsea_bridge.py",
    "ports/seal_registry.py",
    "ports/seal_manifest.tsv",
    "ports/brain/brain_4b.py",
    "ports/brain/obsidian_ledger.py",
    "ports/osai/juniorllm/engine.py",
    "ports/goldend_local_infer.py",
    "ports/workflows/activepieces_trit_flows.py",
    "ports/workflows/temporal_trit_durable.py",
    "ports/workflows/tri_pack_orchestrator.py",
    "src/juniorhome/workflow_engine.py",
    "bench/landsea/sim.py",
    "bench/landsea/kernel_bridge.py",
    "bench/landsea/kernel_c/landsea_kernel.c",
    "scripts/juniorhome_doctor.py",
    "scripts/build_linux_packages.py",
]
ENGINE_RAIL_COUNT = 14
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
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
}
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".env")
SECRET_NAMES = {".env", "id_rsa", "id_ed25519", "credentials.json", "secrets.json"}


def _is_excluded_rel(rel: str) -> bool:
    name = os.path.basename(rel)
    low = rel.lower()
    if low.startswith("dist/"):
        return True
    if low.startswith("config/image_profiles/") and PROFILE_MANIFESTS_EXCLUDED:
        # Legacy lean/full/suite manifests keep excluding generated profiles so their
        # seals never depend on previously written profile JSON (no self-reference).
        return True
    if low.endswith(".so") or low.endswith(".dylib") or low.endswith(".stl"):
        return True
    if low.endswith(".pyc") or low.endswith(SECRET_SUFFIXES) or name in SECRET_NAMES:
        return True
    if any(part.startswith(".cache") for part in low.split("/")):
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


PROFILE_MANIFESTS_EXCLUDED = True  # constant: generated profiles are never picked up by directory walks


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


def deployment_identity(profile_id: str) -> Dict[str, Any]:
    """Canonical JuniorGOOS / goldend-osai-omega-software deployment identity."""
    return {
        "os_target": OS_TARGET,
        "software_suite": SOFTWARE_SUITE,
        "package_family": PACKAGE_FAMILY,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "bios_kernel_v00_ready": False,
        "paper_only": True,
        "model_pull": False,
        "ue5_launch": False,
        "ml_kem": False,
        "profile_id": profile_id,
        "canonical_profile_id": CANONICAL_PROFILE_ID,
        "canonical_artifact": CANONICAL_ARTIFACT,
        "alias_artifacts": [CANONICAL_ALIAS_ARTIFACT, LEGACY_SUITE_ARTIFACT],
        "legacy_profile_id": "juniorhome-suite-complete",
        "kernel_boundary": "ring-3 user-space overlay; never a BIOS/UEFI kernel boot image",
    }


def normalize_profile(profile: str) -> str:
    return PROFILE_ALIASES.get(profile, profile)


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
    if profile == CANONICAL_PROFILE:
        spec = list(_profile_spec("suite", repos))
        spec[0] = CANONICAL_PROFILE_ID
        roots = list(spec[5])
        if "bench/landsea" not in roots:
            roots.append("bench/landsea")
        spec[5] = roots
        contract = dict(spec[6])
        contract["base"] = (
            "JuniorGOOS user-space deployment of goldend-osai-omega-software "
            "(Apple Silicon M1-M4 arm64 + JuniorOS Linux 6.18 userspace overlay)"
        )
        contract["os_target"] = OS_TARGET
        contract["software_suite"] = SOFTWARE_SUITE
        contract["userspace_only"] = True
        contract["bios_kernel_boot"] = False
        contract["legacy_profile_id"] = "juniorhome-suite-complete"
        spec[6] = contract
        return tuple(spec)  # type: ignore[return-value]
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
                "bench/landsea",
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


BUNDLED_LEGACY_PROFILES = (
    "config/image_profiles/junioros_618_lean.json",
    "config/image_profiles/junioros_618_full.json",
    "config/image_profiles/juniorhome_suite_complete.json",
)


def _with_legacy_profiles(included_files: List[Dict[str, Any]], profile: str) -> List[Dict[str, Any]]:
    """Ship the legacy profile JSON files inside the suite / canonical JuniorGOOS bundle.

    Only legacy profiles (lean/full/suite) are bundled: they are generated with
    `config/image_profiles/` excluded, so their bytes never depend on the canonical
    manifest. The canonical `goldend_osai_omega_software.json` / `juniorgoos.json`
    are deliberately not bundled, which avoids a manifest describing itself.
    """
    seen = {f["path"] for f in included_files}
    wanted = BUNDLED_LEGACY_PROFILES if profile == CANONICAL_PROFILE else BUNDLED_LEGACY_PROFILES[:2]
    for rel in wanted:
        fp = REPO_ROOT / rel
        if rel not in seen and fp.is_file() and not fp.is_symlink():
            included_files.append({"path": rel, "bytes": fp.stat().st_size})
            seen.add(rel)
    included_files.sort(key=lambda r: r["path"])
    return included_files


def build_profile_manifest(
    profile: str,
    prev_tip: str = "037a6f0",
    include_full_file_list: bool = False,
) -> Dict[str, Any]:
    profile = normalize_profile(profile)
    repos = _load_catalog()
    profile_id, included_repos, runtimes, tiers, junior_svd, include_roots, target_contract = _profile_spec(profile, repos)
    # The canonical JuniorGOOS bundle ships config/image_profiles/*.json (written in a
    # first pass with profiles excluded) so extracted standalone trees satisfy the
    # JuniorOS image-profile probes in ports/mcp_os_mce_rail.py and telemetry.
    included_files = _collect_profile_files(include_roots)
    if profile in (CANONICAL_PROFILE, "suite"):
        included_files = _with_legacy_profiles(included_files, profile)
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
        "os_target": OS_TARGET,
        "software_suite": SOFTWARE_SUITE,
        "package_family": PACKAGE_FAMILY,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "deployment_identity": deployment_identity(profile_id),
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


def _tar_add_bytes(tf: tarfile.TarFile, name: str, data: bytes, mode: int = 0o644) -> None:
    ti = tarfile.TarInfo(name=name)
    ti.size = len(data)
    ti.mtime = DETERMINISTIC_MTIME
    ti.mode = mode
    ti.uid = 0
    ti.gid = 0
    ti.uname = "cloudcover95"
    ti.gname = "cloudcover95"
    tf.addfile(ti, io.BytesIO(data))


def build_deterministic_suite_tarball(out_tar_gz: Path, profile: str = "suite") -> Dict[str, Any]:
    """Write a bit-for-bit reproducible `.tar.gz` archive for the requested profile.

    The canonical JuniorGOOS profile additionally embeds `SHA256SUMS` (per-file
    digests) and `DEPLOYMENT.json` (JuniorGOOS / goldend-osai-omega-software receipt).
    """
    profile = normalize_profile(profile)
    manifest = build_profile_manifest(profile, include_full_file_list=True)
    files: List[Dict[str, Any]] = manifest.pop("files", [])
    prefix = manifest["profile_id"]
    canonical = profile == CANONICAL_PROFILE

    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    sums: List[str] = [f"{hashlib.sha256(manifest_bytes).hexdigest()}  SUITE_MANIFEST.json"]
    payloads: List[Tuple[str, bytes, int]] = []
    for entry in files:
        rel = entry["path"]
        src = REPO_ROOT / rel
        data = src.read_bytes()
        mode = 0o755 if (os.access(src, os.X_OK) or rel.endswith(".sh")) else 0o644
        payloads.append((rel, data, mode))
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
    sums_bytes = ("\n".join(sorted(sums, key=lambda ln: ln.split("  ", 1)[1])) + "\n").encode("utf-8")

    deployment = {
        **deployment_identity(prefix),
        "receipt": "goldend_osai_omega_software_deployment",
        "manifest_close": manifest["close"],
        "manifest_sha256": manifest["seal"]["sha256"],
        "sha256sums_sha256": hashlib.sha256(sums_bytes).hexdigest(),
        "packaged_source_files": len(files),
        "install_hint": "extract anywhere (e.g. /tmp) and run: python3 scripts/juniorhome_doctor.py --selftest",
        "verify_hint": "python3 scripts/build_linux_packages.py --verify <archive.tar.gz>",
    }
    deployment_bytes = (json.dumps(deployment, indent=2, sort_keys=True) + "\n").encode("utf-8")

    with out_tar_gz.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(mode="w", fileobj=gz_fh, format=tarfile.PAX_FORMAT) as tf:
                _tar_add_bytes(tf, f"{prefix}/SUITE_MANIFEST.json", manifest_bytes)
                if canonical:
                    _tar_add_bytes(tf, f"{prefix}/DEPLOYMENT.json", deployment_bytes)
                    _tar_add_bytes(tf, f"{prefix}/SHA256SUMS", sums_bytes)
                for rel, data, mode in payloads:
                    _tar_add_bytes(tf, f"{prefix}/{rel}", data, mode)

    archive_bytes = out_tar_gz.read_bytes()
    archive_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    extra = 2 if canonical else 0
    return {
        "profile_id": prefix,
        "os_target": OS_TARGET,
        "software_suite": SOFTWARE_SUITE,
        "package_family": PACKAGE_FAMILY,
        "userspace_only": True,
        "bios_kernel_boot": False,
        "archive_path": str(out_tar_gz),
        "archive_bytes": len(archive_bytes),
        "packaged_files": len(files) + 1 + extra,
        "archive_sha256": archive_sha256,
        "manifest_close": manifest["close"],
    }


def write_sha256sums_sidecar(archive: Path) -> Path:
    """Write `<archive>.sha256` next to a built archive (sha256sum-compatible)."""
    side = archive.with_name(archive.name + ".sha256")
    side.write_text(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n", encoding="utf-8")
    return side


def _safe_member(name: str) -> bool:
    parts = Path(name).parts
    return not name.startswith("/") and ".." not in parts and "\\" not in name


def verify_manifest_seal(man: Dict[str, Any]) -> bool:
    body = {k: v for k, v in man.items() if k not in ("seal", "note", "close", "files")}
    return _seal(json.dumps(body, sort_keys=True).encode("utf-8")) == man.get("seal")


def _identity_ok(man: Dict[str, Any]) -> bool:
    ident = man.get("deployment_identity") or {}
    return (
        man.get("os_target") == OS_TARGET
        and man.get("software_suite") == SOFTWARE_SUITE
        and man.get("package_family") == PACKAGE_FAMILY
        and man.get("protocol") == PROTOCOL
        and man.get("rate") == RATE
        and man.get("bind_host") == BIND_HOST
        and man.get("userspace_only") is True
        and man.get("bios_kernel_boot") is False
        and ident.get("os_target") == OS_TARGET
        and ident.get("software_suite") == SOFTWARE_SUITE
        and ident.get("paper_only") is True
        and ident.get("model_pull") is False
        and ident.get("ue5_launch") is False
        and ident.get("ml_kem") is False
        and (man.get("flags") or {}).get("model_pull") is False
        and (man.get("target_contract") or {}).get("vmlinuz") is False
    )


def verify_archive(archive: Path, run_selftests: bool = False) -> Dict[str, Any]:
    """Verify a package archive and its `/tmp`-isolated extraction readiness."""
    import subprocess

    archive = Path(archive)
    checks: Dict[str, bool] = {}
    details: Dict[str, Any] = {"archive": archive.name}
    checks["archive_present"] = archive.is_file()
    if not checks["archive_present"]:
        return {"ok": False, "checks": checks, **details}
    details["archive_bytes"] = archive.stat().st_size
    details["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory(prefix="juniorgoos-verify-", dir="/tmp") as td:
        root = Path(td)
        details["extract_dir_isolated_tmp"] = str(root).startswith("/tmp/")
        with tarfile.open(archive, "r:gz") as tf:
            members = tf.getmembers()
            checks["safe_member_paths"] = all(_safe_member(m.name) and (m.isfile() or m.isdir()) for m in members)
            if not checks["safe_member_paths"]:
                return {"ok": False, "checks": checks, **details}
            try:
                tf.extractall(root, filter="data")
            except TypeError:  # Python < 3.12
                tf.extractall(root)
        tops = sorted(p.name for p in root.iterdir() if p.is_dir())
        checks["single_top_level_dir"] = len(tops) == 1
        top = root / tops[0] if tops else root
        details["archive_root"] = tops[0] if tops else None
        man_path = top / "SUITE_MANIFEST.json"
        checks["suite_manifest_present"] = man_path.is_file()
        man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else {}
        details["profile_id"] = man.get("profile_id")
        checks["manifest_seal_valid"] = bool(man) and verify_manifest_seal(man)
        checks["juniorgoos_identity"] = bool(man) and _identity_ok(man)

        packaged = sorted(
            str(p.relative_to(top)) for p in top.rglob("*") if p.is_file()
        )
        details["extracted_files"] = len(packaged)
        details["extracted_bytes"] = sum((top / r).stat().st_size for r in packaged)

        sums_path = top / "SHA256SUMS"
        if sums_path.is_file():
            expected = {}
            for line in sums_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    digest, rel = line.split("  ", 1)
                    expected[rel] = digest
            bad = [
                rel for rel, digest in expected.items()
                if not (top / rel).is_file() or hashlib.sha256((top / rel).read_bytes()).hexdigest() != digest
            ]
            unlisted = [r for r in packaged if r not in expected and r not in ("SHA256SUMS", "DEPLOYMENT.json")]
            checks["sha256sums_match"] = not bad and not unlisted
            details["sha256sums_entries"] = len(expected)
            details["sha256sums_mismatches"] = bad[:10]
        else:
            details["sha256sums_entries"] = 0
            checks["sha256sums_match"] = man.get("profile_id") != CANONICAL_PROFILE_ID

        dep_path = top / "DEPLOYMENT.json"
        if dep_path.is_file():
            dep = json.loads(dep_path.read_text(encoding="utf-8"))
            checks["deployment_receipt_identity"] = (
                dep.get("os_target") == OS_TARGET
                and dep.get("software_suite") == SOFTWARE_SUITE
                and dep.get("userspace_only") is True
                and dep.get("bios_kernel_boot") is False
                and dep.get("manifest_sha256") == (man.get("seal") or {}).get("sha256")
            )
        else:
            checks["deployment_receipt_identity"] = man.get("profile_id") != CANONICAL_PROFILE_ID

        missing = [rel for rel in CORE_STACK_PATHS if not (top / rel).is_file()]
        engines = sorted((top / "kernel" / "engines").glob("*.py"))
        details["engine_files"] = len([e for e in engines if e.name != "__init__.py"])
        if man.get("profile_id") in (CANONICAL_PROFILE_ID, "juniorhome-suite-complete"):
            checks["core_stack_present"] = not missing and details["engine_files"] >= ENGINE_RAIL_COUNT
        details["core_stack_missing"] = missing
        checks["no_transient_or_secret_files"] = not any(
            "__pycache__" in r or r.endswith((".pyc", ".so", ".pem", ".key")) or r.startswith("dist/")
            or Path(r).name in SECRET_NAMES
            for r in packaged
        )
        prof_dir = top / "config" / "image_profiles"
        if man.get("profile_id") == CANONICAL_PROFILE_ID:
            # lean + full are required (JuniorOS probes); the suite profile is bundled
            # when available but is absent when rebuilding inside an extracted legacy tree.
            checks["legacy_image_profiles_bundled"] = all(
                (top / rel).is_file() for rel in BUNDLED_LEGACY_PROFILES[:2]
            )
            checks["canonical_profiles_not_self_bundled"] = not (
                (prof_dir / "goldend_osai_omega_software.json").exists()
                or (prof_dir / "juniorgoos.json").exists()
            )
        elif man.get("profile_id") == "juniorhome-suite-complete":
            checks["lean_full_image_profiles_bundled"] = all(
                (top / rel).is_file() for rel in BUNDLED_LEGACY_PROFILES[:2]
            )
            checks["suite_profile_not_self_bundled"] = not (
                prof_dir / "juniorhome_suite_complete.json"
            ).exists()
        else:
            checks["image_profiles_excluded_from_bundle"] = not prof_dir.exists()

        if run_selftests:
            results: Dict[str, Any] = {}
            for label, cmd in EXTRACTED_SELFTESTS:
                try:
                    proc = subprocess.run(
                        [sys.executable, *cmd], cwd=str(top), capture_output=True, text=True, timeout=600,
                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                    )
                    results[label] = {"ok": proc.returncode == 0, "returncode": proc.returncode}
                    if proc.returncode != 0:
                        results[label]["stderr_tail"] = proc.stderr[-600:]
                except Exception as exc:  # pragma: no cover - defensive
                    results[label] = {"ok": False, "error": type(exc).__name__}
            details["extracted_selftests"] = results
            checks["extracted_selftests_pass"] = all(v["ok"] for v in results.values())

    ok = all(checks.values())
    note = (
        f"receipt: build_linux_packages verify | profile={details.get('profile_id')} "
        f"| os_target={OS_TARGET} | suite={SOFTWARE_SUITE} | files={details.get('extracted_files')} "
        f"| ok={ok} | userspace_only=true bios_kernel_boot=false"
    )
    return {
        "protocol": PROTOCOL,
        "ok": ok,
        "verify": "PASS" if ok else "FAIL",
        "os_target": OS_TARGET,
        "software_suite": SOFTWARE_SUITE,
        "checks": checks,
        **details,
        "note": note,
        "close": hashlib.sha256(note.encode("utf-8")).hexdigest()[:16],
    }


EXTRACTED_SELFTESTS: List[Tuple[str, List[str]]] = [
    ("compute_env", ["ports/compute_env.py", "--selftest"]),
    ("mcp_os_mce_rail", ["ports/mcp_os_mce_rail.py", "--selftest"]),
    ("goldend_agi_workflow", ["ports/goldend_agi_workflow.py", "--selftest"]),
    ("landsea_federation", ["ports/landsea_bridge.py", "--federation-check"]),
    ("desktop_server", ["kernel/ui/desktop_server.py", "--selftest"]),
    ("orchestrator", ["kernel/runtimes/orchestrator.py", "--selftest"]),
    ("juniorhome_doctor", ["scripts/juniorhome_doctor.py", "--selftest"]),
]


def verify_committed_profiles(profile_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Check committed `config/image_profiles/*.json` seals and JuniorGOOS identity."""
    profile_dir = Path(profile_dir) if profile_dir else DEFAULT_OUT_DIR
    out: Dict[str, Any] = {}
    for name in (
        "junioros_618_lean.json",
        "junioros_618_full.json",
        "juniorhome_suite_complete.json",
        "goldend_osai_omega_software.json",
        "juniorgoos.json",
    ):
        p = profile_dir / name
        if not p.is_file():
            out[name] = {"present": False}
            continue
        try:
            man = json.loads(p.read_text(encoding="utf-8"))
            out[name] = {
                "present": True,
                "profile_id": man.get("profile_id"),
                "seal_valid": verify_manifest_seal(man),
                "juniorgoos_identity": _identity_ok(man),
            }
        except (OSError, ValueError):
            out[name] = {"present": True, "seal_valid": False, "error": "unreadable"}
    canonical = [out[n] for n in ("goldend_osai_omega_software.json", "juniorgoos.json")]
    ok = all(c.get("present") and c.get("seal_valid") and c.get("juniorgoos_identity") for c in canonical)
    legacy_ok = all(
        (not v.get("present")) or v.get("seal_valid")
        for n, v in out.items()
        if n.startswith(("junioros_618", "juniorhome_suite"))
    )
    return {"ok": ok and legacy_ok, "profiles": out}


def selftest() -> Dict[str, Any]:
    lean = build_profile_manifest("lean")
    full = build_profile_manifest("full")
    suite = build_profile_manifest("suite")
    goos = build_profile_manifest(CANONICAL_PROFILE)
    assert lean["included_module_count"] == 6, lean["included_module_count"]
    assert full["included_module_count"] == 23, full["included_module_count"]
    assert suite["included_module_count"] == 23, suite["included_module_count"]
    assert lean["total_bytes"] < full["total_bytes"] < suite["total_bytes"]
    assert lean["target_contract"]["vmlinuz"] is False
    assert full["target_contract"]["iso"] is False
    assert suite["flags"]["junior_svd_env"] == 0
    assert lean["flags"]["ml_kem"] is False and full["flags"]["ue5_launch"] is False
    for man in (lean, full, suite, goos):
        assert _identity_ok(man), man["profile_id"]
        assert verify_manifest_seal(man), man["profile_id"]
    assert goos["profile_id"] == CANONICAL_PROFILE_ID
    assert goos["file_count"] >= suite["file_count"]
    assert build_profile_manifest("goldend-osai-omega-software")["close"] == goos["close"]

    with tempfile.TemporaryDirectory() as td:
        t1 = Path(td) / "s1.tar.gz"
        t2 = Path(td) / "s2.tar.gz"
        b1 = build_deterministic_suite_tarball(t1, profile="suite")
        b2 = build_deterministic_suite_tarball(t2, profile="suite")
        assert b1["archive_sha256"] == b2["archive_sha256"], "Suite tarball must be bit-for-bit reproducible"
        g1 = Path(td) / CANONICAL_ARTIFACT
        g2 = Path(td) / ("again-" + CANONICAL_ARTIFACT)
        gb1 = build_deterministic_suite_tarball(g1, profile=CANONICAL_PROFILE)
        gb2 = build_deterministic_suite_tarball(g2, profile=CANONICAL_PROFILE)
        assert gb1["archive_sha256"] == gb2["archive_sha256"], "JuniorGOOS tarball must be reproducible"
        gv = verify_archive(g1)
        assert gv["ok"], gv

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
        "juniorgoos": {
            "profile_id": goos["profile_id"],
            "os_target": OS_TARGET,
            "software_suite": SOFTWARE_SUITE,
            "modules": goos["included_module_count"],
            "files": goos["file_count"],
            "bytes": goos["total_bytes"],
            "archive_bytes": gb1["archive_bytes"],
            "archive_sha256": gb1["archive_sha256"],
            "reproducible_tarball": True,
            "verify": gv["verify"],
            "userspace_only": True,
            "bios_kernel_boot": False,
            "close": goos["close"],
        },
        "close": suite["close"],
    }


def _manifest_filename(prof: str) -> str:
    prof = normalize_profile(prof)
    if prof == "suite":
        return "juniorhome_suite_complete.json"
    if prof == CANONICAL_PROFILE:
        return "goldend_osai_omega_software.json"
    return f"junioros_618_{prof}.json"


def _manifest_alias_filenames(prof: str) -> List[str]:
    if normalize_profile(prof) == CANONICAL_PROFILE:
        return ["juniorgoos.json"]
    return []


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build Lean, Full, Complete Suite & JuniorGOOS goldend-osai-omega-software package manifests"
    )
    ap.add_argument("--profile", choices=PROFILE_CHOICES, default="all")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--write-manifests", action="store_true")
    ap.add_argument("--bundle-tar", type=Path, default=None, help="Optional output path for reproducible suite .tar.gz")
    ap.add_argument(
        "--legacy-alias",
        action="store_true",
        help="Also write legacy/alias copies (juniorhome-suite-complete.tar.gz, juniorgoos.tar.gz) beside --bundle-tar",
    )
    ap.add_argument(
        "--verify",
        nargs="?",
        const="",
        default=None,
        metavar="ARCHIVE",
        help="Verify an archive (or build the JuniorGOOS archive into /tmp) incl. /tmp-isolated extraction",
    )
    ap.add_argument("--run-selftests", action="store_true", help="With --verify, run core selftests inside the extracted tree")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0

    if args.verify is not None:
        if args.verify:
            rep = verify_archive(Path(args.verify), run_selftests=args.run_selftests)
        else:
            with tempfile.TemporaryDirectory(prefix="juniorgoos-build-", dir="/tmp") as td:
                tmp_tar = Path(td) / CANONICAL_ARTIFACT
                build_deterministic_suite_tarball(tmp_tar, profile=CANONICAL_PROFILE)
                rep = verify_archive(tmp_tar, run_selftests=args.run_selftests)
            embedded = REPO_ROOT / "SUITE_MANIFEST.json"
            if embedded.is_file() and not (DEFAULT_OUT_DIR / "goldend_osai_omega_software.json").is_file():
                # Inside an extracted bundle the canonical profile JSON is not shipped
                # (a manifest cannot describe itself); verify the embedded manifest instead.
                man = json.loads(embedded.read_text(encoding="utf-8"))
                emb = {
                    "mode": "extracted_bundle",
                    "profile_id": man.get("profile_id"),
                    "seal_valid": verify_manifest_seal(man),
                    "juniorgoos_identity": _identity_ok(man),
                }
                emb["ok"] = emb["seal_valid"] and emb["juniorgoos_identity"]
                rep["committed_profiles"] = emb
            else:
                rep["committed_profiles"] = verify_committed_profiles()
            rep["ok"] = rep["ok"] and rep["committed_profiles"]["ok"]
            rep["verify"] = "PASS" if rep["ok"] else "FAIL"
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1

    profile = normalize_profile(args.profile)
    if profile == "both":
        targets = ["lean", "full"]
    elif profile == "all":
        targets = ["lean", "full", "suite", CANONICAL_PROFILE]
    else:
        targets = [profile]

    out: Dict[str, Any] = {}
    for prof in targets:
        man = build_profile_manifest(prof)
        out[prof] = {
            "profile_id": man["profile_id"],
            "os_target": man["os_target"],
            "software_suite": man["software_suite"],
            "modules": man["included_module_count"],
            "files": man["file_count"],
            "bytes": man["total_bytes"],
            "root_sprawl_excluded": man["root_sprawl_excluded"],
            "sha256": man["seal"]["sha256"],
            "close": man["close"],
        }
        if args.write_manifests:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            text = json.dumps(man, indent=2) + "\n"
            dest = args.output_dir / _manifest_filename(prof)
            dest.write_text(text, encoding="utf-8")
            out[prof]["written_to"] = str(dest)
            for alias in _manifest_alias_filenames(prof):
                (args.output_dir / alias).write_text(text, encoding="utf-8")
                out[prof].setdefault("aliases_written", []).append(str(args.output_dir / alias))

    if args.bundle_tar is not None:
        if CANONICAL_PROFILE in targets:
            tar_prof = CANONICAL_PROFILE
        elif "suite" in targets:
            tar_prof = "suite"
        else:
            tar_prof = targets[-1]
        bundle = build_deterministic_suite_tarball(args.bundle_tar, profile=tar_prof)
        bundle["sha256_sidecar"] = str(write_sha256sums_sidecar(args.bundle_tar))
        if args.legacy_alias:
            import shutil

            aliases = []
            if tar_prof == CANONICAL_PROFILE:
                # juniorgoos.tar.gz is a byte-identical alias of the canonical archive;
                # the legacy juniorhome-suite-complete.tar.gz keeps the legacy `suite`
                # layout (root juniorhome-suite-complete/) expected by older scripts.
                dst = args.bundle_tar.with_name(CANONICAL_ALIAS_ARTIFACT)
                if dst.resolve() != args.bundle_tar.resolve():
                    shutil.copyfile(args.bundle_tar, dst)
                    write_sha256sums_sidecar(dst)
                    aliases.append(str(dst))
                legacy = args.bundle_tar.with_name(LEGACY_SUITE_ARTIFACT)
                if legacy.resolve() != args.bundle_tar.resolve():
                    build_deterministic_suite_tarball(legacy, profile="suite")
                    write_sha256sums_sidecar(legacy)
                    aliases.append(str(legacy))
            bundle["aliases"] = aliases
        out["bundle"] = bundle

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
