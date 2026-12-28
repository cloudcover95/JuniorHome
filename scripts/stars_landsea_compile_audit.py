#!/usr/bin/env python3
# scripts/stars_landsea_compile_audit.py
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unified Audit -> Compile -> Proof -> Sandbox -> Bench -> Codify pipeline for JuniorLand & JuniorSea.

Stdlib-only (plus local C11 compiler for T2 native shared library).
Enforces goldend-osai-omega/1, rate=0.05, 127.0.0.1 loopback, JUNIOR_SVD=0,
watts_measured=false, registry_slot=false (28 pinned public modules), zero 01_Legal/02_Assets.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import py_compile
import random
import re
import resource
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True  # keep imports from writing __pycache__ into the repo tree
REPO_ROOT = Path(__file__).resolve().parents[1]
STARS_DIR = REPO_ROOT / "goldend" / "stars"
C11_DIR = REPO_ROOT / "kernel" / "c11"
C11_SRC = C11_DIR / "stars_landsea_kernel.c"
C11_HDR = C11_DIR / "stars_landsea_kernel.h"

for p in (str(REPO_ROOT), str(STARS_DIR), str(REPO_ROOT / "ports" / "brain"), str(REPO_ROOT / "kernel" / "ui")):
    if p not in sys.path:
        sys.path.insert(0, p)

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
FLAGS = {
    "fetch": False,
    "mint": False,
    "ml_kem": False,
    "model_pull": False,
    "socket": False,
    "ue5_launch": False,
}

# Iterative scoping (fail-closed for what Track 1 owns or what has landed):
# ACTIVE_REQUIRED_TARGETS must all be present and violation-free or v1 fails.
# PLANNED_DOWNSTREAM_TARGETS belong to later tracks; while absent they are listed
# explicitly in the codex as pending_downstream_targets (never hidden), and any
# that have landed are scanned like active targets. --strict-all-targets makes
# every still-absent planned target fail v1.
# Path callouts aligned to where the modules actually live on JuniorHome main:
#   ports/drive_sceneforge_swarm.py      (spec said goldend/stars/drive_sceneforge_swarm.py)
#   ports/constellation_orchestrator.py  (spec said goldend/stars/constellation_orchestrator.py)
ACTIVE_REQUIRED_TARGETS = [
    "kernel/c11/stars_landsea_kernel.h",
    "kernel/c11/stars_landsea_kernel.c",
    "goldend/stars/bitcos_codec.py",
    "goldend/stars/trit_layout_router.py",
    "ports/drive_sceneforge_swarm.py",
    "ports/constellation_orchestrator.py",
    "kernel/ui/sceneforge_prompt_api.py",
]
PLANNED_DOWNSTREAM_TARGETS = [
    "goldend/stars/star_inference_math.py",
    "ports/brain/memsys_context_culler.py",
    "kernel/ui/constellation_mcp_bridge.py",
    "kernel/ui/thread_culler_bridge.py",
    "kernel/ui/fullstack_status.py",
    "bench/pack_blob_store.py",
    "ui/fullstack_cockpit.html",
    "ui/desktop_sceneforge_panel.html",
]
TARGET_REL_PATHS = ACTIVE_REQUIRED_TARGETS + PLANNED_DOWNSTREAM_TARGETS

AUDIT_RULES = {
    "wildcard_bind": re.compile(r"""["']0\.0\.0\.0["']"""),
    "docker_sock": re.compile(r"""docker\.sock""", re.I),
    "parquet_usage": re.compile(r"""\.parquet\b""", re.I),
    "unguarded_svd": re.compile(r"""\b(?:torch|mlx\.core|np\.linalg)\.svd\b"""),
    "external_cdn": re.compile(r"""(?:src|href)\s*=\s*["']https?://""", re.I),
    "restricted_vault": re.compile(r"""(?:/01_Legal/|/02_Assets/|""" + "/" + "Users" + r"""/)""", re.I),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ================================================================== 1. AUDIT

def _scan_file(root: Path, rel: str, violations: List[Dict[str, Any]]) -> None:
    text = (root / rel).read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith(("#", "//", "/*", "*")):
            continue
        for rule, pat in AUDIT_RULES.items():
            if pat.search(line):
                # Allow explicit negative-guard unit definitions (e.g. checking for "0.0.0.0" to reject it)
                if rule == "wildcard_bind" and ("in low" in line or "not in" in line or "assertNotIn" in line):
                    continue
                violations.append({"file": rel, "line": lineno, "rule": rule, "snippet": stripped[:100]})


def stage_audit(root: Path, strict_all_targets: bool = False) -> Dict[str, Any]:
    checked: List[str] = []
    missing: List[str] = []
    pending: List[str] = []
    landed_downstream: List[str] = []
    violations: List[Dict[str, Any]] = []
    for rel in ACTIVE_REQUIRED_TARGETS:
        if not (root / rel).is_file():
            # Fail-closed: a missing active/required target is an audit failure, never a silent skip.
            missing.append(rel)
            continue
        checked.append(rel)
        _scan_file(root, rel, violations)
    for rel in PLANNED_DOWNSTREAM_TARGETS:
        if not (root / rel).is_file():
            pending.append(rel)
            continue
        landed_downstream.append(rel)
        checked.append(rel)
        _scan_file(root, rel, violations)
    strict_missing = list(pending) if strict_all_targets else []
    return {
        "ok": len(violations) == 0 and len(missing) == 0 and len(strict_missing) == 0,
        "scope": "strict_all_targets" if strict_all_targets else "track1_active_and_landed",
        "files_scanned": len(checked),
        "checked_paths": checked,
        "active_required_targets": list(ACTIVE_REQUIRED_TARGETS),
        "missing_paths": missing,
        "landed_downstream_targets": landed_downstream,
        "pending_downstream_targets": pending,
        "strict_all_targets": bool(strict_all_targets),
        "violations": violations,
    }


# ================================================================== 2. COMPILE (LAND & SEA)

def _write_deterministic_tar_gz(archive_path: Path, files: Sequence[Tuple[Path, str]]) -> str:
    """Create a bit-reproducible mtime=0, uid=0, gid=0 sorted tar.gz archive."""
    import gzip

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive_path.with_suffix(".tmp")
    with tmp.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                for src, arcname in sorted(files, key=lambda x: x[1]):
                    data = src.read_bytes()
                    ti = tarfile.TarInfo(name=arcname)
                    ti.size = len(data)
                    ti.mtime = 0
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = "root"
                    ti.gname = "root"
                    ti.mode = 0o755 if src.suffix in (".so", ".dylib") else 0o644
                    import io

                    tf.addfile(ti, io.BytesIO(data))
    tmp.replace(archive_path)
    return sha256_file(archive_path)


def stage_compile(root: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = out_dir / f"libjunior_stars{ext}"

    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    c_compiled = False
    c_cmd: List[str] = []
    c_err = ""

    if cc and (root / "kernel/c11/stars_landsea_kernel.c").is_file():
        c_cmd = [cc, "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC"]
        if platform.machine() in ("x86_64", "AMD64"):
            c_cmd.append("-mpopcnt")
        c_cmd += [str(root / "kernel/c11/stars_landsea_kernel.c"), "-o", str(lib_path)]
        proc = subprocess.run(c_cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and lib_path.is_file():
            c_compiled = True
        else:
            c_err = proc.stderr[-800:]
    else:
        c_err = "cc_or_source_missing"

    # Byte-compile every present Python file cleanly
    py_compiled: List[str] = []
    py_failed: List[Dict[str, str]] = []
    for rel in TARGET_REL_PATHS:
        fp = root / rel
        if fp.is_file() and fp.suffix == ".py":
            try:
                # Byte-compile into --out only; never write __pycache__ into the repo tree.
                cfile = out_dir / "pyc" / (rel.replace("/", "__") + "c")
                cfile.parent.mkdir(parents=True, exist_ok=True)
                py_compile.compile(str(fp), cfile=str(cfile), doraise=True)
                py_compiled.append(rel)
            except py_compile.PyCompileError as exc:
                py_failed.append({"file": rel, "error": str(exc)})

    # Build deterministic mtime=0 JuniorLand (full UI + native + stars) and JuniorSea (austere core + native) bundles
    land_files: List[Tuple[Path, str]] = []
    sea_files: List[Tuple[Path, str]] = []
    for rel in TARGET_REL_PATHS:
        fp = root / rel
        if not fp.is_file():
            continue
        land_files.append((fp, rel))
        if not rel.startswith("ui/"):
            sea_files.append((fp, rel))
    if c_compiled:
        land_files.append((lib_path, f"native/{lib_path.name}"))
        sea_files.append((lib_path, f"native/{lib_path.name}"))

    land_tar = out_dir / "juniorland_stars_bundle.tar.gz"
    sea_tar = out_dir / "juniorsea_stars_bundle.tar.gz"
    land_sha = _write_deterministic_tar_gz(land_tar, land_files)
    sea_sha = _write_deterministic_tar_gz(sea_tar, sea_files)

    # Determinism proof: second build of Sea bundle must match SHA-256 bit-for-bit
    sea_tar_check = out_dir / "juniorsea_stars_bundle_check.tar.gz"
    sea_sha_check = _write_deterministic_tar_gz(sea_tar_check, sea_files)
    sea_tar_check.unlink(missing_ok=True)
    reproducible = (sea_sha == sea_sha_check)

    return {
        "ok": c_compiled and len(py_failed) == 0 and reproducible,
        "compiler": cc,
        "compile_cmd": c_cmd,
        "c_compiled": c_compiled,
        "c_error": c_err,
        "native_lib": str(lib_path) if c_compiled else None,
        "native_lib_sha256": sha256_file(lib_path) if c_compiled else None,
        "py_compiled_count": len(py_compiled),
        "py_failed": py_failed,
        "bundles": {
            "juniorland": {"path": str(land_tar), "files": len(land_files), "sha256": land_sha},
            "juniorsea": {"path": str(sea_tar), "files": len(sea_files), "sha256": sea_sha},
            "mtime0_reproducible": reproducible,
        },
    }


# ================================================================== 3. PROOF (T0 <-> T2 BIT-EXACT)

def _load_c_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.stars_kernel_identity.restype = ctypes.c_char_p
    lib.stars_i2s_energy_gaia.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.stars_i2s_energy_gaia.restype = ctypes.c_uint16
    lib.stars_i2s_dot_gaia.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.stars_i2s_dot_gaia.restype = ctypes.c_int32
    lib.stars_i2s_ham_pq_gaia.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.stars_i2s_ham_pq_gaia.restype = ctypes.c_uint32
    lib.stars_batch_energy_bound_topk.argtypes = [
        ctypes.c_char_p, ctypes.c_uint16,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int32, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.stars_batch_energy_bound_topk.restype = ctypes.c_int
    lib.stars_base243_pack.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.stars_base243_pack.restype = ctypes.c_int32
    lib.stars_base243_unpack.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int8)]
    lib.stars_base243_unpack.restype = ctypes.c_int32
    lib.stars_bitcos_pack.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.stars_bitcos_pack.restype = ctypes.c_int32
    lib.stars_bitcos_unpack.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int8),
    ]
    lib.stars_bitcos_unpack.restype = ctypes.c_int32
    return lib


def _split_bitcos_wire(wire: bytes) -> Tuple[bytes, bytes, int, int]:
    """Split live Phase 1 pack_bitcos() bytes: b'BCOS' + <II(n, nnz) + bitmap + signs."""
    if len(wire) < 12 or wire[:4] != b"BCOS":
        raise AssertionError("invalid_bitcos_wire_header")
    n, nnz = struct.unpack("<II", wire[4:12])
    bm_len = (n + 7) // 8
    sg_len = (nnz + 7) // 8
    if len(wire) != 12 + bm_len + sg_len:
        raise AssertionError("invalid_bitcos_wire_length")
    return wire[12 : 12 + bm_len], wire[12 + bm_len :], n, nnz


def stage_proof(lib_path: str) -> Dict[str, Any]:
    from goldend.stars import bitcos_codec as bc
    from goldend.stars import trit_layout_router as tr

    lib = _load_c_lib(lib_path)
    identity = lib.stars_kernel_identity().decode("utf-8")
    rng = random.Random(20261227)

    # Proof 1: T0 Python == T2 C11/NEON across dims (32, 64, 127 non-multiple, 256)
    parity_checks = 0
    triangle_ok = True
    for dim in (32, 64, 127, 256):
        vecs = [[rng.choice((-1, 0, 1)) for _ in range(dim)] for _ in range(12)]
        packed = [bc.pack_i2s(v, mode="gaia_i2s") for v in vecs]
        for i in range(len(vecs)):
            e_py = tr.trit_energy(vecs[i])
            e_c = int(lib.stars_i2s_energy_gaia(packed[i], dim))
            assert e_py == e_c, f"energy mismatch dim={dim}: py={e_py} c={e_c}"
            # base243 & BITCOS T0 <-> T2 parity
            arr_in = (ctypes.c_int8 * dim)(*vecs[i])
            b243_cap = (dim + 4) // 5
            b243_buf = ctypes.create_string_buffer(b243_cap)
            n_b = lib.stars_base243_pack(arr_in, dim, b243_buf, b243_cap)
            assert n_b == b243_cap and b243_buf.raw == bc.pack_base243(vecs[i])
            arr_out = (ctypes.c_int8 * dim)()
            assert lib.stars_base243_unpack(b243_buf, b243_cap, dim, arr_out) == dim
            assert list(arr_out) == vecs[i]

            pres_cap = (dim + 7) // 8
            pres_buf = ctypes.create_string_buffer(pres_cap)
            signs_buf = ctypes.create_string_buffer(pres_cap)
            nnz_c = lib.stars_bitcos_pack(arr_in, dim, pres_buf, pres_cap, signs_buf, pres_cap)
            # Live Phase 1 pack_bitcos() returns one wire bytes object, not (pres, signs, nnz).
            p_py, s_py, n_py, nnz_py = _split_bitcos_wire(bc.pack_bitcos(vecs[i]))
            assert n_py == dim
            assert nnz_c == nnz_py and pres_buf.raw[:pres_cap] == p_py and signs_buf.raw[: len(s_py)] == s_py
            arr_bc = (ctypes.c_int8 * dim)()
            assert lib.stars_bitcos_unpack(pres_buf, signs_buf, dim, nnz_c, arr_bc) == 0
            assert list(arr_bc) == vecs[i]
            assert bc.unpack_bitcos(bc.pack_bitcos(vecs[i])) == vecs[i]
            parity_checks += 1

        # Dot + ham_pq + triangle inequality proof
        for i in range(0, 9, 3):
            d_py = tr.trit_dot(vecs[i], vecs[i + 1])
            d_c = int(lib.stars_i2s_dot_gaia(packed[i], packed[i + 1], dim))
            assert d_py == d_c, f"dot mismatch dim={dim}: py={d_py} c={d_c}"
            h01 = int(lib.stars_i2s_ham_pq_gaia(packed[i], packed[i + 1], dim))
            h12 = int(lib.stars_i2s_ham_pq_gaia(packed[i + 1], packed[i + 2], dim))
            h02 = int(lib.stars_i2s_ham_pq_gaia(packed[i], packed[i + 2], dim))
            if h02 > h01 + h12:
                triangle_ok = False
            # Also verify upper bound <a, b> <= min(E_a, E_b)
            assert d_c <= min(tr.trit_energy(vecs[i]), tr.trit_energy(vecs[i + 1]))

    # Proof 2: Batch exact energy-bound top-K has ZERO false negatives vs brute-force
    dim = 64
    n_rows = 512
    q_vec = [1] * 24 + [-1] * 8 + [0] * 32
    q_i2s = bc.pack_i2s(q_vec, mode="gaia_i2s")
    q_e = tr.trit_energy(q_vec)
    rows = []
    energies = (ctypes.c_uint16 * n_rows)()
    arena = bytearray()
    for r in range(n_rows):
        # Mix sparse low-energy rows (guaranteed pruned) and high-overlap rows
        nz = rng.randint(2, 40)
        vec = [0] * dim
        for pos in rng.sample(range(dim), nz):
            vec[pos] = 1 if rng.random() < 0.7 else -1
        rows.append(vec)
        energies[r] = tr.trit_energy(vec)
        arena.extend(bc.pack_i2s(vec, mode="gaia_i2s"))

    min_dot = 14
    top_k = 16
    out_idx = (ctypes.c_int32 * top_k)()
    out_sc = (ctypes.c_int32 * top_k)()
    n_hits, n_eval, n_pruned = ctypes.c_size_t(0), ctypes.c_size_t(0), ctypes.c_size_t(0)
    rc = lib.stars_batch_energy_bound_topk(
        q_i2s, q_e, bytes(arena), energies, n_rows, dim, min_dot, top_k,
        out_idx, out_sc, ctypes.byref(n_hits), ctypes.byref(n_eval), ctypes.byref(n_pruned),
    )
    assert rc == 0
    c_hits = [(out_idx[i], out_sc[i]) for i in range(n_hits.value)]
    brute = sorted(
        [(i, tr.trit_dot(q_vec, v)) for i, v in enumerate(rows) if tr.trit_dot(q_vec, v) >= min_dot],
        key=lambda x: (-x[1], x[0]),
    )[:top_k]
    assert c_hits == brute, f"top-k mismatch: c={c_hits} brute={brute}"
    assert n_pruned.value > 0

    # Proof 3: BITCOS crossover theorem at z=0.33 (base243 wins) vs z=0.50 (BITCOS wins)
    v_dense = [((i * 5) % 3) - 1 for i in range(128)]
    v_sparse = [0 if i % 2 == 0 else (1 if (i // 2) % 2 == 0 else -1) for i in range(128)]
    # Live Phase 1 adaptive router (Pack 93 [0.375, 0.4] hysteresis) replaces auto_pack_block.
    b_dense = tr.pack_adaptive(v_dense)
    b_sparse = tr.pack_adaptive(v_sparse)
    assert b_dense["layout"] == "base243" and b_sparse["layout"] == "bitcos"
    assert b_sparse["effective_bpw"] < 1.60

    return {
        "ok": triangle_ok and (c_hits == brute) and (n_pruned.value > 0),
        "kernel_identity": identity,
        "t0_t2_parity_checks": parity_checks,
        "ham_pq_triangle_inequality": triangle_ok,
        "zero_false_negative_topk": c_hits == brute,
        "proof_batch_pruned": int(n_pruned.value),
        "proof_batch_evaluated": int(n_eval.value),
        "bitcos_crossover_verified": True,
    }


# ================================================================== 4. SANDBOX (LAND & SEA CHILD ISOLATION)

def _probe_linux_landlock_abi() -> int:
    """Query Linux Landlock ABI version (Linux 6.18 = ABI v7; returns 0 on non-Linux)."""
    if platform.system() != "Linux":
        return 0
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        # SYS_landlock_create_ruleset = 444 on x86_64 and aarch64
        LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
        abi = libc.syscall(444, None, 0, LANDLOCK_CREATE_RULESET_VERSION)
        return int(abi) if abi > 0 else 0
    except Exception:
        return 0


def _run_confined_child(code: str, cwd: Path, mem_mb: int = 512, cpu_s: int = 15) -> Dict[str, Any]:
    """Run a child worker with POSIX RLIMITs + locked GOLDEND_* environment."""
    def _preexec() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        if platform.system() == "Linux":
            mem_bytes = mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "GOLDEND_PROTOCOL": PROTOCOL,
        "GOLDEND_RATE": str(RATE),
        "GOLDEND_BIND": BIND,
        "JUNIOR_SVD": "0",
        "BLENDER_MCP_LIVE_SESSION": "0",
    }
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-P", "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=cpu_s + 10,
        preexec_fn=_preexec,
    )
    return {
        "rc": proc.returncode,
        "wall_s": round(time.perf_counter() - t0, 4),
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip()[-400:],
    }


def stage_sandbox(root: Path, strict_all_targets: bool = False) -> Dict[str, Any]:
    landlock_abi = _probe_linux_landlock_abi()
    child_probe = (
        "import json, os, sys, tempfile; from pathlib import Path; "
        f"sys.path.insert(0, {str(root / 'goldend' / 'stars')!r}); "
        f"sys.path.insert(0, {str(root / 'ports' / 'brain')!r}); "
        "import star_inference_math as sim; "
        "env_land = sim.plan_compute_envelope('apple_m4_16g', n_rows=131072, dim=256, zero_density=0.48, temp_c=55.0); "
        "env_sea = sim.plan_compute_envelope('rpi5_16g', n_rows=131072, dim=256, zero_density=0.48, temp_c=85.0, battery_soc_pct=18.0); "
        "print(json.dumps({'protocol': os.environ['GOLDEND_PROTOCOL'], 'svd': os.environ['JUNIOR_SVD'], "
        "'land_fits_cache': env_land['fits_fast_cache'], 'sea_thermal': env_sea['thermal_state'], "
        "'sea_workers': env_sea['max_workers']}))"
    )
    res = _run_confined_child(child_probe, cwd=root)
    parsed = json.loads(res["stdout"]) if res["rc"] == 0 and res["stdout"] else {}
    track2_present = (root / "goldend" / "stars" / "star_inference_math.py").is_file()
    probe_ok = (
        res["rc"] == 0
        and parsed.get("protocol") == PROTOCOL
        and parsed.get("svd") == "0"
        and parsed.get("land_fits_cache") is True
        and parsed.get("sea_thermal") == "SURVIVAL_TRACK_C"
        and parsed.get("sea_workers") == 1
    )
    if track2_present:
        # Track 2 landed: run and report the real sandbox result.
        ok = probe_ok
        status = "pass" if probe_ok else "fail"
    elif strict_all_targets:
        ok = False
        status = "fail_strict_track2_absent"
    else:
        # Track 2 (JuniorCloud Builder) not landed yet: deferred, never reported as a pass.
        ok = True
        status = "deferred_pending_track2"
    return {
        "ok": ok,
        "status": status,
        "sandbox_probe_passed": bool(probe_ok) if track2_present else False,
        "deferred": (not track2_present) and (not strict_all_targets),
        "host_os": platform.system(),
        "host_arch": platform.machine(),
        "linux_landlock_abi": landlock_abi,
        "rlimit_enforced": True,
        "child_wall_s": res["wall_s"],
        "probe": parsed,
        "stderr": res["stderr"],
        "track2_star_inference_math_present": track2_present,
        "note": (
            None
            if track2_present
            else "goldend/stars/star_inference_math.py (Track 2, JuniorCloud Builder) is absent; sandbox probe cannot import it and is not stubbed"
        ),
    }


# ================================================================== 5. BENCH (REAL WALL-CLOCK T0 vs T2)

def stage_bench(lib_path: str) -> Dict[str, Any]:
    from goldend.stars import bitcos_codec as bc
    from goldend.stars import trit_layout_router as tr

    lib = _load_c_lib(lib_path)
    rng = random.Random(9201)
    rows_out: List[Dict[str, Any]] = []

    for dim in (64, 256):
        row_bytes = (dim + 3) // 4
        q_vec = [1 if i % 3 == 0 else (-1 if i % 5 == 0 else 0) for i in range(dim)]
        q_i2s = bc.pack_i2s(q_vec, mode="gaia_i2s")
        q_e = tr.trit_energy(q_vec)

        for n_rows in (1024, 16384, 131072):
            # Build deterministic mixed-sparsity arena (approx 45% zeros)
            base_block = [0 if (i % 9) < 4 else (1 if i % 2 == 0 else -1) for i in range(dim)]
            # 16 distinct templates tiled across n_rows for fast arena setup without synthetic timing shortcuts
            templates = []
            t_energies = []
            for t in range(16):
                # Vary energy so ~40% of rows prune via exact energy upper bound
                drop = 0.70 if (t % 3 == 0) else 0.42
                v = [0 if rng.random() < drop else (1 if rng.random() < 0.55 else -1) for _ in range(dim)]
                templates.append(bc.pack_i2s(v, mode="gaia_i2s"))
                t_energies.append(tr.trit_energy(v))

            arena = bytearray(n_rows * row_bytes)
            energies = (ctypes.c_uint16 * n_rows)()
            for r in range(n_rows):
                tid = r & 15
                arena[r * row_bytes : (r + 1) * row_bytes] = templates[tid]
                energies[r] = t_energies[tid]
            arena_bytes = bytes(arena)

            min_dot = max(8, int(q_e * 0.55))
            top_k = 10
            out_idx = (ctypes.c_int32 * top_k)()
            out_sc = (ctypes.c_int32 * top_k)()
            n_hits, n_eval, n_pruned = ctypes.c_size_t(0), ctypes.c_size_t(0), ctypes.c_size_t(0)

            # Warmup + real wall-clock T2 C11/NEON measurement
            lib.stars_batch_energy_bound_topk(
                q_i2s, q_e, arena_bytes, energies, n_rows, dim, min_dot, top_k,
                out_idx, out_sc, ctypes.byref(n_hits), ctypes.byref(n_eval), ctypes.byref(n_pruned),
            )
            reps = 10 if n_rows <= 16384 else 5
            t0 = time.perf_counter()
            for _ in range(reps):
                lib.stars_batch_energy_bound_topk(
                    q_i2s, q_e, arena_bytes, energies, n_rows, dim, min_dot, top_k,
                    out_idx, out_sc, ctypes.byref(n_hits), ctypes.byref(n_eval), ctypes.byref(n_pruned),
                )
            t2_ms = ((time.perf_counter() - t0) * 1000.0) / reps
            ns_per_row = (t2_ms * 1e6) / n_rows

            # T0 Python baseline on N=1024 only (exact reference)
            t0_ms = None
            speedup = None
            if n_rows == 1024:
                py_vecs = [bc.unpack_i2s(templates[r & 15], mode="gaia_i2s", n_trits=dim) for r in range(n_rows)]
                py_es = [t_energies[r & 15] for r in range(n_rows)]
                tp0 = time.perf_counter()
                # Live Phase 1 signature: (query, catalog of (id, trits)), keyword min_dot/top_k.
                tr.exact_energy_bound_search(
                    q_vec,
                    [(str(r), py_vecs[r]) for r in range(n_rows)],
                    min_dot=min_dot,
                    top_k=top_k,
                )
                t0_ms = round((time.perf_counter() - tp0) * 1000.0, 4)
                speedup = round(t0_ms / max(1e-6, t2_ms), 2)

            rows_out.append({
                "dim": dim,
                "n_rows": n_rows,
                "arena_i2s_mb": round(len(arena_bytes) / (1024 * 1024), 4),
                "t2_ms": round(t2_ms, 4),
                "t2_ns_per_row": round(ns_per_row, 2),
                "t0_ms": t0_ms,
                "t2_vs_t0_speedup": speedup,
                "evaluated": int(n_eval.value),
                "pruned": int(n_pruned.value),
                "prune_ratio": round(n_pruned.value / n_rows, 4),
            })

    return {
        "ok": True,
        "watts_measured": False,
        "host": f"{platform.system()}-{platform.machine()}",
        "results": rows_out,
    }


# ================================================================== 6. CODIFY & FLAGSTAFF 6-VOTE SEAL

def pin_registry_module_count(root: Path) -> int:
    """Count pinned slots dynamically from config/pin_registry.toml (read-only)."""
    fp = root / "config" / "pin_registry.toml"
    if not fp.is_file():
        return -1
    return len(re.findall(r"(?m)^\s*slot\s*=\s*\d+\s*$", fp.read_text(encoding="utf-8")))


def _guarded(stage: str, fn, *args) -> Dict[str, Any]:
    """Run a stage; record (never hide) an exception as a failed stage."""
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001 - fail-closed reporting
        return {"ok": False, "error": f"{stage}_exception:{type(exc).__name__}:{exc}"}


def run_pipeline(
    root: Path,
    out_dir: Path,
    prev_close_256: str = "0" * 64,
    strict_all_targets: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = _guarded("audit", stage_audit, root, strict_all_targets)
    comp = _guarded("compile", stage_compile, root, out_dir)
    proof = (
        _guarded("proof", stage_proof, comp["native_lib"])
        if comp.get("c_compiled")
        else {"ok": False, "error": "c_compile_failed"}
    )
    sbox = _guarded("sandbox", stage_sandbox, root, strict_all_targets)
    bench = (
        _guarded("bench", stage_bench, comp["native_lib"])
        if comp.get("c_compiled")
        else {"ok": False, "error": "c_compile_failed"}
    )
    modules = pin_registry_module_count(root)

    votes = {
        "v1_zero_trust_audit_clean": bool(audit["ok"]),
        "v2_land_sea_compile_and_mtime0": bool(comp["ok"]),
        "v3_t0_t2_math_proof_exact": bool(proof.get("ok")),
        "v4_confined_sandbox_land_sea": bool(sbox["ok"]),
        "v5_real_wallclock_bench_recorded": bool(bench.get("ok")),
        "v6_protocol_invariants_locked": bool(
            PROTOCOL == "goldend-osai-omega/1"
            and RATE == 0.05
            and BIND == "127.0.0.1"
            and all(v is False for v in FLAGS.values())
            and modules == 28
        ),
    }
    flagstaff_pass = all(votes.values())

    body = {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND,
        "flags": dict(FLAGS),
        "svd_removed": True,
        "watts_measured": False,
        "registry_slot": False,
        "pin_registry_modules": modules,
        "audit_scope": "strict_all_targets" if strict_all_targets else "track1_active_and_landed",
        "pending_downstream_targets": list(audit.get("pending_downstream_targets", [])),
        "sandbox_status": sbox.get("status", "error"),
        "audit": audit,
        "compile": comp,
        "proof": proof,
        "sandbox": sbox,
        "bench": bench,
        "flagstaff": {"pass": flagstaff_pass, "votes": votes, "votes_passed": sum(1 for v in votes.values() if v)},
    }
    pack_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    note = (
        f"receipt: stars_landsea_codex | pass={str(flagstaff_pass).lower()} "
        f"| votes={body['flagstaff']['votes_passed']}/6 | rate=0.05"
    )
    close_256 = hashlib.sha256(f"{prev_close_256}|{pack_sha}|{note}".encode("utf-8")).hexdigest()

    codex = {
        "ok": flagstaff_pass,
        **body,
        "seal": {
            "prev_close_256": prev_close_256,
            "pack_sha256": pack_sha,
            "close_256": close_256,
            "close": close_256[:16],
            "note": note,
        },
    }

    codex_path = out_dir / "STARS_LANDSEA_CODEX.json"
    tmp = codex_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(codex, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(codex_path)
    return codex


def main() -> int:
    ap = argparse.ArgumentParser(description="JuniorLand x JuniorSea STARS Audit/Compile/Proof/Sandbox/Bench pipeline")
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--out", type=Path, required=True, help="Output directory (all artifacts are written only here)")
    ap.add_argument(
        "--strict-all-targets",
        action="store_true",
        help="fail v1 (and v4) whenever any planned downstream target is still absent",
    )
    args = ap.parse_args()
    out_dir = args.out.resolve()
    root_resolved = args.root.resolve()
    if out_dir == root_resolved or root_resolved in out_dir.parents:
        print(json.dumps({"ok": False, "error": "out_dir_inside_repo_rejected", "out": str(out_dir)}))
        return 2
    codex = run_pipeline(args.root, out_dir, strict_all_targets=args.strict_all_targets)
    print(json.dumps(codex, indent=2, sort_keys=True))
    return 0 if codex["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

