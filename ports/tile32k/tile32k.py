#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""tile32k: 32 KiB tile budget bench and deterministic model-scale flip.

Pure user-space (ring 3). This module does not enter the kernel and does not
claim a BIOS boundary. It binds no socket. model_pull stays false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONF_PATH = HERE / "tile32k.conf"
C_SRC = HERE / "tile32k.c"
C_HDR = HERE / "tile32k.h"

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
TILE_BYTES = 32768

# Shapes are local profile definitions, not downloaded checkpoints.
# param_count matches ports/fwd/ref.py ModelConfig.param_count.
PROFILES: Dict[str, Dict[str, Any]] = {
    "6m": {"layers": 6, "dim": 256, "ffn_dim": 768, "n_heads": 4, "n_kv_heads": 4, "vocab": 2048, "tied": True},
    "4b": {"layers": 36, "dim": 3072, "ffn_dim": 8192, "n_heads": 24, "n_kv_heads": 8, "vocab": 128256, "tied": True},
    "12b": {"layers": 40, "dim": 5120, "ffn_dim": 13824, "n_heads": 40, "n_kv_heads": 8, "vocab": 128256, "tied": False},
    "24b": {"layers": 48, "dim": 6656, "ffn_dim": 17920, "n_heads": 52, "n_kv_heads": 8, "vocab": 128256, "tied": False},
    "24b+": {"layers": 80, "dim": 8192, "ffn_dim": 28672, "n_heads": 64, "n_kv_heads": 8, "vocab": 128256, "tied": False},
}
SCALE_ORDER = ("6m", "4b", "12b", "24b", "24b+")


def load_conf(path: Path = CONF_PATH) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"bad config line: {raw}")
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    if out.get("protocol") != PROTOCOL:
        raise ValueError("config protocol mismatch")
    if abs(float(out.get("rate", "nan")) - RATE) > 1e-12:
        raise ValueError("config rate must be 0.05")
    if out.get("bind") != BIND:
        raise ValueError("config bind must be 127.0.0.1")
    for flag in ("mint", "socket", "model_pull"):
        if out.get(flag) != "false":
            raise ValueError(f"config {flag} must be false")
    if int(out.get("tile_bytes", "0")) != TILE_BYTES:
        raise ValueError("config tile_bytes must be 32768")
    return out


def envelope(kind: str, note: str) -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND,
        "mint": False,
        "socket": False,
        "model_pull": False,
        "privilege": "ring3_userspace",
        "kernel_boundary": False,
        "bios_boundary": False,
        "kind": kind,
        "note": note,
    }


def kv_dim(p: Dict[str, Any]) -> int:
    return (int(p["dim"]) // int(p["n_heads"])) * int(p["n_kv_heads"])


def param_count(p: Dict[str, Any]) -> Dict[str, int]:
    dim = int(p["dim"])
    ffn = int(p["ffn_dim"])
    layers = int(p["layers"])
    vocab = int(p["vocab"])
    kvd = kv_dim(p)
    emb = vocab * dim
    if not p["tied"]:
        emb += vocab * dim
    norms = dim + layers * (dim * 2)
    ternary = layers * (dim * dim + kvd * dim * 2 + dim * dim + ffn * dim * 2 + dim * ffn)
    total = emb + norms + ternary
    return {
        "embedding_params": emb,
        "norm_params": norms,
        "ternary_params": ternary,
        "total_params": total,
        "ternary_tensors": layers * 7,
    }


def footprint(name: str) -> Dict[str, Any]:
    if name not in PROFILES:
        raise ValueError(f"unknown scale {name!r}; expected one of {', '.join(SCALE_ORDER)}")
    p = PROFILES[name]
    c = param_count(p)
    ternary = c["ternary_params"]
    packed = (ternary + 3) // 4
    scales = c["ternary_tensors"] * 4
    i2s_weights = packed + scales
    fp32_all = c["total_params"] * 4
    fp16_all = c["total_params"] * 2
    # Embeddings and norms stay FP32 in this accounting; only linear weights are I2_S.
    mixed = i2s_weights + (c["embedding_params"] + c["norm_params"]) * 4
    layers = int(p["layers"])
    dim = int(p["dim"])
    kvd = kv_dim(p)
    state_fp32 = dim * 4
    state_i2s = (dim + 3) // 4 + 4
    kv_tok_fp32 = layers * 2 * kvd * 4
    kv_tok_fp16 = layers * 2 * kvd * 2
    kv_tok_int8 = layers * (2 * kvd + 4)
    kv_tok_i2s = layers * (((2 * kvd) + 3) // 4 + 4)
    def tokens_fit(per_tok: int) -> int:
        return TILE_BYTES // per_tok if per_tok else 0
    return {
        "scale": name,
        "shape": dict(p),
        "kv_dim": kvd,
        **c,
        "fp32_weight_bytes": fp32_all,
        "fp16_weight_bytes": fp16_all,
        "i2s_packed_ternary_bytes": packed,
        "i2s_scale_bytes": scales,
        "i2s_ternary_weight_bytes": i2s_weights,
        "i2s_mixed_weight_bytes": mixed,
        "density_fp32_over_i2s_ternary": round((ternary * 4) / i2s_weights, 4) if i2s_weights else None,
        "info_density_fp32_over_log2_3": round(32.0 / math.log2(3.0), 4),
        "residual_state_fp32_bytes": state_fp32,
        "residual_state_i2s_bytes": state_i2s,
        "residual_layers_per_tile_fp32": TILE_BYTES // state_fp32,
        "residual_layers_per_tile_i2s": TILE_BYTES // state_i2s,
        "kv_bytes_per_token_all_layers": {
            "fp32": kv_tok_fp32,
            "fp16": kv_tok_fp16,
            "int8": kv_tok_int8,
            "i2s": kv_tok_i2s,
        },
        "kv_tokens_in_one_tile": {
            "fp32": tokens_fit(kv_tok_fp32),
            "fp16": tokens_fit(kv_tok_fp16),
            "int8": tokens_fit(kv_tok_int8),
            "i2s": tokens_fit(kv_tok_i2s),
        },
        "weights_fit_in_tile_i2s": mixed <= TILE_BYTES,
        "weight_tiles_i2s_mixed": (mixed + TILE_BYTES - 1) // TILE_BYTES,
    }


def build_bin(cc: str = "cc", out: Optional[Path] = None, extra: Optional[List[str]] = None) -> Path:
    if out is None:
        fd, name = tempfile.mkstemp(prefix="tile32k-", suffix=".bin")
        os.close(fd)
        out = Path(name)
    cmd = [cc, "-O2", "-std=c99", "-Wall", "-Wextra", str(C_SRC), "-o", str(out)]
    if extra:
        cmd[1:1] = extra
    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or "compile failed")
    return out


def run_bench(elems: int = 4096, reps: int = 5, runner: Optional[List[str]] = None, binary: Optional[Path] = None) -> List[Dict[str, Any]]:
    own = binary is None
    if binary is None:
        binary = build_bin()
    cmd = list(runner or []) + [str(binary), "bench", "--elems", str(elems), "--reps", str(reps)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if own:
        try:
            binary.unlink()
        except OSError:
            pass
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "bench failed")
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    return rows


def bit_drift(a: List[int], b: List[int]) -> float:
    """memsys-style bit drift: mean(|sign_a - sign_b| / 2), signs in {+1,-1}.
    Zero is mapped to -1, matching JuniorMemSys-Suite TDAMemoryMesh._quantize."""
    if not a or len(a) != len(b):
        raise ValueError("bit drift needs equal non-empty signatures")
    acc = 0.0
    for x, y in zip(a, b):
        sx = 1 if x > 0 else -1
        sy = 1 if y > 0 else -1
        acc += abs(sx - sy) / 2.0
    return acc / float(len(a))


def memsys_layer_drift(layers: int = 8, dim: int = 32, threshold: float = 0.30) -> Dict[str, Any]:
    """Compare consecutive synthetic layer signatures with the memsys bit-drift rule.
    Does not import JuniorMemSys-Suite (numpy + optional darwin .so)."""
    sigs: List[List[int]] = []
    for L in range(layers):
        x = (0xC0FFEE + L * 17) & 0xFFFFFFFF
        sig = []
        for _ in range(dim):
            x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
            r = (x >> 16) % 3
            trit = 0 if r == 0 else (1 if r == 1 else -1)
            sig.append(1 if trit > 0 else -1)
        sigs.append(sig)
    pairs = []
    coherent = 0
    for L in range(1, layers):
        d = bit_drift(sigs[L - 1], sigs[L])
        ok = d < threshold
        coherent += int(ok)
        pairs.append({"from": L - 1, "to": L, "drift": round(d, 6), "coherent": ok})
    return {
        "source": "JuniorMemSys-Suite TDAMemoryMesh.compute_bit_drift formula, reimplemented in stdlib",
        "threshold": threshold,
        "layers": layers,
        "coherent_pairs": coherent,
        "pairs": pairs,
    }


def fetch_chunks(text: str, chunk_chars: int = 800, overlap: int = 120) -> List[Dict[str, Any]]:
    """Local chunk/index, same window as JuniorHome kernel/engines/fetch_adapter.chunk_text."""
    clean = " ".join(text.split())
    pieces: List[str] = []
    if len(clean) <= chunk_chars:
        if clean:
            pieces.append(clean)
    else:
        step = max(1, chunk_chars - overlap)
        pos = 0
        while pos < len(clean):
            piece = clean[pos : pos + chunk_chars].strip()
            if piece:
                pieces.append(piece)
            pos += step
    out = []
    for i, piece in enumerate(pieces):
        digest = hashlib.sha256(piece.encode("utf-8")).hexdigest()[:16]
        out.append({"chunk_idx": i, "id": digest, "chars": len(piece)})
    return out


def rail_llm(scale: str) -> Dict[str, Any]:
    fp = footprint(scale)
    present = (REPO / "ports" / "goldend_local_infer.py").is_file()
    imported = False
    err = None
    if present:
        try:
            if str(REPO) not in sys.path:
                sys.path.insert(0, str(REPO))
            import ports.goldend_local_infer as gli  # type: ignore
            imported = True
            proto = getattr(gli, "PROTOCOL", None)
        except Exception as exc:  # surface real import errors
            err = f"{type(exc).__name__}: {exc}"
            proto = None
    else:
        proto = None
    body = envelope("llm_infer_rail", "sidecar scale flip for in-house goldend infer; no weights loaded")
    body.update({
        "rail": "llm",
        "scale": scale,
        "goldend_local_infer_present": present,
        "goldend_local_infer_imported": imported,
        "goldend_protocol": proto,
        "import_error": err,
        "footprint": fp,
    })
    return body


def rail_web3node(scale: str) -> Dict[str, Any]:
    fp = footprint(scale)
    cache = REPO / "web3node" / "trit_cache.py"
    profiles = REPO / "web3node" / "compute_profiles.py"
    body = envelope("web3node_rail", "sidecar scale flip for web3node trit cache; no socket, no mint")
    body.update({
        "rail": "web3node",
        "scale": scale,
        "trit_cache_present": cache.is_file(),
        "compute_profiles_present": profiles.is_file(),
        "i2s_rail": "gaia",
        "footprint": fp,
    })
    return body


def flip(scale: str, rail: str = "both") -> Dict[str, Any]:
    if scale not in PROFILES:
        raise ValueError(f"unknown scale {scale!r}")
    body = envelope("scale_flip", f"deterministic profile {scale}")
    body["scale"] = scale
    body["footprint"] = footprint(scale)
    if rail in ("llm", "both"):
        body["llm"] = rail_llm(scale)
    if rail in ("web3node", "both"):
        body["web3node"] = rail_web3node(scale)
    if rail not in ("llm", "web3node", "both"):
        raise ValueError("rail must be llm, web3node, or both")
    text = json.dumps({"scale": scale, "total_params": body["footprint"]["total_params"]}, sort_keys=True)
    body["fetch_index"] = fetch_chunks(text)
    body["memsys"] = memsys_layer_drift()
    return body


def selftest() -> Dict[str, Any]:
    conf = load_conf()
    binary = build_bin()
    try:
        chk = subprocess.run([str(binary), "check"], capture_output=True, text=True)
        if chk.returncode != 0:
            raise RuntimeError(chk.stderr.strip() or "C selfcheck failed")
        rows = run_bench(elems=int(conf["elems_per_layer"]), reps=3, binary=binary)
    finally:
        try:
            binary.unlink()
        except OSError:
            pass
    if len(rows) != 16:
        raise AssertionError(f"expected 16 bench rows, got {len(rows)}")
    by = {(r["fmt"], r["layers"]): r for r in rows}
    for layers in (8, 16, 32, 64):
        sums = {by[(f, layers)]["checksum"] for f in ("fp32", "fp16", "int8", "i2s")}
        if len(sums) != 1:
            raise AssertionError(f"checksum mismatch across formats at layers={layers}: {sums}")
    if not by[("i2s", 8)]["fit"] or not by[("i2s", 16)]["fit"]:
        raise AssertionError("I2_S 8 and 16 layer stacks of 4096 elems should fit in 32 KiB")
    if by[("fp32", 8)]["fit"]:
        raise AssertionError("FP32 8x4096 should not fit in 32 KiB")
    fps = {name: footprint(name)["total_params"] for name in SCALE_ORDER}
    expect = {
        "6m": 5639424,
        "4b": 4018105344,
        "12b": 12323804160,
        "24b": 23791000064,
        "24b+": 70553706496,
    }
    if fps != expect:
        raise AssertionError(f"profile param counts changed: {fps}")
    flipped = flip(conf.get("scale", "4b"), "both")
    if flipped["model_pull"] or flipped["socket"] or flipped["mint"]:
        raise AssertionError("protocol flags must stay false")
    if flipped["bind"] != BIND:
        raise AssertionError("bind must be 127.0.0.1")
    return {
        "ok": True,
        "rows": len(rows),
        "profiles": fps,
        "scale": flipped["scale"],
        "privilege": "ring3_userspace",
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="32 KiB tile bench and scale flip (user-space)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--elems", type=int, default=4096)
    b.add_argument("--reps", type=int, default=5)
    f = sub.add_parser("flip")
    f.add_argument("--scale", default=None, choices=list(SCALE_ORDER))
    f.add_argument("--rail", default="both", choices=["llm", "web3node", "both"])
    sub.add_parser("profiles")
    sub.add_parser("selftest")
    args = ap.parse_args(argv)
    try:
        conf = load_conf()
        if args.cmd == "bench":
            rows = run_bench(args.elems, args.reps)
            print(json.dumps({"envelope": envelope("bench", "32 KiB tile budget"), "rows": rows}, indent=2))
        elif args.cmd == "flip":
            scale = args.scale or conf.get("scale", "4b")
            print(json.dumps(flip(scale, args.rail), indent=2))
        elif args.cmd == "profiles":
            print(json.dumps({name: footprint(name) for name in SCALE_ORDER}, indent=2))
        elif args.cmd == "selftest":
            print(json.dumps(selftest(), indent=2))
    except Exception as exc:
        print(f"tile32k error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
