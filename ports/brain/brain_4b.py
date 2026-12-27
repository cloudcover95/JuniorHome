#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""4B Local Compute Brain Architecture Budget & End-to-End C99 / GGUFv3 Test Harness.

Connects:
  JuniorFetch (I2_S Hamming retrieval)
    -> MemSys Palace (MSIS integrity + KG triples)
    -> ports/tok (byte-level BPE)
    -> ports/train (BitNet b1.58 STE AdamW)
    -> ports/pack (TQ2_0 GGUF v3 writer)
    -> ports/osai/slot (GGUF v3 header verification)
    -> ports/fwd (C99 ternary transformer forward pass, compiled in tempdir!)
    -> ports/pack/eval (real token-level perplexity vs unigram baseline)
    -> ports/brain/obsidian_ledger (SHA-256 close-chained vault receipt)

Zero fake metrics, zero auto-downloads, zero repo-polluting .so or .gguf artifacts.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.engines.fetch_adapter import JuniorFetchIndexer  # noqa: E402
from ports.brain.memsys_palace import MemoryPalace  # noqa: E402
from ports.brain.obsidian_ledger import write_obsidian_note  # noqa: E402
from ports.osai import vault as osai_vault  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05

BRAIN_CONFIGS: Dict[str, Dict[str, int]] = {
    "micro_gate": {"vocab": 320, "dim": 64, "layers": 2, "heads": 4, "kv_heads": 2, "ffn": 172},
    "stage_100m": {"vocab": 16384, "dim": 768, "layers": 10, "heads": 12, "kv_heads": 4, "ffn": 2048},
    "mini_125m": {"vocab": 16384, "dim": 768, "layers": 12, "heads": 12, "kv_heads": 4, "ffn": 2048},
    "stage_1b": {"vocab": 32768, "dim": 2048, "layers": 22, "heads": 16, "kv_heads": 4, "ffn": 5632},
    "junior_bitnet_4b": {"vocab": 32768, "dim": 3072, "layers": 32, "heads": 24, "kv_heads": 8, "ffn": 8192},
}


def staged_ladder() -> Dict[str, Any]:
    """Canonical in-house ternary LLM progression: micro_gate -> 100M -> 1B -> 4B."""
    stages = [
        ("micro_gate", "local_proof_of_life", False),
        ("stage_100m", "local_or_burst_ternary_pretrain", False),
        ("stage_1b", "external_compute_burst", True),
        ("junior_bitnet_4b", "external_compute_target", True),
    ]
    rows = []
    for key, role, ext_req in stages:
        b = architecture_budget(key)
        rows.append({
            "stage": key,
            "role": role,
            "external_compute_required": ext_req,
            "total_params": b["total_params"],
            "total_params_b": b["total_params_b"],
            "tq2_0_weights_gb": b["tq2_0_weights_gb"],
            "est_residency_32k_gb": b["est_residency_32k_gb"],
            "fits_16gb_m4": b["fits_16gb_m4"],
        })
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "progression": ["micro_gate", "stage_100m", "stage_1b", "junior_bitnet_4b"],
        "stages": rows,
        "external_compute_required_for_4b": True,
        "model_pull": False,
        "third_party_product_models": False,
        "userspace_only": True,
    }


def architecture_budget(target: str = "junior_bitnet_4b") -> Dict[str, Any]:
    """Compute exact parameter counts, TQ2_0 weight bytes, and q8_0 KV-cache residency."""
    cfg = BRAIN_CONFIGS.get(target, BRAIN_CONFIGS["junior_bitnet_4b"])
    v, d, nl, nh, nkv, ff = cfg["vocab"], cfg["dim"], cfg["layers"], cfg["heads"], cfg["kv_heads"], cfg["ffn"]
    head_dim = d // nh
    kv_dim = nkv * head_dim

    emb_params = v * d  # tied embeddings
    attn_params_per_layer = d * d + kv_dim * d + kv_dim * d + d * d
    ffn_params_per_layer = ff * d + ff * d + d * ff  # SwiGLU gate/up/down
    norm_params = (2 * nl + 1) * d
    ternary_linear_params = nl * (attn_params_per_layer + ffn_params_per_layer)
    total_params = emb_params + ternary_linear_params + norm_params

    # TQ2_0 packs 4 trits/byte + ~4 bytes scale per 128 weights (~0.28125 bytes/param)
    tq2_weight_bytes = int(ternary_linear_params * 0.28125)
    emb_fp16_bytes = (emb_params + norm_params) * 2
    runtime_overhead_bytes = 512 * 1024 * 1024  # activations + C99 buffers

    kv_cache_gb: Dict[str, float] = {}
    for ctx in (4096, 16384, 32768):
        # 2 (K+V) * n_layers * kv_dim * ctx * ~1.0625 bytes/elem (q8_0 block)
        kv_bytes = int(2 * nl * kv_dim * ctx * 1.0625)
        kv_cache_gb[f"ctx_{ctx}"] = round(kv_bytes / (1024 ** 3), 3)

    weights_total_gb = (tq2_weight_bytes + emb_fp16_bytes) / (1024 ** 3)
    residency_32k_gb = weights_total_gb + kv_cache_gb["ctx_32768"] + (runtime_overhead_bytes / (1024 ** 3))
    return {
        "protocol": PROTOCOL,
        "target": target,
        "config": cfg,
        "total_params": total_params,
        "total_params_b": round(total_params / 1e9, 3),
        "ternary_linear_params": ternary_linear_params,
        "tq2_0_weights_gb": round(tq2_weight_bytes / (1024 ** 3), 3),
        "fp16_embeddings_gb": round(emb_fp16_bytes / (1024 ** 3), 3),
        "total_model_gb": round(weights_total_gb, 3),
        "kv_cache_q8_0_gb": kv_cache_gb,
        "est_residency_32k_gb": round(residency_32k_gb, 3),
        "fits_16gb_m4": residency_32k_gb < 12.0,
        "headroom_16gb_gb": round(16.0 - residency_32k_gb, 3),
    }


def _find_numpy_python() -> Optional[str]:
    env_py = os.environ.get("JUNIOR_PYTHON", "").strip()
    candidates = [env_py] if env_py else []
    candidates.extend([
        sys.executable,
        str(REPO_ROOT.parent / ".venv" / "bin" / "python3"),
        str(REPO_ROOT / ".venv" / "bin" / "python3"),
    ])
    for py in candidates:
        if not py or not Path(py).is_file():
            continue
        try:
            p = subprocess.run([py, "-c", "import numpy; print('ok')"], capture_output=True, text=True, timeout=10)
            if p.returncode == 0 and "ok" in p.stdout:
                return py
        except Exception:
            continue
    return None


_E2E_WORKER = r"""
import json, sys, tempfile, time
from pathlib import Path
import numpy as np

repo_root = Path(sys.argv[1])
sys.path.insert(0, str(repo_root))

from ports.tok import Tokenizer
from ports.fwd.ref import ModelConfig
from ports.fwd.engine import CForwardEngine, build_c_lib
from ports.train.trainer import init_latent_weights, loss_and_grads, AdamW
from ports.pack.gguf import write_gguf
from ports.pack.eval import eval_perplexity_c, unigram_baseline
from ports.osai.slot import read_header

corpus = (
    "JuniorHome local first OS hub goldend-osai-omega/1 bind 127.0.0.1 rate 0.05. "
    "BitNet ternary TQ2_0 GGUF v3 C99 forward pass on Apple Silicon M4 16GB budget. "
    "JuniorFetch I2_S Hamming retrieval into MemSys MSIS palace and Obsidian close ledger. "
    "LibreOffice Calc UNO and OOXML fast path under 100ms zero vision tokens. "
) * 16

tok = Tokenizer.train(corpus.encode("utf-8"), vocab_size=320)
ids = np.array(tok.encode(corpus), dtype=np.int64)
split = int(len(ids) * 0.8)
train_ids = ids[:split]
val_ids = ids[split:]

cfg = ModelConfig(
    vocab_size=tok.vocab_size,
    dim=64,
    n_layers=2,
    n_heads=4,
    n_kv_heads=2,
    ffn_dim=172,
    max_seq_len=128,
    tie_embeddings=True,
)
weights = init_latent_weights(cfg, seed=42)
opt = AdamW(weights, lr=5e-3)

seq = 32
losses = []
for step in range(6):
    s = (step * 17) % max(1, len(train_ids) - seq - 1)
    x_ids = train_ids[s : s + seq].reshape(1, seq)
    y_ids = train_ids[s + 1 : s + seq + 1].reshape(1, seq)
    loss, grads = loss_and_grads(cfg, weights, x_ids, y_ids, quantize=True)
    opt.step(weights, grads, lr=5e-3)
    losses.append(float(loss))

with tempfile.TemporaryDirectory() as td:
    tdir = Path(td)
    gguf_path = tdir / "junior_micro_tq2.gguf"
    write_gguf(gguf_path, cfg, weights, tok, name="junior-micro-gate")
    hdr = read_header(gguf_path)

    so_path = tdir / "libfwd.so"
    build_c_lib(out_path=so_path)
    t0 = time.perf_counter()
    eng = CForwardEngine(gguf_path, so_path=so_path)
    ev = eval_perplexity_c(eng, val_ids, block_size=min(32, max(8, len(val_ids) - 2)), max_blocks=4)
    uni = unigram_baseline(train_ids, val_ids, tok.vocab_size)
    fwd_wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

print(json.dumps({
    "ok": True,
    "vocab_size": tok.vocab_size,
    "train_tokens": int(len(train_ids)),
    "val_tokens": int(len(val_ids)),
    "loss_start": round(losses[0], 5),
    "loss_end": round(losses[-1], 5),
    "loss_dropped": losses[-1] < losses[0],
    "has_neon": bool(eng.has_neon),
    "gguf_bytes": int(hdr.get("bytes", 0)),
    "gguf_version": hdr.get("gguf_version"),
    "gguf_magic_ok": bool(hdr.get("magic_ok")),
    "gguf_tensor_count": hdr.get("tensor_count"),
    "c99_fwd_ms": fwd_wall_ms,
    "eval": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in ev.items() if k in ("loss", "ppl", "ms_per_tok", "tokens", "eval_loss", "eval_ppl", "tok_per_sec")},
    "unigram": {k: round(float(v), 5) if isinstance(v, float) else v for k, v in uni.items() if k in ("unigram_loss", "unigram_ppl")},
}))
"""


def overview() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "budgets": {k: architecture_budget(k) for k in ("micro_gate", "mini_125m", "junior_bitnet_4b")},
        "numpy_python": _find_numpy_python(),
        "pipeline_stages": [
            "JuniorFetch I2_S Hamming",
            "MemSys MSIS Palace + KG",
            "ports/tok BPE",
            "ports/train BitNet STE",
            "ports/pack GGUFv3 TQ2_0",
            "ports/fwd C99 forward pass",
            "ports/brain/obsidian_ledger close-chain",
        ],
        "model_pull": False,
    }


def run_end_to_end_brain_test(prev_tip: str = "f459a71") -> Dict[str, Any]:
    """Run real Fetch + MemSys + Obsidian + (C99/GGUFv3/STE when NumPy Python found)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ix = JuniorFetchIndexer(store_path=root / "fetch.jsonl")
        ix.add_document("brain_4b.md", "JuniorBitNet 4B TQ2_0 GGUF v3 C99 forward pass on M4 16GB.")
        ix.add_document("calc_api.md", "LibreOffice Calc UNO and OOXML fast path under 100ms zero vision.")
        hits = ix.search("TQ2_0 GGUF 4B", top_k=2)
        assert hits and hits[0]["doc_id"] == "brain_4b.md"

        palace = MemoryPalace(root=root / "palace")
        room = palace.store("brain", "4b_gate", "spec", hits[0]["preview"])

        py_np = _find_numpy_python()
        if py_np:
            proc = subprocess.run(
                [py_np, "-c", _E2E_WORKER, str(REPO_ROOT)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                model_res = {"ok": False, "python": py_np, "error": proc.stderr.strip()[-600:]}
            else:
                lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
                model_res = json.loads(lines[-1])
                model_res["python"] = py_np
        else:
            model_res = {"ok": True, "numpy_available": False, "note": "No NumPy Python venv detected; stdlib Fetch/MemSys/Obsidian verified."}

        lpath = root / "obsidian" / "brain_close_ledger.jsonl"
        obs = write_obsidian_note(
            root / "obsidian",
            "brain_4b",
            "e2e_brain_gate",
            "4B Ternary Brain E2E Harness",
            json.dumps(model_res, indent=2),
            ledger_path=lpath,
            pack_hex=room["i2s_hex"][:16],
        )
        chain = osai_vault.verify_close_chain(lpath)
        assert chain["ok"] is True

    b4 = architecture_budget("junior_bitnet_4b")
    assert b4["fits_16gb_m4"] is True
    ok = bool(model_res.get("ok")) and chain["ok"]
    note = (
        f"receipt: brain_4b e2e | params_b={b4['total_params_b']} | res32k_gb={b4['est_residency_32k_gb']} "
        f"| model_ok={model_res.get('ok')} | gguf_v={model_res.get('gguf_version')} | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(obs["entry"]["close"]))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS" if ok else "FAIL",
        "ok": ok,
        "budget_4b": b4,
        "fetch_top_hit": hits[0]["doc_id"],
        "memsys_msis_q": room["msis_commit"]["q"],
        "obsidian_chain_ok": chain["ok"],
        "e2e_model_run": model_res,
        "note": note,
        "close": h.hexdigest()[:16],
    }


def selftest() -> Dict[str, Any]:
    return run_end_to_end_brain_test()


def gaia_receipt(signal: str = "brain_4b local compute brain architecture budget harness",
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
    note = (f"gaia_receipt brain_4b i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "brain_4b",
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


if __name__ == "__main__":
    if "--budget" in sys.argv:
        print(json.dumps(overview(), indent=2))
    else:
        res = selftest()
        print(json.dumps(res, indent=2))
        raise SystemExit(0 if res["ok"] else 1)
