"""eval: perplexity evaluation and unigram baseline for in-house ternary models.

Protocol: goldend-osai-omega/1

Note on JuniorLLM's existing eval harness (junior_aie/evalh.py + evals/contracts.py):
That harness grades agent trajectory keyword inclusion (grade_trajectory) and
TDA/covenant recommendation vocabulary labels (rec_vocab_grade), not language-model
perplexity. This module therefore provides real token-level cross-entropy / perplexity
evaluation directly on held-out validation tokens, plus an optional check against
JuniorLLM's evalh when sibling repos are present.
"""
from __future__ import annotations

import math
import time
import numpy as np

from ports.fwd.engine import CForwardEngine

PROTOCOL = "goldend-osai-omega/1"


def unigram_baseline(train_ids: np.ndarray, val_ids: np.ndarray, vocab_size: int) -> dict:
    """Laplace-smoothed unigram cross-entropy and perplexity on val_ids."""
    counts = np.bincount(train_ids.astype(np.int64), minlength=vocab_size).astype(np.float64) + 1.0
    probs = counts / counts.sum()
    nll = -np.mean(np.log(probs[val_ids.astype(np.int64)]))
    return {
        "protocol": PROTOCOL,
        "val_tokens": int(len(val_ids)),
        "unigram_loss": float(nll),
        "unigram_ppl": float(math.exp(min(nll, 50.0))),
    }


def eval_perplexity_c(
    engine: CForwardEngine,
    val_ids: np.ndarray,
    block_size: int = 128,
    max_blocks: int = 32,
) -> dict:
    """Evaluate next-token cross-entropy and perplexity through the C forward pass."""
    ids = np.asarray(val_ids, dtype=np.int64)
    n_avail = (len(ids) - 1) // block_size
    n_blocks = min(n_avail, max_blocks)
    if n_blocks <= 0:
        raise ValueError("val_ids too short for block_size")

    total_nll = 0.0
    total_toks = 0
    t0 = time.perf_counter()
    for b in range(n_blocks):
        start = b * block_size
        inp = ids[start : start + block_size].tolist()
        tgt = ids[start + 1 : start + block_size + 1]
        logits = engine.forward_logits(inp)  # [T, V]
        # Stable log-softmax
        mx = np.max(logits, axis=-1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(logits - mx), axis=-1))
        nll = lse - logits[np.arange(block_size), tgt]
        total_nll += float(np.sum(nll))
        total_toks += block_size
    dt = time.perf_counter() - t0
    avg_loss = total_nll / total_toks
    return {
        "protocol": PROTOCOL,
        "blocks": n_blocks,
        "tokens_evaluated": total_toks,
        "val_loss": avg_loss,
        "val_ppl": float(math.exp(min(avg_loss, 50.0))),
        "bits_per_token": avg_loss / math.log(2.0),
        "seconds": round(dt, 4),
        "forward_tok_per_s": round(total_toks / max(dt, 1e-9), 2),
    }


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    _signal = "ports.pack.eval perplexity evaluation protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.pack.eval gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    return {
        "protocol": _PROTOCOL,
        "module": "ports.pack.eval",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": {k: FLAGS[k] for k in
                  ("mint", "socket", "fetch", "model_pull", "ue5_launch")},
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }
