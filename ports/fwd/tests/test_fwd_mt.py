"""Tests for ports.fwd.engine_mt (pthreads multithreaded forward pass).

Protocol: goldend-osai-omega/1
Pure user-space. Checks that logits are bit-identical (raw float32 bytes) to the
unchanged single-thread CForwardEngine at 1, 2, 4 and 8 threads, on a small
random model, plus thread-count handling and repeated pool shutdown.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from ports.fwd import ModelConfig, quantize_weights_ternary, CForwardEngine
from ports.fwd.engine_mt import CForwardEngineMT, load_mt_lib
from ports.pack import write_gguf

THREADS = [1, 2, 4, 8]


def _make_random_model(seed: int = 11) -> tuple[ModelConfig, dict]:
    rng = np.random.default_rng(seed)
    cfg = ModelConfig(
        vocab_size=96,
        dim=32,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=48,
        max_seq_len=64,
        rope_theta=10000.0,
        rms_eps=1e-5,
        tie_embeddings=True,
    )

    def mk_q(r, c):
        w = rng.normal(0.0, 0.25, size=(r, c)).astype(np.float32)
        return quantize_weights_ternary(w)

    layers = []
    for _ in range(cfg.n_layers):
        layers.append({
            "attn_norm": rng.uniform(0.8, 1.2, size=(cfg.dim,)).astype(np.float32),
            "ffn_norm": rng.uniform(0.8, 1.2, size=(cfg.dim,)).astype(np.float32),
            "wq": mk_q(cfg.dim, cfg.dim),
            "wk": mk_q(cfg.kv_dim, cfg.dim),
            "wv": mk_q(cfg.kv_dim, cfg.dim),
            "wo": mk_q(cfg.dim, cfg.dim),
            "w_gate": mk_q(cfg.ffn_dim, cfg.dim),
            "w_up": mk_q(cfg.ffn_dim, cfg.dim),
            "w_down": mk_q(cfg.dim, cfg.ffn_dim),
        })
    weights = {
        "tok_emb": rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.dim)).astype(np.float32),
        "final_norm": rng.uniform(0.8, 1.2, size=(cfg.dim,)).astype(np.float32),
        "layers": layers,
    }
    return cfg, weights


@pytest.fixture(scope="module")
def gguf_path():
    cfg, weights = _make_random_model()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mt_tiny.gguf"
        write_gguf(p, cfg, weights, name="mt-tiny-test")
        yield p


PROMPTS = [
    [1, 5, 12, 3, 7, 2, 9, 9, 40, 41, 2, 3],
    [0, 63, 17, 17, 4],
    [9],
    list(range(0, 60, 2)),
]


@pytest.mark.parametrize("threads", THREADS)
def test_mt_logits_bit_identical(gguf_path, threads):
    st = CForwardEngine(gguf_path)
    mt = CForwardEngineMT(gguf_path, threads=threads)
    try:
        assert mt.threads == threads
        for prompt in PROMPTS:
            a = st.forward_logits(prompt)
            b = mt.forward_logits(prompt)
            assert a.shape == b.shape
            assert a.tobytes() == b.tobytes(), f"logits differ at {threads} threads for {prompt}"
    finally:
        st.close()
        mt.close()


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("temperature,top_k", [(0.0, 1), (0.8, 10)])
def test_mt_generate_identical(gguf_path, threads, temperature, top_k):
    st = CForwardEngine(gguf_path)
    mt = CForwardEngineMT(gguf_path, threads=threads)
    try:
        for prompt in PROMPTS:
            a = st.generate(prompt, max_new=20, temperature=temperature, top_k=top_k, eos_id=999, seed=123)
            b = mt.generate(prompt, max_new=20, temperature=temperature, top_k=top_k, eos_id=999, seed=123)
            assert a == b, f"generation differs at {threads} threads for {prompt}"
    finally:
        st.close()
        mt.close()


def test_thread_count_handling(gguf_path, monkeypatch):
    lib = load_mt_lib()
    monkeypatch.delenv("FWD_THREADS", raising=False)
    assert lib.fwd_mt_resolve_threads(0) == 1
    assert lib.fwd_mt_resolve_threads(-5) == 1
    assert lib.fwd_mt_resolve_threads(3) == 3
    assert lib.fwd_mt_resolve_threads(100000) == 256
    for bad in ("0", "-2", "abc", "4x", "", "  "):
        monkeypatch.setenv("FWD_THREADS", bad)
        assert lib.fwd_mt_resolve_threads(0) == 1, bad
    monkeypatch.setenv("FWD_THREADS", "4")
    assert lib.fwd_mt_resolve_threads(0) == 4
    assert lib.fwd_mt_resolve_threads(2) == 2  # explicit wins over env
    monkeypatch.setenv("FWD_THREADS", "99999")
    assert lib.fwd_mt_resolve_threads(0) == 256

    # Negative explicit count falls back to FWD_THREADS, or to 1 if unset.
    monkeypatch.delenv("FWD_THREADS", raising=False)
    st = CForwardEngine(gguf_path)
    mt = CForwardEngineMT(gguf_path, threads=-3)
    try:
        assert mt.threads == 1
        assert st.forward_logits(PROMPTS[0]).tobytes() == mt.forward_logits(PROMPTS[0]).tobytes()
    finally:
        st.close()
        mt.close()


def test_repeated_pool_shutdown(gguf_path):
    st = CForwardEngine(gguf_path)
    ref = st.forward_logits(PROMPTS[0]).tobytes()
    st.close()
    for i in range(20):
        mt = CForwardEngineMT(gguf_path, threads=THREADS[i % len(THREADS)])
        try:
            assert mt.forward_logits(PROMPTS[0]).tobytes() == ref
        finally:
            mt.close()
            mt.close()  # double close must be harmless
