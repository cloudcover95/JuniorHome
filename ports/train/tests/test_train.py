"""Tests for ports.train (finite-difference gradient check + STE convergence + checkpointing)."""
from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np

from ports.fwd.ref import ModelConfig
from ports.train import init_latent_weights, loss_and_grads, AdamW, save_checkpoint, load_checkpoint
from ports.train.trainer import _flat_params


def test_numerical_gradient_check():
    """Verify manual backprop matches central finite differences on every parameter tensor."""
    cfg = ModelConfig(
        vocab_size=16,
        dim=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        ffn_dim=12,
        max_seq_len=16,
        tie_embeddings=True,
    )
    weights = init_latent_weights(cfg, seed=123)
    weights["tok_emb"] *= 10.0  # keep O(0.2) scale for stable fp32 finite differences
    rng = np.random.default_rng(7)
    x_ids = rng.integers(0, cfg.vocab_size, size=(2, 6), dtype=np.int64)
    y_ids = rng.integers(0, cfg.vocab_size, size=(2, 6), dtype=np.int64)

    loss0, grads = loss_and_grads(cfg, weights, x_ids, y_ids, quantize=False)
    assert np.isfinite(loss0)

    eps = 2e-3
    checked = 0
    for name, param in _flat_params(weights):
        g_ana = grads[name]
        assert g_ana.shape == param.shape
        flat = param.reshape(-1)
        g_flat = g_ana.reshape(-1)
        idxs = rng.choice(len(flat), size=min(3, len(flat)), replace=False)
        for idx in idxs:
            orig = float(flat[idx])
            flat[idx] = orig + eps
            lp, _ = loss_and_grads(cfg, weights, x_ids, y_ids, quantize=False)
            flat[idx] = orig - eps
            lm, _ = loss_and_grads(cfg, weights, x_ids, y_ids, quantize=False)
            flat[idx] = orig
            g_num = (lp - lm) / (2.0 * eps)
            g_a = float(g_flat[idx])
            abs_err = abs(g_a - g_num)
            rel_err = abs_err / max(1e-2, abs(g_num), abs(g_a))
            assert abs_err < 5e-4 or rel_err < 1e-2, (
                f"grad mismatch on {name}[{idx}]: ana={g_a:.6f} num={g_num:.6f} abs={abs_err:.2e} rel={rel_err:.4f}"
            )
            checked += 1
    assert checked >= 40


def test_ste_quantized_training_reduces_loss_and_checkpoints():
    cfg = ModelConfig(
        vocab_size=32,
        dim=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        ffn_dim=24,
        max_seq_len=16,
    )
    weights = init_latent_weights(cfg, seed=5)
    opt = AdamW(weights, lr=5e-3)
    seq = np.array([1, 2, 3, 4, 5, 6, 7, 8] * 4, dtype=np.int64)
    xb = np.stack([seq[:12], seq[4:16]])
    yb = np.stack([seq[1:13], seq[5:17]])

    loss_start, _ = loss_and_grads(cfg, weights, xb, yb, quantize=True)
    for _ in range(25):
        _, grads = loss_and_grads(cfg, weights, xb, yb, quantize=True)
        opt.step(weights, grads, lr=5e-3)
    loss_end, _ = loss_and_grads(cfg, weights, xb, yb, quantize=True)
    assert loss_end < loss_start * 0.6, f"STE loss did not drop enough: {loss_start:.3f} -> {loss_end:.3f}"

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "ckpt.npz"
        save_checkpoint(ckpt, cfg, weights, {"step": 25})
        cfg2, w2, meta2 = load_checkpoint(ckpt)
        assert cfg2 == cfg
        assert meta2["step"] == 25
        assert np.allclose(w2["tok_emb"], weights["tok_emb"])


def test_cosine_lr_wall_cap_decays():
    """Regression: max_steps=100000 + wall cap left LR at max_lr (2026-12-26
    train run). Denominator must recalibrate so final LR approaches min_lr."""
    from ports.train import cosine_lr, train_loop
    assert cosine_lr(0, 300, 3e-3, 3e-4, 20) < 3e-3
    assert abs(cosine_lr(300, 300, 3e-3, 3e-4, 20) - 3e-4) < 1e-12
    cfg = ModelConfig(vocab_size=64, dim=32, n_layers=2, n_heads=2,
                      n_kv_heads=1, ffn_dim=64, max_seq_len=32,
                      tie_embeddings=True)
    rng = np.random.default_rng(3)
    toks = rng.integers(0, 64, size=8192, dtype=np.int64)
    with tempfile.TemporaryDirectory() as td:
        s = train_loop(cfg, toks, toks, td, max_steps=100000, max_seconds=3.0,
                       batch_size=2, seq_len=32, warmup_steps=5, eval_every=10)
    assert s["steps_completed"] < 100000
    assert s["schedule_steps"] < 100000, s["schedule_steps"]
    lrs = [h["lr"] for h in s["history"] if h.get("lr") is not None]
    assert lrs and lrs[-1] < 0.5 * 3e-3, lrs
