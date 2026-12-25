"""Tests for ports.fwd (C99 forward pass, NumPy parity, sampling, optional ARM64 qemu)."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pytest

from ports.fwd import (
    ModelConfig,
    quantize_weights_ternary,
    pack_i2s,
    unpack_i2s,
    forward_ref,
    build_c_lib,
    CForwardEngine,
)
from ports.pack import write_gguf


def _make_random_model(seed: int = 7) -> tuple[ModelConfig, dict]:
    rng = np.random.default_rng(seed)
    cfg = ModelConfig(
        vocab_size=64,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=48,
        max_seq_len=32,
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


def test_i2s_pack_unpack():
    rng = np.random.default_rng(1)
    trits = rng.integers(-1, 2, size=(16, 64), dtype=np.int8)
    packed = pack_i2s(trits)
    assert packed.shape == (16, 16)
    assert np.array_equal(unpack_i2s(packed, 64), trits)


def test_c_matches_numpy_reference():
    build_c_lib()
    cfg, weights = _make_random_model(seed=42)
    with tempfile.TemporaryDirectory() as td:
        gguf_path = Path(td) / "tiny.gguf"
        write_gguf(gguf_path, cfg, weights, name="tiny-test")
        eng = CForwardEngine(gguf_path)
        try:
            for prompt in ([1, 5, 12, 3, 7, 2], [0, 63, 17, 17, 4], [9]):
                ref = forward_ref(cfg, weights, prompt)
                got = eng.forward_logits(prompt)
                max_diff = float(np.max(np.abs(ref - got)))
                assert max_diff < 5e-4, f"max logit diff {max_diff} too large for prompt {prompt}"

            # Deterministic seeded sampling
            g1 = eng.generate([1, 5, 12], max_new=8, temperature=0.8, top_k=10, eos_id=999, seed=123)
            g2 = eng.generate([1, 5, 12], max_new=8, temperature=0.8, top_k=10, eos_id=999, seed=123)
            assert g1 == g2 and len(g1) == 8
            # Greedy matches argmax of ref logits at first step
            ref0 = forward_ref(cfg, weights, [1, 5, 12])[-1]
            gg = eng.generate([1, 5, 12], max_new=1, temperature=0.0, top_k=1, eos_id=999, seed=1)
            assert gg == [int(np.argmax(ref0))]
        finally:
            eng.close()


def test_aarch64_neon_and_scalar_parity():
    if not shutil.which("aarch64-linux-gnu-gcc") or not shutil.which("qemu-aarch64"):
        pytest.skip("aarch64-linux-gnu-gcc or qemu-aarch64 not installed")

    cfg, weights = _make_random_model(seed=99)
    mod_dir = Path(__file__).resolve().parent.parent
    fwd_c = mod_dir / "fwd.c"
    arm_c = mod_dir / "arm_test.c"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gguf_path = td_p / "arm_test.gguf"
        write_gguf(gguf_path, cfg, weights, name="arm-parity")

        x86_bin = td_p / "test_x86"
        arm_neon_bin = td_p / "test_arm_neon"
        arm_noneon_bin = td_p / "test_arm_noneon"

        subprocess.run(["cc", "-O3", "-std=c99", str(fwd_c), str(arm_c), "-lm", "-o", str(x86_bin)], check=True)
        subprocess.run(
            ["aarch64-linux-gnu-gcc", "-O3", "-std=c99", "-static", str(fwd_c), str(arm_c), "-lm", "-o", str(arm_neon_bin)],
            check=True,
        )
        subprocess.run(
            ["aarch64-linux-gnu-gcc", "-O3", "-std=c99", "-DFWD_NO_NEON", "-static", str(fwd_c), str(arm_c), "-lm", "-o", str(arm_noneon_bin)],
            check=True,
        )

        out_x86 = subprocess.run([str(x86_bin), str(gguf_path)], capture_output=True, text=True, check=True).stdout
        out_neon = subprocess.run(["qemu-aarch64", str(arm_neon_bin), str(gguf_path)], capture_output=True, text=True, check=True).stdout
        out_noneon = subprocess.run(["qemu-aarch64", str(arm_noneon_bin), str(gguf_path)], capture_output=True, text=True, check=True).stdout

        assert "neon=0" in out_x86
        assert "neon=1" in out_neon
        assert "neon=0" in out_noneon

        def parse_logits(txt: str) -> tuple[np.ndarray, str]:
            vals = []
            greedy = ""
            for line in txt.splitlines():
                if line.startswith("logit["):
                    vals.append(float(line.split("=")[1]))
                elif line.startswith("greedy="):
                    greedy = line
            return np.array(vals, dtype=np.float32), greedy

        lx, gx = parse_logits(out_x86)
        ln, gn = parse_logits(out_neon)
        ls, gs = parse_logits(out_noneon)

        assert np.max(np.abs(ln - ls)) < 1e-5, f"NEON vs scalar ARM mismatch: {ln} vs {ls}"
        assert np.max(np.abs(lx - ln)) < 1e-4, f"x86 vs ARM NEON mismatch: {lx} vs {ln}"
        assert gx == gn == gs
