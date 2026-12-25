"""Tests for ports.pack (GGUF v3 roundtrip, slot.py header check, perplexity eval)."""
from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np

from ports.fwd import ModelConfig, quantize_weights_ternary, CForwardEngine
from ports.pack import write_gguf, read_gguf_tokenizer, unigram_baseline, eval_perplexity_c
from ports.tok import Tokenizer


def test_gguf_write_slot_header_and_eval():
    rng = np.random.default_rng(11)
    tok = Tokenizer.train(b"goldend-osai-omega/1 junior_bitnet ternary kernel\n" * 30, vocab_size=290)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        dim=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        ffn_dim=48,
        max_seq_len=32,
    )
    def mk_q(r, c):
        return quantize_weights_ternary(rng.normal(0, 0.2, size=(r, c)).astype(np.float32))
    weights = {
        "tok_emb": rng.normal(0, 0.2, size=(cfg.vocab_size, cfg.dim)).astype(np.float32),
        "final_norm": np.ones((cfg.dim,), dtype=np.float32),
        "layers": [{
            "attn_norm": np.ones((cfg.dim,), dtype=np.float32),
            "ffn_norm": np.ones((cfg.dim,), dtype=np.float32),
            "wq": mk_q(cfg.dim, cfg.dim),
            "wk": mk_q(cfg.kv_dim, cfg.dim),
            "wv": mk_q(cfg.kv_dim, cfg.dim),
            "wo": mk_q(cfg.dim, cfg.dim),
            "w_gate": mk_q(cfg.ffn_dim, cfg.dim),
            "w_up": mk_q(cfg.ffn_dim, cfg.dim),
            "w_down": mk_q(cfg.dim, cfg.ffn_dim),
        }],
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.gguf"
        info = write_gguf(p, cfg, weights, tokenizer=tok, name="junior-bitnet-test")
        assert info["parameter_count"] == cfg.param_count()

        # Round-trip embedded tokenizer
        tok2 = read_gguf_tokenizer(p)
        assert tok2 is not None
        assert tok2.merges == tok.merges

        # Verify ports.osai.slot.read_header compatibility if ports.osai is present
        try:
            from ports.osai import slot
            hdr = slot.read_header(p)
            assert hdr["magic_ok"] is True
            assert hdr["gguf_version"] == 3
            assert hdr["architecture"] == "junior_bitnet"
            assert hdr["parameter_count"] == cfg.param_count()
            assert hdr["quantization"] == "TQ2_0"
            assert hdr["tokenizer"] == "junior_bpe"
        except ImportError:
            pass

        # Perplexity eval via C forward pass
        eng = CForwardEngine(p)
        try:
            val_ids = np.array(tok.encode("goldend-osai-omega/1 junior_bitnet ternary kernel\n" * 20), dtype=np.int64)
            ub = unigram_baseline(val_ids, val_ids, cfg.vocab_size)
            ev = eval_perplexity_c(eng, val_ids, block_size=16, max_blocks=4)
            assert ub["unigram_ppl"] > 1.0
            assert ev["val_ppl"] > 1.0
            assert ev["tokens_evaluated"] == 64
        finally:
            eng.close()
