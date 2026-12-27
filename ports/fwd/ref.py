"""ref: exact NumPy reference forward pass for BitNet b1.58 ternary transformer.

Protocol: goldend-osai-omega/1

Matches ports/fwd/fwd.c bit-for-bit on integer ternary matmuls and within fp32
rounding (~1e-4) on full multi-layer transformer logits.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

PROTOCOL = "goldend-osai-omega/1"


@dataclass
class ModelConfig:
    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_dim: int
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.head_dim * self.n_kv_heads

    def param_count(self) -> int:
        n = self.vocab_size * self.dim  # tok_emb
        if not self.tie_embeddings:
            n += self.vocab_size * self.dim
        n += self.dim  # final_norm
        per_layer = (
            self.dim * 2  # attn_norm + ffn_norm
            + self.dim * self.dim  # wq
            + self.kv_dim * self.dim * 2  # wk, wv
            + self.dim * self.dim  # wo
            + self.ffn_dim * self.dim * 2  # w_gate, w_up
            + self.dim * self.ffn_dim  # w_down
        )
        return n + self.n_layers * per_layer


def round_half_away(x: np.ndarray) -> np.ndarray:
    """Match C99 roundf() (round half away from zero)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_weights_ternary(w: np.ndarray) -> tuple[np.ndarray, float]:
    """Absmean ternary quantization -> (int8 trits in {-1,0,+1}, float scale)."""
    scale = float(max(np.mean(np.abs(w)), 1e-5))
    q = np.clip(round_half_away(w / scale), -1.0, 1.0).astype(np.int8)
    return q, scale


def pack_i2s(trits: np.ndarray) -> np.ndarray:
    """Pack int8 trits [..., cols] (cols % 4 == 0) into canonical I2_S uint8 bytes."""
    t = np.asarray(trits, dtype=np.int8)
    assert t.shape[-1] % 4 == 0
    codes = np.where(t > 0, 1, np.where(t < 0, 2, 0)).astype(np.uint8)
    codes = codes.reshape(*t.shape[:-1], t.shape[-1] // 4, 4)
    packed = (
        codes[..., 0]
        | (codes[..., 1] << 2)
        | (codes[..., 2] << 4)
        | (codes[..., 3] << 6)
    ).astype(np.uint8)
    return np.ascontiguousarray(packed)


def unpack_i2s(packed: np.ndarray, cols: int) -> np.ndarray:
    p = np.asarray(packed, dtype=np.uint8)
    lut = np.array([0, 1, -1, 0], dtype=np.int8)
    c0 = lut[p & 3]
    c1 = lut[(p >> 2) & 3]
    c2 = lut[(p >> 4) & 3]
    c3 = lut[(p >> 6) & 3]
    out = np.stack([c0, c1, c2, c3], axis=-1).reshape(*p.shape[:-1], cols)
    return out


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ss = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ss.astype(np.float32) + np.float32(eps))
    return (x * inv * w).astype(np.float32)


def bitlinear_ref(x: np.ndarray, w_trits: np.ndarray, w_scale: float) -> np.ndarray:
    """Exact BitNet b1.58 matvec/matmul matching fwd.c."""
    x32 = x.astype(np.float32)
    absmax = np.max(np.abs(x32), axis=-1, keepdims=True)
    x_scale = np.maximum(absmax, np.float32(1e-5)) / np.float32(127.0)
    xq = np.clip(round_half_away(x32 / x_scale), -128.0, 127.0).astype(np.int32)
    acc = xq @ w_trits.astype(np.int32).T
    return (acc.astype(np.float32) * (np.float32(w_scale) * x_scale)).astype(np.float32)


def apply_rope_single(vec: np.ndarray, n_heads: int, head_dim: int, pos: int, theta: float) -> np.ndarray:
    v = vec.reshape(n_heads, head_dim).copy()
    i = np.arange(0, head_dim, 2, dtype=np.float32)
    freqs = 1.0 / (np.float32(theta) ** (i / np.float32(head_dim)))
    angles = np.float32(pos) * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    v0 = v[:, 0::2]
    v1 = v[:, 1::2]
    out = np.empty_like(v)
    out[:, 0::2] = v0 * c - v1 * s
    out[:, 1::2] = v0 * s + v1 * c
    return out.reshape(-1)


def forward_ref(cfg: ModelConfig, weights: dict, token_ids: list[int]) -> np.ndarray:
    """Run causal forward pass over token_ids, returning logits [len(token_ids), vocab_size]."""
    T = len(token_ids)
    k_cache = np.zeros((cfg.n_layers, cfg.max_seq_len, cfg.kv_dim), dtype=np.float32)
    v_cache = np.zeros((cfg.n_layers, cfg.max_seq_len, cfg.kv_dim), dtype=np.float32)
    logits_all = np.zeros((T, cfg.vocab_size), dtype=np.float32)
    kv_mul = cfg.n_heads // cfg.n_kv_heads
    inv_sqrt_hd = np.float32(1.0 / np.sqrt(cfg.head_dim))

    for pos, tid in enumerate(token_ids):
        x = weights["tok_emb"][tid].astype(np.float32).copy()
        for l in range(cfg.n_layers):
            ly = weights["layers"][l]
            xb = rmsnorm(x, ly["attn_norm"], cfg.rms_eps)
            q = bitlinear_ref(xb, ly["wq"][0], ly["wq"][1])
            k = bitlinear_ref(xb, ly["wk"][0], ly["wk"][1])
            v = bitlinear_ref(xb, ly["wv"][0], ly["wv"][1])

            q = apply_rope_single(q, cfg.n_heads, cfg.head_dim, pos, cfg.rope_theta)
            k = apply_rope_single(k, cfg.n_kv_heads, cfg.head_dim, pos, cfg.rope_theta)

            k_cache[l, pos] = k
            v_cache[l, pos] = v

            att_out = np.zeros(cfg.dim, dtype=np.float32)
            for h in range(cfg.n_heads):
                qh = q[h * cfg.head_dim : (h + 1) * cfg.head_dim]
                kvh = h // kv_mul
                kh = k_cache[l, : pos + 1, kvh * cfg.head_dim : (kvh + 1) * cfg.head_dim]
                vh = v_cache[l, : pos + 1, kvh * cfg.head_dim : (kvh + 1) * cfg.head_dim]
                scores = (kh @ qh) * inv_sqrt_hd
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                att_out[h * cfg.head_dim : (h + 1) * cfg.head_dim] = probs @ vh

            x = x + bitlinear_ref(att_out, ly["wo"][0], ly["wo"][1])

            xb = rmsnorm(x, ly["ffn_norm"], cfg.rms_eps)
            gate = bitlinear_ref(xb, ly["w_gate"][0], ly["w_gate"][1])
            up = bitlinear_ref(xb, ly["w_up"][0], ly["w_up"][1])
            silu = gate / (np.float32(1.0) + np.exp(-gate))
            x = x + bitlinear_ref(silu * up, ly["w_down"][0], ly["w_down"][1])

        xb = rmsnorm(x, weights["final_norm"], cfg.rms_eps)
        head = weights["tok_emb"] if cfg.tie_embeddings else weights["lm_head"]
        logits_all[pos] = head @ xb
    return logits_all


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
    _signal = "ports.fwd.ref NumPy ternary forward reference protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.fwd.ref gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    return {
        "protocol": _PROTOCOL,
        "module": "ports.fwd.ref",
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
