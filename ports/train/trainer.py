"""trainer: NumPy ternary-aware (BitNet b1.58 STE) transformer trainer.

Protocol: goldend-osai-omega/1

Trains fp32 latent weights with absmean ternary weight quantization and int8
per-token absmax activation quantization in the forward pass, straight-through
estimator (STE) gradients, manual backprop, AdamW, and cosine LR schedule.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np

from ports.fwd.ref import ModelConfig, round_half_away

PROTOCOL = "goldend-osai-omega/1"


def init_latent_weights(cfg: ModelConfig, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    std = 1.0 / math.sqrt(cfg.dim)
    out_std = std / math.sqrt(2.0 * max(1, cfg.n_layers))

    def mat(r, c, s=std):
        return rng.normal(0.0, s, size=(r, c)).astype(np.float32)

    layers = []
    for _ in range(cfg.n_layers):
        layers.append({
            "attn_norm": np.ones((cfg.dim,), dtype=np.float32),
            "ffn_norm": np.ones((cfg.dim,), dtype=np.float32),
            "wq": mat(cfg.dim, cfg.dim),
            "wk": mat(cfg.kv_dim, cfg.dim),
            "wv": mat(cfg.kv_dim, cfg.dim),
            "wo": mat(cfg.dim, cfg.dim, out_std),
            "w_gate": mat(cfg.ffn_dim, cfg.dim),
            "w_up": mat(cfg.ffn_dim, cfg.dim),
            "w_down": mat(cfg.dim, cfg.ffn_dim, out_std),
        })
    weights = {
        "tok_emb": rng.normal(0.0, 0.02, size=(cfg.vocab_size, cfg.dim)).astype(np.float32),
        "final_norm": np.ones((cfg.dim,), dtype=np.float32),
        "layers": layers,
    }
    if not cfg.tie_embeddings:
        weights["lm_head"] = rng.normal(0.0, 0.02, size=(cfg.vocab_size, cfg.dim)).astype(np.float32)
    return weights


def _flat_params(weights: dict) -> list[tuple[str, np.ndarray]]:
    out = [("tok_emb", weights["tok_emb"]), ("final_norm", weights["final_norm"])]
    if "lm_head" in weights:
        out.append(("lm_head", weights["lm_head"]))
    for l, ly in enumerate(weights["layers"]):
        for k in ("attn_norm", "ffn_norm", "wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
            out.append((f"l{l}.{k}", ly[k]))
    return out


def _rmsnorm_fwd(x: np.ndarray, w: np.ndarray, eps: float):
    # x: [N, D]
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(ms + float(eps))).astype(np.float32)
    x_hat = x * inv
    y = x_hat * w
    return y, (x_hat, inv, w)


def _rmsnorm_bwd(dy: np.ndarray, cache):
    x_hat, inv, w = cache
    dw = np.sum(dy * x_hat, axis=0, dtype=np.float64).astype(np.float32)
    u = dy * w
    dot = np.mean(u * x_hat, axis=-1, keepdims=True)
    dx = inv * (u - x_hat * dot)
    return dx.astype(np.float32), dw


def _bitlinear_fwd(x: np.ndarray, w: np.ndarray, quantize: bool):
    if quantize:
        w_scale = np.float32(max(float(np.mean(np.abs(w))), 1e-5))
        w_q = np.clip(round_half_away(w / w_scale), -1.0, 1.0).astype(np.float32)
        w_eff = w_q * w_scale

        absmax = np.max(np.abs(x), axis=-1, keepdims=True)
        x_scale = np.maximum(absmax, np.float32(1e-5)) / np.float32(127.0)
        x_q = np.clip(round_half_away(x / x_scale), -128.0, 127.0).astype(np.float32)
        x_eff = x_q * x_scale
    else:
        w_eff = w
        x_eff = x
    y = x_eff @ w_eff.T
    return y, (x_eff, w_eff)


def _bitlinear_bwd(dy: np.ndarray, cache):
    x_eff, w_eff = cache
    dx = dy @ w_eff
    dw = dy.T @ x_eff
    return dx, dw


def _rope_cos_sin(T: int, head_dim: int, theta: float):
    pos = np.arange(T, dtype=np.float32)[:, None]
    i = np.arange(0, head_dim, 2, dtype=np.float32)[None, :]
    freqs = 1.0 / (np.float32(theta) ** (i / np.float32(head_dim)))
    angles = pos * freqs
    return np.cos(angles)[None, :, None, :], np.sin(angles)[None, :, None, :]


def _rope_fwd(v: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    # v: [B, T, H, hd]
    v0 = v[..., 0::2]
    v1 = v[..., 1::2]
    out = np.empty_like(v)
    out[..., 0::2] = v0 * c - v1 * s
    out[..., 1::2] = v0 * s + v1 * c
    return out


def _rope_bwd(dv: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    dv0 = dv[..., 0::2]
    dv1 = dv[..., 1::2]
    out = np.empty_like(dv)
    out[..., 0::2] = dv0 * c + dv1 * s
    out[..., 1::2] = -dv0 * s + dv1 * c
    return out


def loss_and_grads(
    cfg: ModelConfig,
    weights: dict,
    x_ids: np.ndarray,
    y_ids: np.ndarray,
    quantize: bool = True,
) -> tuple[float, dict[str, np.ndarray]]:
    """Forward + manual backward pass returning (scalar_loss, grads_by_flat_name)."""
    B, T = x_ids.shape
    N = B * T
    D = cfg.dim
    H = cfg.n_heads
    H_kv = cfg.n_kv_heads
    hd = cfg.head_dim
    kv_mul = H // H_kv
    inv_sqrt_hd = np.float32(1.0 / math.sqrt(hd))

    cos_t, sin_t = _rope_cos_sin(T, hd, cfg.rope_theta)
    causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

    x = weights["tok_emb"][x_ids].reshape(N, D).astype(np.float32)
    layer_caches = []

    for l in range(cfg.n_layers):
        ly = weights["layers"][l]
        xb, c_an = _rmsnorm_fwd(x, ly["attn_norm"], cfg.rms_eps)
        q, c_wq = _bitlinear_fwd(xb, ly["wq"], quantize)
        k, c_wk = _bitlinear_fwd(xb, ly["wk"], quantize)
        v, c_wv = _bitlinear_fwd(xb, ly["wv"], quantize)

        q4 = _rope_fwd(q.reshape(B, T, H, hd), cos_t, sin_t).transpose(0, 2, 1, 3)      # [B, H, T, hd]
        k4 = _rope_fwd(k.reshape(B, T, H_kv, hd), cos_t, sin_t).transpose(0, 2, 1, 3)   # [B, H_kv, T, hd]
        v4 = v.reshape(B, T, H_kv, hd).transpose(0, 2, 1, 3)                            # [B, H_kv, T, hd]

        if kv_mul > 1:
            k_rep = np.repeat(k4, kv_mul, axis=1)
            v_rep = np.repeat(v4, kv_mul, axis=1)
        else:
            k_rep, v_rep = k4, v4

        scores = (q4 @ k_rep.transpose(0, 1, 3, 2)) * inv_sqrt_hd + causal_mask
        s_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - s_max)
        probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

        att = (probs @ v_rep).transpose(0, 2, 1, 3).reshape(N, D)
        ao, c_wo = _bitlinear_fwd(att, ly["wo"], quantize)
        x1 = x + ao

        xb2, c_fn = _rmsnorm_fwd(x1, ly["ffn_norm"], cfg.rms_eps)
        gate, c_wg = _bitlinear_fwd(xb2, ly["w_gate"], quantize)
        up, c_wu = _bitlinear_fwd(xb2, ly["w_up"], quantize)
        sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -30.0, 30.0)))
        silu = gate * sig
        ffn_h = silu * up
        fo, c_wd = _bitlinear_fwd(ffn_h, ly["w_down"], quantize)
        x = x1 + fo

        layer_caches.append((
            c_an, c_wq, c_wk, c_wv, q4, k_rep, v_rep, probs, c_wo,
            c_fn, c_wg, c_wu, gate, sig, silu, up, c_wd,
        ))

    xf, c_final = _rmsnorm_fwd(x, weights["final_norm"], cfg.rms_eps)
    head = weights["tok_emb"] if cfg.tie_embeddings else weights["lm_head"]
    logits = xf @ head.T  # [N, V]

    # Cross-entropy loss
    l_max = np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits - l_max)
    sum_l = np.sum(exp_l, axis=-1, keepdims=True)
    probs_out = exp_l / sum_l
    y_flat = y_ids.reshape(N)
    nll = -(logits[np.arange(N), y_flat] - l_max[:, 0] - np.log(sum_l[:, 0]))
    loss = float(np.mean(nll))

    grads: dict[str, np.ndarray] = {}
    dlogits = probs_out
    dlogits[np.arange(N), y_flat] -= 1.0
    dlogits /= float(N)

    dxf = dlogits @ head
    dhead = dlogits.T @ xf
    if cfg.tie_embeddings:
        dtok_emb = dhead.astype(np.float32)
    else:
        grads["lm_head"] = dhead.astype(np.float32)
        dtok_emb = np.zeros_like(weights["tok_emb"])

    dx, grads["final_norm"] = _rmsnorm_bwd(dxf, c_final)

    for l in range(cfg.n_layers - 1, -1, -1):
        (
            c_an, c_wq, c_wk, c_wv, q4, k_rep, v_rep, probs, c_wo,
            c_fn, c_wg, c_wu, gate, sig, silu, up, c_wd,
        ) = layer_caches[l]

        # FFN residual backward
        dffn_h, grads[f"l{l}.w_down"] = _bitlinear_bwd(dx, c_wd)
        dup = dffn_h * silu
        dsilu_dg = sig * (1.0 + gate * (1.0 - sig))
        dgate = dffn_h * up * dsilu_dg
        dxb2_g, grads[f"l{l}.w_gate"] = _bitlinear_bwd(dgate, c_wg)
        dxb2_u, grads[f"l{l}.w_up"] = _bitlinear_bwd(dup, c_wu)
        dx1_norm, grads[f"l{l}.ffn_norm"] = _rmsnorm_bwd(dxb2_g + dxb2_u, c_fn)
        dx1 = dx + dx1_norm

        # Attention residual backward
        datt, grads[f"l{l}.wo"] = _bitlinear_bwd(dx1, c_wo)
        dO = datt.reshape(B, T, H, hd).transpose(0, 2, 1, 3)  # [B, H, T, hd]
        dP = dO @ v_rep.transpose(0, 1, 3, 2)
        dV_rep = probs.transpose(0, 1, 3, 2) @ dO
        dS = probs * (dP - np.sum(dP * probs, axis=-1, keepdims=True))
        dS_scaled = dS * inv_sqrt_hd
        dQ4 = dS_scaled @ k_rep
        dK_rep = dS_scaled.transpose(0, 1, 3, 2) @ q4

        if kv_mul > 1:
            dK4 = dK_rep.reshape(B, H_kv, kv_mul, T, hd).sum(axis=2)
            dV4 = dV_rep.reshape(B, H_kv, kv_mul, T, hd).sum(axis=2)
        else:
            dK4, dV4 = dK_rep, dV_rep

        dq = _rope_bwd(dQ4.transpose(0, 2, 1, 3), cos_t, sin_t).reshape(N, D)
        dk = _rope_bwd(dK4.transpose(0, 2, 1, 3), cos_t, sin_t).reshape(N, cfg.kv_dim)
        dv = dV4.transpose(0, 2, 1, 3).reshape(N, cfg.kv_dim)

        dxb_q, grads[f"l{l}.wq"] = _bitlinear_bwd(dq, c_wq)
        dxb_k, grads[f"l{l}.wk"] = _bitlinear_bwd(dk, c_wk)
        dxb_v, grads[f"l{l}.wv"] = _bitlinear_bwd(dv, c_wv)
        dx_norm, grads[f"l{l}.attn_norm"] = _rmsnorm_bwd(dxb_q + dxb_k + dxb_v, c_an)
        dx = dx1 + dx_norm

    np.add.at(dtok_emb, x_ids.reshape(N), dx)
    grads["tok_emb"] = dtok_emb
    return loss, grads


class AdamW:
    def __init__(self, weights: dict, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.95, eps: float = 1e-8, weight_decay: float = 0.01):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_num = 0
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        for name, arr in _flat_params(weights):
            self.m[name] = np.zeros_like(arr, dtype=np.float32)
            self.v[name] = np.zeros_like(arr, dtype=np.float32)

    def step(self, weights: dict, grads: dict[str, np.ndarray], lr: float, max_grad_norm: float = 1.0) -> float:
        self.step_num += 1
        total_sq = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())
        gnorm = math.sqrt(total_sq)
        clip = (max_grad_norm / gnorm) if (max_grad_norm > 0 and gnorm > max_grad_norm) else 1.0

        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** self.step_num
        bc2 = 1.0 - b2 ** self.step_num

        for name, param in _flat_params(weights):
            g = grads[name] * np.float32(clip)
            m = self.m[name]
            v = self.v[name]
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            if param.ndim >= 2 and name != "tok_emb":
                param *= (1.0 - lr * self.weight_decay)
            param -= lr * (m_hat / (np.sqrt(v_hat) + self.eps))
        return gnorm


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def save_checkpoint(path: str | Path, cfg: ModelConfig, weights: dict, meta: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: arr for name, arr in _flat_params(weights)}
    np.savez(p, **arrays)
    meta_path = p.with_suffix(".json")
    meta_path.write_text(json.dumps({"protocol": PROTOCOL, "config": cfg.__dict__, **meta}, indent=2), encoding="utf-8")


def load_checkpoint(path: str | Path) -> tuple[ModelConfig, dict, dict]:
    p = Path(path)
    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    cfg = ModelConfig(**meta["config"])
    npz = np.load(p)
    layers = []
    for l in range(cfg.n_layers):
        layers.append({
            k: npz[f"l{l}.{k}"].astype(np.float32)
            for k in ("attn_norm", "ffn_norm", "wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")
        })
    weights = {
        "tok_emb": npz["tok_emb"].astype(np.float32),
        "final_norm": npz["final_norm"].astype(np.float32),
        "layers": layers,
    }
    if not cfg.tie_embeddings and "lm_head" in npz:
        weights["lm_head"] = npz["lm_head"].astype(np.float32)
    return cfg, weights, meta


def sample_batch(tokens: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    max_start = len(tokens) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([tokens[s : s + seq_len] for s in starts]).astype(np.int64)
    y = np.stack([tokens[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
    return x, y


def eval_loss(cfg: ModelConfig, weights: dict, val_tokens: np.ndarray, batch_size: int, seq_len: int, n_batches: int = 8, quantize: bool = True) -> float:
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(n_batches):
        xb, yb = sample_batch(val_tokens, batch_size, seq_len, rng)
        l, _ = loss_and_grads(cfg, weights, xb, yb, quantize=quantize)
        losses.append(l)
    return float(np.mean(losses))


def train_loop(
    cfg: ModelConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    out_dir: str | Path,
    max_steps: int = 200,
    max_seconds: float = 300.0,
    batch_size: int = 4,
    seq_len: int = 128,
    max_lr: float = 3e-3,
    min_lr: float = 3e-4,
    warmup_steps: int = 20,
    eval_every: int = 25,
    ckpt_every: int = 50,
    seed: int = 42,
    weights: dict | None = None,
    schedule_steps: int | None = None,
    step_offset: int = 0,
    opt: AdamW | None = None,
) -> dict:
    """Run ternary-aware training with wall-clock cap and regular checkpointing.

    Cosine denominator is schedule_steps (default max_steps). When the wall
    cap binds first (max_seconds with max_steps huge), the denominator is
    recalibrated from measured step time so LR actually decays to min_lr
    instead of staying at max_lr for the whole run.

    Continuous schedule across chunked calls (e.g. alternating STE/JEPA
    phases): pass step_offset=steps already done and schedule_steps=total
    planned, plus the same opt object to persist AdamW moments/step_num.
    LR then follows one cosine over the whole run instead of restarting
    warmup+cosine per chunk. Defaults preserve prior behaviour exactly.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if weights is None:
        weights = init_latent_weights(cfg, seed=seed)
    if opt is None:
        opt = AdamW(weights, lr=max_lr, weight_decay=0.01)
    rng = np.random.default_rng(seed + 1)

    t_start = time.perf_counter()
    tokens_seen = 0
    history = []
    best_val = float("inf")

    # Initial eval
    val0 = eval_loss(cfg, weights, val_tokens, batch_size=min(batch_size, 4), seq_len=seq_len, n_batches=4, quantize=True)
    history.append({"step": 0, "tokens": 0, "train_loss": None, "val_loss": round(val0, 4), "val_ppl": round(math.exp(min(val0, 50.0)), 2), "elapsed_s": 0.0})
    best_val = val0

    sched = schedule_steps if schedule_steps is not None else max_steps
    step = 0
    for step in range(1, max_steps + 1):
        elapsed_pre = time.perf_counter() - t_start
        if elapsed_pre >= max_seconds:
            step -= 1
            break
        if schedule_steps is None and step > warmup_steps and elapsed_pre > 0:
            # Wall-cap recalibration: steps achievable inside max_seconds.
            est_total = int((step - 1) * max_seconds / elapsed_pre)
            if warmup_steps < est_total < sched:
                sched = est_total
        lr = cosine_lr(step_offset + step - 1, sched, max_lr, min_lr, warmup_steps)
        xb, yb = sample_batch(train_tokens, batch_size, seq_len, rng)
        t_loss, grads = loss_and_grads(cfg, weights, xb, yb, quantize=True)
        gnorm = opt.step(weights, grads, lr=lr, max_grad_norm=1.0)
        tokens_seen += batch_size * seq_len

        if step % eval_every == 0 or step == max_steps or (time.perf_counter() - t_start) >= max_seconds:
            v_loss = eval_loss(cfg, weights, val_tokens, batch_size=min(batch_size, 4), seq_len=seq_len, n_batches=4, quantize=True)
            elapsed = time.perf_counter() - t_start
            rec = {
                "step": step,
                "tokens": tokens_seen,
                "lr": round(lr, 6),
                "train_loss": round(t_loss, 4),
                "val_loss": round(v_loss, 4),
                "val_ppl": round(math.exp(min(v_loss, 50.0)), 2),
                "gnorm": round(gnorm, 3),
                "tok_per_s": round(tokens_seen / max(elapsed, 1e-9), 1),
                "elapsed_s": round(elapsed, 2),
            }
            history.append(rec)
            print(
                f"step {step:4d} | tok {tokens_seen:8,d} | train {t_loss:.4f} | val {v_loss:.4f} (ppl {rec['val_ppl']:.1f}) | {rec['tok_per_s']:.0f} tok/s | {elapsed:.1f}s",
                flush=True,
            )
            if v_loss < best_val:
                best_val = v_loss
                save_checkpoint(out / "best.npz", cfg, weights, {"step": step, "tokens": tokens_seen, "val_loss": v_loss})

        if step % ckpt_every == 0:
            save_checkpoint(out / "latest.npz", cfg, weights, {"step": step, "tokens": tokens_seen})

    total_elapsed = time.perf_counter() - t_start
    save_checkpoint(out / "latest.npz", cfg, weights, {"step": step, "tokens": tokens_seen, "elapsed_s": total_elapsed})
    summary = {
        "protocol": PROTOCOL,
        "param_count": cfg.param_count(),
        "steps_completed": step,
        "step_offset": step_offset,
        "opt_step_num": opt.step_num,
        "schedule_steps": sched,
        "tokens_seen": tokens_seen,
        "elapsed_s": round(total_elapsed, 2),
        "train_tok_per_s": round(tokens_seen / max(total_elapsed, 1e-9), 2),
        "best_val_loss": round(best_val, 4),
        "best_val_ppl": round(math.exp(min(best_val, 50.0)), 2),
        "history": history,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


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
    _signal = "ports.train.trainer ternary-aware STE trainer protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.train.trainer gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    return {
        "protocol": _PROTOCOL,
        "module": "ports.train.trainer",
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
