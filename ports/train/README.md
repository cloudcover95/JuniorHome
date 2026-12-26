# ports/train

Protocol: `goldend-osai-omega/1`

Pure-NumPy ternary-aware (BitNet b1.58 STE) transformer trainer.

## What works
- Full forward + manual backprop through RMSNorm, RoPE, causal MHA/GQA attention, SwiGLU FFN, tied or untied embeddings, and cross-entropy loss.
- Absmean ternary weight quantization and int8 per-token absmax activation quantization in the forward pass with Straight-Through Estimator (STE) gradients to fp32 latent weights.
- Verified against central finite-difference numerical gradients on every parameter tensor.
- AdamW optimizer with gradient clipping, cosine LR schedule with warmup, train/val split, wall-clock cap, and `.npz` + `.json` checkpointing.

## What does not work yet
- CPU-only NumPy (no MLX/Metal backend yet; planned for Apple Silicon).
- Single-process training; suitable for proving 1M–50M configs on CPU, not 1B–4B from scratch.
