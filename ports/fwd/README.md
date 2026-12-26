# ports/fwd

Protocol: `goldend-osai-omega/1`

Portable C99 decoder-only ternary transformer forward pass (BitNet b1.58 with I2_S 2-bit packed weights and int8 per-token absmax activations), plus an exact NumPy reference implementation and an optional ARM64 NEON SIMD path.

## What works
- Full transformer forward pass in C99: token embedding, RMSNorm, BitLinear (2-bit I2_S weights + int8 activations, zero float multiplies in the ternary dot product), RoPE, causal multi-head / GQA attention with KV cache, SwiGLU FFN, final RMSNorm, output head, and seeded greedy/temperature/top-k sampling.
- Whole prompt prefill + token generation runs inside C (`fwd_generate`) with no per-matvec Python/ctypes overhead.
- Direct GGUF v3 loader in C (`fwd_load_gguf`).
- ARM64 NEON SIMD BitLinear kernel guarded by `__ARM_NEON` / `__aarch64__` (disable with `-DFWD_NO_NEON`).
- Verified parity against NumPy reference and between x86_64, aarch64+NEON, and aarch64-no-NEON.

## What does not work yet
- Single-threaded CPU execution (no pthread/OpenMP row splitting yet).
- No Metal / MLX backend yet (planned for Apple Silicon).
