/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * JuniorHome Sovereign Ternary (1.58-bit I2_S) Compute & Semantic Kernel Header.
 * Canonical I2_S 2-bit encoding (4 trits per byte, LSB-first):
 *   0b00 (0) ->  0 (zero / skip)
 *   0b01 (1) -> +1
 *   0b10 (2) -> -1
 */
#ifndef JUNIOR_TRIT_H
#define JUNIOR_TRIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JUNIOR_PROTOCOL_ID "goldend-osai-omega/1"
#define JUNIOR_TRIT_RATE 0.05f
#define JUNIOR_TRIT_EMBED_DIM 256
#define JUNIOR_TRIT_PACKED_BYTES (JUNIOR_TRIT_EMBED_DIM / 4) /* 64 bytes per chunk signature */
#define JUNIOR_TRIT_FEAT_DIM 512
#define JUNIOR_TRIT_FEAT_PACKED (JUNIOR_TRIT_FEAT_DIM / 4)   /* 128 bytes per projection row */

/* Pack/unpack raw int8_t trits in {-1, 0, +1} into canonical 2-bit I2_S bytes (n_trits % 4 == 0). */
void junior_i2s_pack(const int8_t *trits, size_t n_trits, uint8_t *out_packed);
void junior_i2s_unpack(const uint8_t *packed, size_t n_trits, int8_t *out_trits);

/* Encode/decode packed I2_S bytes to lowercase hex string (out_hex requires 2*n_bytes + 1). */
void junior_i2s_to_hex(const uint8_t *packed, size_t n_bytes, char *out_hex);
int  junior_i2s_from_hex(const char *hex, size_t n_bytes, uint8_t *out_packed);

/* Count non-zero active trits (L1 norm of ternary vector) in packed I2_S buffer. */
int32_t junior_i2s_active_count(const uint8_t *packed, size_t n_bytes);

/* Default wire math: Winsor-P95 clip -> junior_absmean gamma -> trit {-1,0,+1} -> I2_S packed bytes.
 * Returns computed junior_absmean scale factor (gamma), and writes active non-zero count if out_active != NULL.
 */
float junior_absmean_winsor_p95(
    const float *values,
    size_t n_trits,
    uint8_t *out_packed,
    int32_t *out_active
);

/* Three bit-exact ternary dot-product kernels over packed I2_S buffers (n_bytes = n_trits / 4):
 *   1. junior_i2s_dot_scalar : portable C11 explicit skip-zero reference (0 float multiplies)
 *   2. junior_i2s_dot_swar   : 64-bit register SWAR popcount (32 trits/step, branchless, 0 multiplies)
 *   3. junior_i2s_dot_neon   : Apple Silicon ARM64 NEON vcntq_u8 SIMD (256 trits/step unrolled, falls back to SWAR on non-ARM64)
 */
int32_t junior_i2s_dot_scalar(const uint8_t *a, const uint8_t *b, size_t n_bytes);
int32_t junior_i2s_dot_swar(const uint8_t *a, const uint8_t *b, size_t n_bytes);
int32_t junior_i2s_dot_neon(const uint8_t *a, const uint8_t *b, size_t n_bytes);

/* Packed 1.58-bit I2_S GEMV: y[rows] = W_i2s[rows, cols] @ x_i2s[cols] using NEON/SWAR popcount (0 multiplies).
 * cols_bytes = cols / 4. W_packed has rows * cols_bytes bytes.
 */
void junior_i2s_gemv(
    const uint8_t *w_packed,
    const uint8_t *x_packed,
    size_t rows,
    size_t cols_bytes,
    int32_t *out_y
);

/* Batch cosine-normalized ternary relevance scorer over N packed 64-byte signatures:
 * score_i = dot(query_sig, candidate_i) / sqrt(max(1, query_active * candidate_active_i))
 */
void junior_i2s_rank_batch(
    const uint8_t *query_sig,
    int32_t query_active,
    const uint8_t *candidate_sigs,
    const int32_t *candidate_actives,
    size_t n_candidates,
    size_t sig_bytes,
    float *out_scores
);

/* Initialize deterministic 1.58-bit projection weights (or load operator .i2s file if path != NULL). */
int junior_trit_encoder_init(const char *optional_weights_path);

/* Embed code/doc slice + symbol/path metadata into a 64-byte (256-trit) I2_S semantic signature.
 * Zero network, zero model pull, deterministic across runs. Returns active non-zero trits.
 */
int32_t junior_trit_embed_text(
    const char *path_hint,
    const char *symbol_hint,
    const char *text,
    size_t text_len,
    uint8_t out_sig[JUNIOR_TRIT_PACKED_BYTES]
);

/* Self-test all ternary math invariants (scalar == SWAR == NEON parity, Winsor-P95, semantic ranking).
 * Returns 0 on PASS, non-zero on failure.
 */
int junior_trit_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* JUNIOR_TRIT_H */
