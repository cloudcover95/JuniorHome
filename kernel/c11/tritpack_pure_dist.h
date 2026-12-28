/* kernel/c11/tritpack_pure_dist.h
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 * Optional L1 C11/NEON/SWAR64 accelerator for JuniorHome trit-pack scoring, gating, argmax & top-K.
 * Reference remains Python L0; authoritative L3 C kernel ownership stays with goldend.
 */
#ifndef JUNIORHOME_TRITPACK_PURE_DIST_H
#define JUNIORHOME_TRITPACK_PURE_DIST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TP_OK               0
#define TP_ERR_BAD_ARG     -1
#define TP_ERR_BAD_TRIT    -2
#define TP_ERR_DIM_LIMIT   -3
#define TP_MAX_DIM       1024

typedef struct {
    int64_t best_idx;
    int64_t best_dist;
    int64_t best_key;
    int64_t coords_visited;
    int64_t rows_abandoned;
    int64_t eq;
} tp_argmin_result_t;

typedef struct {
    int64_t inside_count;
    int64_t escaped_count;
    int64_t coords_visited;
    int64_t horizon_d;
    int64_t eq;
} tp_horizon_result_t;

typedef struct {
    int64_t inside_count;
    int64_t escaped_count;
    int64_t energy_pruned;
    int64_t best_idx;
    int64_t best_key;
    int64_t eq;
} tp_batch_gate_result_t;

typedef struct {
    int64_t kept_count;
    int64_t passed_gate_count;
    int64_t energy_pruned;
    int64_t eq;
} tp_topk_result_t;

const char *tp_kernel_identity(void);

/* Convert strict gaia_i2s packed rows directly to 64-trit bit-plane words + energies.
 * Rejects invalid 0b11 trit codes and nonzero padding past dim with TP_ERR_BAD_TRIT. */
int tp_gaia_i2s_to_planes(
    const uint8_t *rows_i2s,
    int64_t n_rows,
    int64_t dim,
    uint64_t *out_rp_all,
    uint64_t *out_rn_all,
    int64_t *out_er_all
);

/* Pack 76 / Stage 115: 2-bit_count exact key = 29*a - 11*d - 9*(eq + er).
 * Uses 2-row AArch64 NEON pairing for n_words==1 (dim64) and 4-word NEON for n_words==4 (dim256). */
int tp_route_key_batch_planes(
    const uint64_t *qp,
    const uint64_t *qn,
    int64_t eq,
    const uint64_t *rp_all,
    const uint64_t *rn_all,
    const int64_t *er_all,
    int64_t n_rows,
    int64_t n_words,
    int64_t *out_keys
);

/* Array-based C11 gate over precomputed keys (eliminates Python list/mask loop). */
int tp_horizon_mask_from_keys(
    const int64_t *keys,
    int64_t n_rows,
    int64_t gate_key,
    uint8_t *out_mask,
    int64_t *out_inside_count
);

/* Fused zero-FN energy-bound skip + bit-plane key + mask & compact inside-index/key output.
 * Any of out_mask, out_inside_idx, out_inside_keys may be NULL if not needed. */
int tp_route_key_batch_gate_planes(
    const uint64_t *qp,
    const uint64_t *qn,
    int64_t eq,
    const uint64_t *rp_all,
    const uint64_t *rn_all,
    const int64_t *er_all,
    int64_t n_rows,
    int64_t n_words,
    int64_t gate_key,
    uint8_t *out_mask,
    int64_t *out_inside_idx,
    int64_t *out_inside_keys,
    tp_batch_gate_result_t *out
);

/* Fused exact tie-first top-K with dynamic zero-FN energy-bound floor.
 * Outputs sorted descending by key, ascending by row index on ties. */
int tp_route_key_batch_topk_planes(
    const uint64_t *qp,
    const uint64_t *qn,
    int64_t eq,
    const uint64_t *rp_all,
    const uint64_t *rn_all,
    const int64_t *er_all,
    int64_t n_rows,
    int64_t n_words,
    int64_t gate_key,
    int64_t top_k,
    int64_t *out_idx,
    int64_t *out_keys,
    tp_topk_result_t *out
);

/* Fused argmax: bit-plane batch keys + exact incumbent energy skip (preserves first tie). */
int tp_route_key_batch_argmax_planes(
    const uint64_t *qp,
    const uint64_t *qn,
    int64_t eq,
    const uint64_t *rp_all,
    const uint64_t *rn_all,
    const int64_t *er_all,
    int64_t n_rows,
    int64_t n_words,
    tp_argmin_result_t *out
);

/* Pack 77 probe/stats reference: pure-distance argmin on gaia_i2s bytes. */
int tp_pure_dist_argmin_i2s(
    const int8_t *q_trits,
    const uint8_t *rows_i2s,
    int64_t n_rows,
    int64_t dim,
    tp_argmin_result_t *out
);

/* Pack 79 probe/stats reference: pure-distance horizon filter on gaia_i2s bytes. */
int tp_pure_dist_horizon_i2s(
    const int8_t *q_trits,
    const uint8_t *rows_i2s,
    int64_t n_rows,
    int64_t dim,
    int64_t gate_key,
    uint8_t *out_inside_mask,
    int64_t *out_keys_inside,
    tp_horizon_result_t *out
);

#ifdef __cplusplus
}
#endif

#endif /* JUNIORHOME_TRITPACK_PURE_DIST_H */
