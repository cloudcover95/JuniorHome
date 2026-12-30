/* SPDX-License-Identifier: MIT */
/* kernel/c11/tritpack_pure_dist.h
 * Protocol: goldend-osai-omega/1
 * Optional L1 C11 accelerator for Packs 76/77/79 trit-pack scoring & pure-distance scan.
 * Reference remains Python L0; L3 C kernel ownership stays with goldend.
 * Source: Gemini roadmap prototype (2026-12-27), reviewed by Phoenix
 * before first run; see bench/GEMINI_ROADMAP_PACK87_REVIEW.md.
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

const char *tp_kernel_identity(void);

/* Pack 76: 2-bit_count exact key = 29*a - 11*d - 9*(eq + er) over 64-trit bitplane words. */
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

/* Pack 77: Query-nonzero-first pure-distance argmin directly on gaia_i2s packed bytes.
 * Rejects invalid 0b11 trit codes with TP_ERR_BAD_TRIT (never silently repaired).
 * Ties strictly keep first index (strict < update; abandon on S - 11*rem_qnz >= best_D).
 */
int tp_pure_dist_argmin_i2s(
    const int8_t *q_trits,
    const uint8_t *rows_i2s,
    int64_t n_rows,
    int64_t dim,
    tp_argmin_result_t *out
);

/* Pack 79: Exact event-horizon filter D(q,r) <= D_h = 11*eq - 2*gate_key on gaia_i2s bytes.
 * Writes 1 (inside) or 0 (escaped) into out_inside_mask (optional if NULL).
 */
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
