/* SPDX-License-Identifier: MIT */
/* kernel/c11/tritpack_pure_dist.c
 * Compile outside repo:
 *   cc -O2 -ffp-contract=off -std=c11 -Wall -Wextra -Werror -shared -fPIC \
 *      -o /tmp/libtritpack_pure_dist.so kernel/c11/tritpack_pure_dist.c
 * Source: Gemini roadmap prototype (2026-12-27), reviewed by Phoenix
 * before first run; see bench/GEMINI_ROADMAP_PACK87_REVIEW.md.
 * Review notes: early-abandon bounds verified exact (phase1
 * S-11*rem_qnz, phase2 monotonic >=0 costs, tie keeps first);
 * horizon abandon is strict > D_h so boundary rows stay inside;
 * dim<=1024 keeps order_idx int16 and D within int64 trivially.
 */
#include "tritpack_pure_dist.h"
#include <limits.h>
#include <stddef.h>

#if defined(__GNUC__) || defined(__clang__)
static inline int64_t tp_popcnt64(uint64_t x) {
    return (int64_t)__builtin_popcountll(x);
}
#else
static inline int64_t tp_popcnt64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int64_t)((x * 0x0101010101010101ULL) >> 56);
}
#endif

/* Gaia internal I2_S decode: 00->0, 01->+1, 10->-1, 11->INVALID */
static inline int tp_decode_gaia_code(uint8_t code, int8_t *out_trit) {
    if (code == 0u) { *out_trit = 0;  return TP_OK; }
    if (code == 1u) { *out_trit = 1;  return TP_OK; }
    if (code == 2u) { *out_trit = -1; return TP_OK; }
    return TP_ERR_BAD_TRIT;
}

/* Pack 77 exact cost table C[q][r]:
 *   agree(nz) = -11, (0,0) = 0, (0,nz) = 18, (nz,0) = 29, disagree(nz) = 69
 */
static inline int64_t tp_coord_cost(int8_t q, int8_t r) {
    if (q == 0) return (r == 0) ? 0 : 18;
    if (r == 0) return 29;
    return (q == r) ? -11 : 69;
}

/* Build query-nonzero-first coordinate ordering and validate trits in {-1,0,1}. */
static int tp_build_qnz_order(
    const int8_t *q_trits,
    int64_t dim,
    int16_t *order_idx,
    int8_t *order_q,
    int64_t *out_eq
) {
    if (!q_trits || dim <= 0) return TP_ERR_BAD_ARG;
    if (dim > TP_MAX_DIM) return TP_ERR_DIM_LIMIT;

    int64_t nz = 0;
    for (int64_t i = 0; i < dim; ++i) {
        int8_t q = q_trits[i];
        if (q < -1 || q > 1) return TP_ERR_BAD_TRIT;
        if (q != 0) {
            order_idx[nz] = (int16_t)i;
            order_q[nz] = q;
            nz++;
        }
    }
    int64_t pos = nz;
    for (int64_t i = 0; i < dim; ++i) {
        if (q_trits[i] == 0) {
            order_idx[pos] = (int16_t)i;
            order_q[pos] = 0;
            pos++;
        }
    }
    *out_eq = nz;
    return TP_OK;
}

const char *tp_kernel_identity(void) {
    return "juniorhome/tritpack_pure_dist/c11-l1-optional|slot=None|pin=probe-only|owner=goldend";
}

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
) {
    if (!qp || !qn || !rp_all || !rn_all || !er_all || !out_keys) return TP_ERR_BAD_ARG;
    if (n_rows < 0 || n_words <= 0) return TP_ERR_BAD_ARG;

    for (int64_t i = 0; i < n_rows; ++i) {
        const uint64_t *rp = rp_all + i * n_words;
        const uint64_t *rn = rn_all + i * n_words;
        int64_t a = 0;
        int64_t d = 0;
        for (int64_t w = 0; w < n_words; ++w) {
            uint64_t qpw = qp[w], qnw = qn[w];
            uint64_t rpw = rp[w], rnw = rn[w];
            /* Disjoint agree/disagree masks -> 2 popcounts per 64 trits. */
            a += tp_popcnt64((qpw & rpw) | (qnw & rnw));
            d += tp_popcnt64((qpw & rnw) | (qnw & rpw));
        }
        out_keys[i] = 29 * a - 11 * d - 9 * (eq + er_all[i]);
    }
    return TP_OK;
}

int tp_pure_dist_argmin_i2s(
    const int8_t *q_trits,
    const uint8_t *rows_i2s,
    int64_t n_rows,
    int64_t dim,
    tp_argmin_result_t *out
) {
    if (!rows_i2s || !out || n_rows <= 0) return TP_ERR_BAD_ARG;

    int16_t order_idx[TP_MAX_DIM];
    int8_t order_q[TP_MAX_DIM];
    int64_t eq = 0;
    int rc = tp_build_qnz_order(q_trits, dim, order_idx, order_q, &eq);
    if (rc != TP_OK) return rc;

    const int64_t stride = (dim + 3) >> 2;
    int64_t best_idx = -1;
    int64_t best_dist = LLONG_MAX;
    int64_t visited = 0;
    int64_t abandoned = 0;

    for (int64_t r = 0; r < n_rows; ++r) {
        const uint8_t *row = rows_i2s + r * stride;
        int64_t s = 0;
        int64_t k = 0;
        int early = 0;

        /* Phase 1: query-nonzero coordinates (rem_qnz decreases from eq-1 to 0). */
        for (; k < eq; ++k) {
            int16_t idx = order_idx[k];
            uint8_t code = (uint8_t)((row[idx >> 2] >> ((idx & 3) << 1)) & 3u);
            int8_t rt = 0;
            if (tp_decode_gaia_code(code, &rt) != TP_OK) return TP_ERR_BAD_TRIT;
            s += tp_coord_cost(order_q[k], rt);
            visited++;
            int64_t rem_qnz = eq - 1 - k;
            if (best_idx >= 0 && (s - 11 * rem_qnz) >= best_dist) {
                abandoned++;
                early = 1;
                break;
            }
        }
        if (early) continue;

        /* Phase 2: query-zero coordinates (cost is 0 or +18; monotonic non-decreasing). */
        for (; k < dim; ++k) {
            int16_t idx = order_idx[k];
            uint8_t code = (uint8_t)((row[idx >> 2] >> ((idx & 3) << 1)) & 3u);
            int8_t rt = 0;
            if (tp_decode_gaia_code(code, &rt) != TP_OK) return TP_ERR_BAD_TRIT;
            if (rt != 0) s += 18;
            visited++;
            if (best_idx >= 0 && s >= best_dist) {
                abandoned++;
                early = 1;
                break;
            }
        }
        if (!early && s < best_dist) {
            best_dist = s;
            best_idx = r;
        }
    }

    out->best_idx = best_idx;
    out->best_dist = best_dist;
    out->best_key = (11 * eq - best_dist) / 2;
    out->coords_visited = visited;
    out->rows_abandoned = abandoned;
    out->eq = eq;
    return TP_OK;
}

int tp_pure_dist_horizon_i2s(
    const int8_t *q_trits,
    const uint8_t *rows_i2s,
    int64_t n_rows,
    int64_t dim,
    int64_t gate_key,
    uint8_t *out_inside_mask,
    int64_t *out_keys_inside,
    tp_horizon_result_t *out
) {
    if (!rows_i2s || !out || n_rows <= 0) return TP_ERR_BAD_ARG;

    int16_t order_idx[TP_MAX_DIM];
    int8_t order_q[TP_MAX_DIM];
    int64_t eq = 0;
    int rc = tp_build_qnz_order(q_trits, dim, order_idx, order_q, &eq);
    if (rc != TP_OK) return rc;

    const int64_t stride = (dim + 3) >> 2;
    const int64_t d_h = 11 * eq - 2 * gate_key;
    int64_t inside = 0;
    int64_t escaped = 0;
    int64_t visited = 0;

    for (int64_t r = 0; r < n_rows; ++r) {
        const uint8_t *row = rows_i2s + r * stride;
        int64_t s = 0;
        int64_t k = 0;
        int out_of_horizon = 0;

        for (; k < eq; ++k) {
            int16_t idx = order_idx[k];
            uint8_t code = (uint8_t)((row[idx >> 2] >> ((idx & 3) << 1)) & 3u);
            int8_t rt = 0;
            if (tp_decode_gaia_code(code, &rt) != TP_OK) return TP_ERR_BAD_TRIT;
            s += tp_coord_cost(order_q[k], rt);
            visited++;
            int64_t rem_qnz = eq - 1 - k;
            if ((s - 11 * rem_qnz) > d_h) {
                out_of_horizon = 1;
                break;
            }
        }
        if (!out_of_horizon) {
            for (; k < dim; ++k) {
                int16_t idx = order_idx[k];
                uint8_t code = (uint8_t)((row[idx >> 2] >> ((idx & 3) << 1)) & 3u);
                int8_t rt = 0;
                if (tp_decode_gaia_code(code, &rt) != TP_OK) return TP_ERR_BAD_TRIT;
                if (rt != 0) s += 18;
                visited++;
                if (s > d_h) {
                    out_of_horizon = 1;
                    break;
                }
            }
        }
        if (out_of_horizon) {
            escaped++;
            if (out_inside_mask) out_inside_mask[r] = 0u;
            if (out_keys_inside) out_keys_inside[r] = LLONG_MIN;
        } else {
            inside++;
            if (out_inside_mask) out_inside_mask[r] = 1u;
            if (out_keys_inside) out_keys_inside[r] = (11 * eq - s) / 2;
        }
    }

    out->inside_count = inside;
    out->escaped_count = escaped;
    out->coords_visited = visited;
    out->horizon_d = d_h;
    out->eq = eq;
    return TP_OK;
}
