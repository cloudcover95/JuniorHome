/* kernel/c11/tritpack_pure_dist.c
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Compile strictly outside repo:
 *   cc -O2 -ffp-contract=off -std=c11 -Wall -Wextra -Werror -shared -fPIC \
 *      -ffile-prefix-map="$(pwd)=." -o /tmp/libtritpack_pure_dist.so kernel/c11/tritpack_pure_dist.c
 */
#include "tritpack_pure_dist.h"
#include <limits.h>
#include <stddef.h>
#include <string.h>

#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define TP_HAVE_NEON_LE 1
#include <arm_neon.h>
#else
#define TP_HAVE_NEON_LE 0
#endif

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

static inline uint32_t tp_compact_even64(uint64_t x) {
    x &= 0x5555555555555555ULL;
    x = (x | (x >> 1)) & 0x3333333333333333ULL;
    x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
    x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
    return (uint32_t)x;
}

static inline int64_t tp_key_upper_bound(int64_t eq, int64_t er) {
    int64_t m = eq < er ? eq : er;
    return 29 * m - 9 * (eq + er);
}

static inline int64_t tp_score_row_words(
    const uint64_t *qp,
    const uint64_t *qn,
    int64_t eq,
    const uint64_t *rp,
    const uint64_t *rn,
    int64_t er,
    int64_t n_words
) {
    int64_t a = 0;
    int64_t d = 0;
    if (n_words == 1) {
        uint64_t qpw = qp[0], qnw = qn[0], rpw = rp[0], rnw = rn[0];
        a = tp_popcnt64((qpw & rpw) | (qnw & rnw));
        d = tp_popcnt64((qpw & rnw) | (qnw & rpw));
        return 29 * a - 11 * d - 9 * (eq + er);
    }
    if (n_words == 4) {
#if TP_HAVE_NEON_LE
        uint64x2_t qp0 = vld1q_u64(qp),     qp1 = vld1q_u64(qp + 2);
        uint64x2_t qn0 = vld1q_u64(qn),     qn1 = vld1q_u64(qn + 2);
        uint64x2_t rp0 = vld1q_u64(rp),     rp1 = vld1q_u64(rp + 2);
        uint64x2_t rn0 = vld1q_u64(rn),     rn1 = vld1q_u64(rn + 2);
        uint8x16_t a0 = vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qp0, rp0), vandq_u64(qn0, rn0)));
        uint8x16_t a1 = vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qp1, rp1), vandq_u64(qn1, rn1)));
        uint8x16_t d0 = vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qp0, rn0), vandq_u64(qn0, rp0)));
        uint8x16_t d1 = vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qp1, rn1), vandq_u64(qn1, rp1)));
        a = (int64_t)vaddlvq_u8(vaddq_u8(vcntq_u8(a0), vcntq_u8(a1)));
        d = (int64_t)vaddlvq_u8(vaddq_u8(vcntq_u8(d0), vcntq_u8(d1)));
#else
        for (int64_t w = 0; w < 4; ++w) {
            uint64_t qpw = qp[w], qnw = qn[w], rpw = rp[w], rnw = rn[w];
            a += tp_popcnt64((qpw & rpw) | (qnw & rnw));
            d += tp_popcnt64((qpw & rnw) | (qnw & rpw));
        }
#endif
        return 29 * a - 11 * d - 9 * (eq + er);
    }

    int64_t w = 0;
#if TP_HAVE_NEON_LE
    for (; w + 2 <= n_words; w += 2) {
        uint64x2_t qpv = vld1q_u64(qp + w);
        uint64x2_t qnv = vld1q_u64(qn + w);
        uint64x2_t rpv = vld1q_u64(rp + w);
        uint64x2_t rnv = vld1q_u64(rn + w);
        uint8x16_t av = vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qpv, rpv), vandq_u64(qnv, rnv)));
        uint8x16_t dv = vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qpv, rnv), vandq_u64(qnv, rpv)));
        a += (int64_t)vaddlvq_u8(vcntq_u8(av));
        d += (int64_t)vaddlvq_u8(vcntq_u8(dv));
    }
#endif
    for (; w < n_words; ++w) {
        uint64_t qpw = qp[w], qnw = qn[w], rpw = rp[w], rnw = rn[w];
        a += tp_popcnt64((qpw & rpw) | (qnw & rnw));
        d += tp_popcnt64((qpw & rnw) | (qnw & rpw));
    }
    return 29 * a - 11 * d - 9 * (eq + er);
}

static inline int tp_decode_gaia_code(uint8_t code, int8_t *out_trit) {
    if (code == 0u) { *out_trit = 0;  return TP_OK; }
    if (code == 1u) { *out_trit = 1;  return TP_OK; }
    if (code == 2u) { *out_trit = -1; return TP_OK; }
    return TP_ERR_BAD_TRIT;
}

static inline int64_t tp_coord_cost(int8_t q, int8_t r) {
    if (q == 0) return (r == 0) ? 0 : 18;
    if (r == 0) return 29;
    return (q == r) ? -11 : 69;
}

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

int tp_gaia_i2s_to_planes(
    const uint8_t *rows_i2s,
    int64_t n_rows,
    int64_t dim,
    uint64_t *out_rp_all,
    uint64_t *out_rn_all,
    int64_t *out_er_all
) {
    if (!rows_i2s || !out_rp_all || !out_rn_all || !out_er_all) return TP_ERR_BAD_ARG;
    if (n_rows < 0 || dim <= 0) return TP_ERR_BAD_ARG;

    const int64_t stride = (dim + 3) >> 2;
    const int64_t n_words = (dim + 63) >> 6;
    const int64_t full_words = dim >> 6;
    const int64_t tail_start = full_words << 6;
    const int64_t rem_trits = dim & 3;

    for (int64_t r = 0; r < n_rows; ++r) {
        const uint8_t *row = rows_i2s + r * stride;
        uint64_t *rp = out_rp_all + r * n_words;
        uint64_t *rn = out_rn_all + r * n_words;
        int64_t er = 0;

        if (rem_trits != 0 && ((row[stride - 1] >> (rem_trits << 1)) != 0u)) {
            return TP_ERR_BAD_TRIT;
        }

        for (int64_t w = 0; w < full_words; ++w) {
            uint64_t lo = 0, hi = 0;
            memcpy(&lo, row + (w << 4), sizeof(lo));
            memcpy(&hi, row + (w << 4) + 8, sizeof(hi));
            if (((lo & (lo >> 1) & 0x5555555555555555ULL) != 0ULL) ||
                ((hi & (hi >> 1) & 0x5555555555555555ULL) != 0ULL)) {
                return TP_ERR_BAD_TRIT;
            }
            uint64_t pw = (uint64_t)tp_compact_even64(lo) | ((uint64_t)tp_compact_even64(hi) << 32);
            uint64_t nw = (uint64_t)tp_compact_even64(lo >> 1) | ((uint64_t)tp_compact_even64(hi >> 1) << 32);
            rp[w] = pw;
            rn[w] = nw;
            er += tp_popcnt64(pw | nw);
        }

        if (tail_start < dim) {
            uint64_t pw = 0, nw = 0;
            for (int64_t i = tail_start; i < dim; ++i) {
                uint8_t code = (uint8_t)((row[i >> 2] >> ((i & 3) << 1)) & 3u);
                int8_t t = 0;
                if (tp_decode_gaia_code(code, &t) != TP_OK) return TP_ERR_BAD_TRIT;
                uint64_t bit = 1ULL << (i - tail_start);
                if (t > 0) { pw |= bit; er++; }
                else if (t < 0) { nw |= bit; er++; }
            }
            rp[full_words] = pw;
            rn[full_words] = nw;
        }
        out_er_all[r] = er;
    }
    return TP_OK;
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

    if (n_words == 1) {
        const uint64_t qpw = qp[0], qnw = qn[0];
        int64_t i = 0;
#if TP_HAVE_NEON_LE
        /* 2-row NEON pairing for dim64: 128 trits per vcntq_u8 pass. */
        const uint64x2_t qpv = vdupq_n_u64(qpw);
        const uint64x2_t qnv = vdupq_n_u64(qnw);
        for (; i + 2 <= n_rows; i += 2) {
            uint64x2_t rpv = vld1q_u64(rp_all + i);
            uint64x2_t rnv = vld1q_u64(rn_all + i);
            uint8x16_t ac = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qpv, rpv), vandq_u64(qnv, rnv))));
            uint8x16_t dc = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qpv, rnv), vandq_u64(qnv, rpv))));
            int64_t a0 = (int64_t)vaddlv_u8(vget_low_u8(ac));
            int64_t a1 = (int64_t)vaddlv_u8(vget_high_u8(ac));
            int64_t d0 = (int64_t)vaddlv_u8(vget_low_u8(dc));
            int64_t d1 = (int64_t)vaddlv_u8(vget_high_u8(dc));
            out_keys[i]     = 29 * a0 - 11 * d0 - 9 * (eq + er_all[i]);
            out_keys[i + 1] = 29 * a1 - 11 * d1 - 9 * (eq + er_all[i + 1]);
        }
#endif
        for (; i < n_rows; ++i) {
            uint64_t rpw = rp_all[i], rnw = rn_all[i];
            int64_t a = tp_popcnt64((qpw & rpw) | (qnw & rnw));
            int64_t d = tp_popcnt64((qpw & rnw) | (qnw & rpw));
            out_keys[i] = 29 * a - 11 * d - 9 * (eq + er_all[i]);
        }
        return TP_OK;
    }

    for (int64_t i = 0; i < n_rows; ++i) {
        out_keys[i] = tp_score_row_words(
            qp, qn, eq,
            rp_all + i * n_words,
            rn_all + i * n_words,
            er_all[i], n_words
        );
    }
    return TP_OK;
}

int tp_horizon_mask_from_keys(
    const int64_t *keys,
    int64_t n_rows,
    int64_t gate_key,
    uint8_t *out_mask,
    int64_t *out_inside_count
) {
    if (!keys || !out_mask || n_rows < 0) return TP_ERR_BAD_ARG;
    int64_t inside = 0;
    for (int64_t i = 0; i < n_rows; ++i) {
        uint8_t ok = (keys[i] >= gate_key) ? 1u : 0u;
        out_mask[i] = ok;
        inside += (int64_t)ok;
    }
    if (out_inside_count) *out_inside_count = inside;
    return TP_OK;
}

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
) {
    if (!qp || !qn || !rp_all || !rn_all || !er_all || !out) return TP_ERR_BAD_ARG;
    if (n_rows < 0 || n_words <= 0) return TP_ERR_BAD_ARG;

    int64_t inside = 0;
    int64_t pruned = 0;
    int64_t best_idx = -1;
    int64_t best_key = LLONG_MIN;

    for (int64_t i = 0; i < n_rows; ++i) {
        int64_t er = er_all[i];
        if (tp_key_upper_bound(eq, er) < gate_key) {
            pruned++;
            if (out_mask) out_mask[i] = 0u;
            continue;
        }
        int64_t key = tp_score_row_words(
            qp, qn, eq,
            rp_all + i * n_words,
            rn_all + i * n_words,
            er, n_words
        );
        if (key >= gate_key) {
            if (out_mask) out_mask[i] = 1u;
            if (out_inside_idx) out_inside_idx[inside] = i;
            if (out_inside_keys) out_inside_keys[inside] = key;
            inside++;
            if (best_idx < 0 || key > best_key) {
                best_key = key;
                best_idx = i;
            }
        } else {
            if (out_mask) out_mask[i] = 0u;
        }
    }

    out->inside_count = inside;
    out->escaped_count = n_rows - inside;
    out->energy_pruned = pruned;
    out->best_idx = best_idx;
    out->best_key = best_key;
    out->eq = eq;
    return TP_OK;
}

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
) {
    if (!qp || !qn || !rp_all || !rn_all || !er_all || !out_idx || !out_keys || !out) {
        return TP_ERR_BAD_ARG;
    }
    if (n_rows < 0 || n_words <= 0 || top_k <= 0) return TP_ERR_BAD_ARG;

    int64_t kept = 0;
    int64_t passed = 0;
    int64_t pruned = 0;
    int64_t eff_floor = gate_key;

    for (int64_t i = 0; i < n_rows; ++i) {
        int64_t er = er_all[i];
        /* Exact zero-FN bound: once top-K is full, row i > existing idx must score >= out_keys[top_k-1] + 1. */
        if (tp_key_upper_bound(eq, er) < eff_floor) {
            pruned++;
            continue;
        }
        int64_t key = tp_score_row_words(
            qp, qn, eq,
            rp_all + i * n_words,
            rn_all + i * n_words,
            er, n_words
        );
        if (key < gate_key) continue;
        passed++;
        if (kept < top_k) {
            int64_t pos = kept;
            while (pos > 0 && key > out_keys[pos - 1]) {
                out_keys[pos] = out_keys[pos - 1];
                out_idx[pos] = out_idx[pos - 1];
                pos--;
            }
            out_keys[pos] = key;
            out_idx[pos] = i;
            kept++;
            if (kept == top_k) {
                eff_floor = out_keys[top_k - 1] + 1;
            }
        } else if (key > out_keys[top_k - 1]) {
            int64_t pos = top_k - 1;
            while (pos > 0 && key > out_keys[pos - 1]) {
                out_keys[pos] = out_keys[pos - 1];
                out_idx[pos] = out_idx[pos - 1];
                pos--;
            }
            out_keys[pos] = key;
            out_idx[pos] = i;
            eff_floor = out_keys[top_k - 1] + 1;
        }
    }

    out->kept_count = kept;
    out->passed_gate_count = passed;
    out->energy_pruned = pruned;
    out->eq = eq;
    return TP_OK;
}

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
) {
    if (!qp || !qn || !rp_all || !rn_all || !er_all || !out) return TP_ERR_BAD_ARG;
    if (n_rows <= 0 || n_words <= 0) return TP_ERR_BAD_ARG;

    int64_t best_idx = -1;
    int64_t best_key = LLONG_MIN;
    int64_t pruned = 0;

    for (int64_t i = 0; i < n_rows; ++i) {
        int64_t er = er_all[i];
        if (best_idx >= 0 && tp_key_upper_bound(eq, er) <= best_key) {
            pruned++;
            continue;
        }
        int64_t key = tp_score_row_words(
            qp, qn, eq,
            rp_all + i * n_words,
            rn_all + i * n_words,
            er, n_words
        );
        if (best_idx < 0 || key > best_key) {
            best_key = key;
            best_idx = i;
        }
    }

    out->best_idx = best_idx;
    out->best_key = best_key;
    out->best_dist = 11 * eq - 2 * best_key;
    out->coords_visited = (n_rows - pruned) * (n_words * 64);
    out->rows_abandoned = pruned;
    out->eq = eq;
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
