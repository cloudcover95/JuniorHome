/* kernel/c11/tritpack_batch_adaptive.c
 * Compile strictly outside repo:
 *   cc -O2 -ffp-contract=off -std=c11 -Wall -Wextra -Werror -shared -fPIC \
 *      -o /tmp/libtritpack_batch_adaptive.so kernel/c11/tritpack_batch_adaptive.c
 */
#include "tritpack_batch_adaptive.h"
#include <stddef.h>

#if defined(__GNUC__) || defined(__clang__)
static inline int64_t tpb_popcnt64(uint64_t x) {
    return (int64_t)__builtin_popcountll(x);
}
#else
static inline int64_t tpb_popcnt64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int64_t)((x * 0x0101010101010101ULL) >> 56);
}
#endif

static inline int tpb_decode_gaia(uint8_t code, int8_t *trit) {
    if (code == 0u) { *trit = 0;  return TPB_OK; }
    if (code == 1u) { *trit = 1;  return TPB_OK; }
    if (code == 2u) { *trit = -1; return TPB_OK; }
    return TPB_ERR_BAD_TRIT;
}

static inline int64_t tpb_cost(int8_t q, int8_t r) {
    if (q == 0) return (r == 0) ? 0 : 18;
    if (r == 0) return 29;
    return (q == r) ? -11 : 69;
}

const char *tpb_kernel_identity(void) {
    return "juniorhome/tritpack_batch_adaptive/c11-l1-optional|slot=None|pin=probe-only|owner=goldend";
}

int tp_route_key_matrix_planes(
    const uint64_t *qp_all,
    const uint64_t *qn_all,
    const int64_t *eq_all,
    int64_t n_queries,
    const uint64_t *rp_all,
    const uint64_t *rn_all,
    const int64_t *er_all,
    int64_t n_rows,
    int64_t n_words,
    int64_t *out_keys
) {
    if (!qp_all || !qn_all || !eq_all || !rp_all || !rn_all || !er_all || !out_keys) {
        return TPB_ERR_BAD_ARG;
    }
    if (n_queries < 0 || n_rows < 0 || n_words <= 0) {
        return TPB_ERR_BAD_ARG;
    }

    for (int64_t q = 0; q < n_queries; ++q) {
        const uint64_t *qp = qp_all + q * n_words;
        const uint64_t *qn = qn_all + q * n_words;
        const int64_t eq = eq_all[q];
        int64_t *row_out = out_keys + q * n_rows;

        if (n_words == 1) {
            /* Fast path for native dim64 (fde92d7 sweet spot: 2 popcounts/row). */
            const uint64_t qp0 = qp[0];
            const uint64_t qn0 = qn[0];
            for (int64_t r = 0; r < n_rows; ++r) {
                uint64_t rp0 = rp_all[r];
                uint64_t rn0 = rn_all[r];
                int64_t a = tpb_popcnt64((qp0 & rp0) | (qn0 & rn0));
                int64_t d = tpb_popcnt64((qp0 & rn0) | (qn0 & rp0));
                row_out[r] = 29 * a - 11 * d - 9 * (eq + er_all[r]);
            }
        } else {
            for (int64_t r = 0; r < n_rows; ++r) {
                const uint64_t *rp = rp_all + r * n_words;
                const uint64_t *rn = rn_all + r * n_words;
                int64_t a = 0;
                int64_t d = 0;
                for (int64_t w = 0; w < n_words; ++w) {
                    a += tpb_popcnt64((qp[w] & rp[w]) | (qn[w] & rn[w]));
                    d += tpb_popcnt64((qp[w] & rn[w]) | (qn[w] & rp[w]));
                }
                row_out[r] = 29 * a - 11 * d - 9 * (eq + er_all[r]);
            }
        }
    }
    return TPB_OK;
}

int tp_pure_dist_topk_batch_i2s(
    const int8_t *queries_trits,
    int64_t n_queries,
    const uint8_t *rows_i2s,
    int64_t n_rows,
    int64_t dim,
    int64_t k_top,
    int64_t *out_indices,
    int64_t *out_keys,
    tpb_batch_stats_t *stats
) {
    if (!queries_trits || !rows_i2s || !out_indices || !out_keys) return TPB_ERR_BAD_ARG;
    if (n_queries <= 0 || n_rows <= 0 || dim <= 0 || k_top <= 0) return TPB_ERR_BAD_ARG;
    if (dim > TPB_MAX_DIM || k_top > TPB_MAX_TOPK || k_top > n_rows) return TPB_ERR_LIMIT;

    const int64_t stride = (dim + 3) >> 2;
    int16_t order_idx[TPB_MAX_DIM];
    int8_t order_q[TPB_MAX_DIM];
    int64_t top_dist[TPB_MAX_TOPK];
    int64_t top_idx[TPB_MAX_TOPK];

    int64_t total_visited = 0;
    int64_t total_abandoned = 0;

    for (int64_t q = 0; q < n_queries; ++q) {
        const int8_t *qvec = queries_trits + q * dim;
        int64_t eq = 0;
        for (int64_t i = 0; i < dim; ++i) {
            int8_t v = qvec[i];
            if (v < -1 || v > 1) return TPB_ERR_BAD_TRIT;
            if (v != 0) {
                order_idx[eq] = (int16_t)i;
                order_q[eq] = v;
                eq++;
            }
        }
        int64_t pos = eq;
        for (int64_t i = 0; i < dim; ++i) {
            if (qvec[i] == 0) {
                order_idx[pos] = (int16_t)i;
                order_q[pos] = 0;
                pos++;
            }
        }

        int64_t filled = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            const uint8_t *row = rows_i2s + r * stride;
            int64_t s = 0;
            int64_t k = 0;
            int early = 0;
            const int64_t cutoff = (filled == k_top) ? top_dist[k_top - 1] : 0;

            for (; k < eq; ++k) {
                int16_t idx = order_idx[k];
                uint8_t code = (uint8_t)((row[idx >> 2] >> ((idx & 3) << 1)) & 3u);
                int8_t rt = 0;
                if (tpb_decode_gaia(code, &rt) != TPB_OK) return TPB_ERR_BAD_TRIT;
                s += tpb_cost(order_q[k], rt);
                total_visited++;
                int64_t rem_qnz = eq - 1 - k;
                if (filled == k_top && (s - 11 * rem_qnz) >= cutoff) {
                    total_abandoned++;
                    early = 1;
                    break;
                }
            }
            if (early) continue;

            for (; k < dim; ++k) {
                int16_t idx = order_idx[k];
                uint8_t code = (uint8_t)((row[idx >> 2] >> ((idx & 3) << 1)) & 3u);
                int8_t rt = 0;
                if (tpb_decode_gaia(code, &rt) != TPB_OK) return TPB_ERR_BAD_TRIT;
                if (rt != 0) s += 18;
                total_visited++;
                if (filled == k_top && s >= cutoff) {
                    total_abandoned++;
                    early = 1;
                    break;
                }
            }
            if (early) continue;

            /* Insert into sorted ascending (dist, idx) buffer; strict < keeps earliest idx on ties. */
            if (filled < k_top || s < top_dist[k_top - 1]) {
                int64_t ins = (filled < k_top) ? filled : (k_top - 1);
                if (filled < k_top) filled++;
                while (ins > 0 && s < top_dist[ins - 1]) {
                    top_dist[ins] = top_dist[ins - 1];
                    top_idx[ins] = top_idx[ins - 1];
                    ins--;
                }
                top_dist[ins] = s;
                top_idx[ins] = r;
            }
        }

        int64_t *oi = out_indices + q * k_top;
        int64_t *ok = out_keys + q * k_top;
        for (int64_t j = 0; j < k_top; ++j) {
            oi[j] = top_idx[j];
            ok[j] = (11 * eq - top_dist[j]) / 2;
        }
    }

    if (stats) {
        stats->total_coords_visited = total_visited;
        stats->total_rows_abandoned = total_abandoned;
        stats->queries_processed = n_queries;
    }
    return TPB_OK;
}
