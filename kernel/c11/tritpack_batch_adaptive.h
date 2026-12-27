/* kernel/c11/tritpack_batch_adaptive.h
 * Protocol: goldend-osai-omega/1
 * Additive L1 batched multi-query extension stacking cleanly beside tritpack_pure_dist.{h,c}.
 * Codifies the fde92d7 measured crossover:
 *   - dim <= 64 (1 bitplane word): 2-bitcount matrix scan wins (2.59x vs 1.29x at 384x64)
 *   - dim > 64 / clustered top-k:  pure-distance decode-skip wins (3.72x @ 8.65% coords at 1024x256)
 */
#ifndef JUNIORHOME_TRITPACK_BATCH_ADAPTIVE_H
#define JUNIORHOME_TRITPACK_BATCH_ADAPTIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TPB_OK              0
#define TPB_ERR_BAD_ARG    -1
#define TPB_ERR_BAD_TRIT   -2
#define TPB_ERR_LIMIT      -3
#define TPB_MAX_DIM      1024
#define TPB_MAX_TOPK       64

typedef struct {
    int64_t total_coords_visited;
    int64_t total_rows_abandoned;
    int64_t queries_processed;
} tpb_batch_stats_t;

const char *tpb_kernel_identity(void);

/* Multi-query Pack 76 2-bit_count batch matrix scorer:
 * out_keys[q * n_rows + r] = 29*a - 11*d - 9*(eq[q] + er[r]).
 */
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
);

/* Multi-query Pack 77 exact top-k pure-distance decode-skip on gaia_i2s bytes.
 * Strict tie-keeps-first; abandons row when (s - 11*rem_qnz) >= worst_topk_dist.
 * Outputs shape [n_queries * k_top] for indices and keys.
 */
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
);

#ifdef __cplusplus
}
#endif

#endif /* JUNIORHOME_TRITPACK_BATCH_ADAPTIVE_H */
