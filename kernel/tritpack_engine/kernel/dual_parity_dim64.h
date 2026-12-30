/* SPDX-License-Identifier: MIT
 * Dual-parity Tanimoto top-k, dim64 (dual_parity116, engine v1.3).
 * J = dot/U, dot=a-d, U=eq+er-a-d. dual_parity=1: q*|dot|>=p*U
 * (captures +r and -r, polarity out); 0: signed dot>0 && q*dot>=p*U.
 * Order: |J| desc (exact cross-multiply), polarity desc, orig_idx asc.
 * Caller supplies energy-bucket window [start,end) (zero-FN for tau>0:
 * er in [ceil(p*eq/q), floor(q*eq/p)]); full range is always correct.
 * Legacy key/gate-320 remains canonical; this is a parallel lane.
 * NEON 4-row path on aarch64-LE (byte-simulated exact x86, M4 wall
 * time NOT yet measured); scalar popcount path elsewhere. No .so. */
#ifndef DUAL_PARITY_DIM64_H
#define DUAL_PARITY_DIM64_H
#include <stdint.h>
typedef struct {
    int64_t kept, passed_gate, aligned_hits, flipped_hits, rows_scanned;
} dp_topk_stats_t;
int dp_tanimoto_topk_dim64(
    uint64_t qp, uint64_t qn, int64_t eq,
    const uint64_t *rp, const uint64_t *rn, const int64_t *er,
    const int64_t *orig_idx, int64_t start, int64_t end,
    int64_t p_num, int64_t q_den, int64_t dual_parity, int64_t top_k,
    int64_t *out_idx, int64_t *out_num, int64_t *out_den, int8_t *out_pol,
    dp_topk_stats_t *stats);
#endif
