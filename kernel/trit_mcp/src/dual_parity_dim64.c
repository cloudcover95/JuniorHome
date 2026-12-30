/* SPDX-License-Identifier: MIT -- see dual_parity_dim64.h */
#include "dual_parity_dim64.h"
#include <stddef.h>
#if defined(__aarch64__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define DP_NEON_LE 1
#include <arm_neon.h>
#else
#define DP_NEON_LE 0
#endif
static inline int64_t pop64(uint64_t x) { return (int64_t)__builtin_popcountll(x); }
#if DP_NEON_LE
/* 4 rows dim64: low 4 bytes = agree counts, next 4 = disagree counts.
 * vpaddq_u8 pairwise reduction; byte-simulated exact on x86 (bench). */
static inline uint64_t neon_4row_ad(uint64x2_t qpv, uint64x2_t qnv,
                                    const uint64_t *rp, const uint64_t *rn) {
    uint64x2_t rp0 = vld1q_u64(rp), rp1 = vld1q_u64(rp + 2);
    uint64x2_t rn0 = vld1q_u64(rn), rn1 = vld1q_u64(rn + 2);
    uint8x16_t a0 = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qpv, rp0), vandq_u64(qnv, rn0))));
    uint8x16_t a1 = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qpv, rp1), vandq_u64(qnv, rn1))));
    uint8x16_t d0 = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qpv, rn0), vandq_u64(qnv, rp0))));
    uint8x16_t d1 = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(vandq_u64(qpv, rn1), vandq_u64(qnv, rp1))));
    uint8x16_t ad2 = vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(d0, d1));
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(ad2, ad2)), 0);
}
#endif
int dp_tanimoto_topk_dim64(
    uint64_t qp, uint64_t qn, int64_t eq,
    const uint64_t *rp, const uint64_t *rn, const int64_t *er,
    const int64_t *orig_idx, int64_t start, int64_t end,
    int64_t p_num, int64_t q_den, int64_t dual_parity, int64_t top_k,
    int64_t *out_idx, int64_t *out_num, int64_t *out_den, int8_t *out_pol,
    dp_topk_stats_t *stats) {
    if (!rp || !rn || !er || !orig_idx || !out_idx || !out_num ||
        !out_den || !out_pol || !stats) return -1;
    if (top_k <= 0 || p_num < 0 || q_den <= 0 || start < 0 || end < start)
        return -1;
    int64_t kept = 0, passed = 0, aligned = 0, flipped = 0;
#define EVAL_ROW(ROW_I, A_VAL, D_VAL) do { \
    int64_t _dot = (A_VAL) - (D_VAL); \
    int64_t _u = eq + er[(ROW_I)] - (A_VAL) - (D_VAL); \
    int8_t _pol = (_dot > 0) ? 1 : ((_dot < 0) ? -1 : 0); \
    int64_t _abs = (_dot >= 0) ? _dot : -_dot; \
    int _ok = 0; \
    if (_u > 0) _ok = dual_parity \
        ? (q_den * _abs >= p_num * _u && (_abs > 0 || p_num == 0)) \
        : (_dot > 0 && q_den * _dot >= p_num * _u); \
    if (_ok) { \
        passed++; if (_pol > 0) aligned++; else if (_pol < 0) flipped++; \
        int64_t _oid = orig_idx[(ROW_I)]; \
        int _better = (kept < top_k); \
        if (!_better) { \
            int64_t _lhs = _abs * out_den[top_k - 1]; \
            int64_t _rhs = out_num[top_k - 1] * _u; \
            if (_lhs > _rhs || (_lhs == _rhs && (_pol > out_pol[top_k - 1] || \
                (_pol == out_pol[top_k - 1] && _oid < out_idx[top_k - 1])))) \
                _better = 1; \
        } \
        if (_better) { \
            int64_t _pos = (kept < top_k) ? kept++ : (top_k - 1); \
            while (_pos > 0) { \
                int64_t _lhs = _abs * out_den[_pos - 1]; \
                int64_t _rhs = out_num[_pos - 1] * _u; \
                if (_lhs > _rhs || (_lhs == _rhs && (_pol > out_pol[_pos - 1] || \
                    (_pol == out_pol[_pos - 1] && _oid < out_idx[_pos - 1])))) { \
                    out_num[_pos] = out_num[_pos - 1]; \
                    out_den[_pos] = out_den[_pos - 1]; \
                    out_pol[_pos] = out_pol[_pos - 1]; \
                    out_idx[_pos] = out_idx[_pos - 1]; _pos--; \
                } else break; \
            } \
            out_num[_pos] = _abs; out_den[_pos] = _u; \
            out_pol[_pos] = _pol; out_idx[_pos] = _oid; \
        } \
    } \
} while (0)
    int64_t i = start;
#if DP_NEON_LE
    uint64x2_t qpv = vdupq_n_u64(qp), qnv = vdupq_n_u64(qn);
    for (; i + 4 <= end; i += 4) {
        uint64_t ad = neon_4row_ad(qpv, qnv, rp + i, rn + i);
        for (int lane = 0; lane < 4; ++lane) {
            int64_t a = (int64_t)((ad >> (8 * lane)) & 0xFFu);
            int64_t d = (int64_t)((ad >> (32 + 8 * lane)) & 0xFFu);
            EVAL_ROW(i + lane, a, d);
        }
    }
#endif
    for (; i < end; ++i) {
        int64_t a = pop64((qp & rp[i]) | (qn & rn[i]));
        int64_t d = pop64((qp & rn[i]) | (qn & rp[i]));
        EVAL_ROW(i, a, d);
    }
#undef EVAL_ROW
    stats->kept = kept; stats->passed_gate = passed;
    stats->aligned_hits = aligned; stats->flipped_hits = flipped;
    stats->rows_scanned = end - start;
    return 0;
}
