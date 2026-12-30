/* SPDX-License-Identifier: MIT */
/* kernel/c11/star_trit_kernel.c - STARS pack97 + gemipacker116 SWAR64.
 * star_dot_i2s_gaia: branchless SWAR, 32 trits/word, 2 popcounts
 * (agree/disagree masks), 0 multiplies, 0b11 detected as lo&hi.
 * Padding codes past n in the final byte are ignored (pack97 ABI).
 * Portable C11 only: NEON path from RTF draft NOT shipped (unmeasured
 * on this x86 host, watts_measured=false). Parity exact or -1000000. */
#include "star_trit_kernel.h"
#include <string.h>
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "SWAR64 gaia load requires little-endian (x86_64/ARM64)"
#endif
#define STAR_ERR (-1000000LL)
int64_t star_energy_prune_mask(int64_t eq, const int64_t *energies,
                               int64_t n, int64_t theta, uint8_t *out) {
    if (!energies || !out || n < 0 || eq < 0) return -1;
    int64_t kept = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t m = eq < energies[i] ? eq : energies[i];
        out[i] = (m >= theta) ? 1 : 0;
        kept += out[i];
    }
    return kept;
}
static int pop64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) *
                  0x0101010101010101ULL) >> 56);
#endif
}
/* Split gaia word into pos/neg masks at even bit positions. */
static int split_gaia(uint64_t w, uint64_t valid_mask,
                      uint64_t *pos, uint64_t *neg) {
    uint64_t lo = w & 0x5555555555555555ULL;
    uint64_t hi = (w >> 1) & 0x5555555555555555ULL;
    if ((lo & hi) & valid_mask) return -1; /* code 0b11 */
    *pos = (lo & ~hi) & valid_mask;
    *neg = (hi & ~lo) & valid_mask;
    return 0;
}
static uint64_t load_tail(const uint8_t *p, int64_t bytes) {
    uint64_t w = 0;
    memcpy(&w, p, (size_t)bytes); /* little-endian hosts: x86/ARM64 */
    return w;
}
int64_t star_dot_i2s_gaia(const uint8_t *a, const uint8_t *b, int64_t n) {
    if (!a || !b || n < 0) return STAR_ERR;
    int64_t dot = 0, i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t wa, wb, ap, an, bp, bn;
        memcpy(&wa, a + (i >> 2), 8); memcpy(&wb, b + (i >> 2), 8);
        if (split_gaia(wa, ~0ULL, &ap, &an) ||
            split_gaia(wb, ~0ULL, &bp, &bn)) return STAR_ERR;
        dot += pop64((ap & bp) | (an & bn)) - pop64((ap & bn) | (an & bp));
    }
    if (i < n) {
        int64_t rem = n - i, bytes = (rem + 3) >> 2;
        uint64_t valid = 0, wa, wb, ap, an, bp, bn;
        for (int64_t k = 0; k < rem; k++) valid |= 1ULL << (k << 1);
        wa = load_tail(a + (i >> 2), bytes);
        wb = load_tail(b + (i >> 2), bytes);
        if (split_gaia(wa, valid, &ap, &an) ||
            split_gaia(wb, valid, &bp, &bn)) return STAR_ERR;
        dot += pop64((ap & bp) | (an & bn)) - pop64((ap & bn) | (an & bp));
    }
    return dot;
}
int64_t star_energy_i2s_gaia(const uint8_t *a, int64_t n) {
    if (!a || n < 0) return STAR_ERR;
    int64_t e = 0, i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w, p, q; memcpy(&w, a + (i >> 2), 8);
        if (split_gaia(w, ~0ULL, &p, &q)) return STAR_ERR;
        e += pop64(p | q);
    }
    if (i < n) {
        int64_t rem = n - i, bytes = (rem + 3) >> 2;
        uint64_t valid = 0, p, q;
        for (int64_t k = 0; k < rem; k++) valid |= 1ULL << (k << 1);
        if (split_gaia(load_tail(a + (i >> 2), bytes), valid, &p, &q))
            return STAR_ERR;
        e += pop64(p | q);
    }
    return e;
}
int64_t star_dot_batch_i2s_gaia(const uint8_t *query, const uint8_t *arena,
                                int64_t rows, int64_t stride_bytes,
                                int64_t dim, int64_t *out_dots) {
    if (!query || !arena || !out_dots || rows < 0 || dim < 0 ||
        stride_bytes < ((dim + 3) >> 2)) return STAR_ERR;
    for (int64_t r = 0; r < rows; r++) {
        int64_t d = star_dot_i2s_gaia(query, arena + r * stride_bytes, dim);
        if (d == STAR_ERR) return STAR_ERR;
        out_dots[r] = d;
    }
    return 0;
}
const char *star_kernel_identity(void) {
    return "star_trit_kernel/2 goldend-osai-omega/1 registry28 swar64";
}
