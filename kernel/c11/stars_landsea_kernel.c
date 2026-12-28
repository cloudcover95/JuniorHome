/* kernel/c11/stars_landsea_kernel.c
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Portable C11 + ARM64 NEON fast-path ternary kernel for JuniorLand & JuniorSea.
 * Zero dynamic allocation, zero floating-point ops in hot path, zero SVD.
 */
#include "stars_landsea_kernel.h"

#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define STARS_HAS_NEON 1
#else
#define STARS_HAS_NEON 0
#endif

static inline uint32_t popcnt8(uint8_t x) {
    return (uint32_t)__builtin_popcount((unsigned int)x);
}

static inline uint32_t popcnt64(uint64_t x) {
    return (uint32_t)__builtin_popcountll((unsigned long long)x);
}

static inline uint8_t tail_byte_mask(size_t n_trits) {
    size_t rem = n_trits & 3u;
    return rem == 0u ? 0xFFu : (uint8_t)((1u << (2u * rem)) - 1u);
}

const char *stars_kernel_identity(void) {
#if STARS_HAS_NEON
    return "JuniorLandSea|no-slot|media|pin:probe-only|goldend-osai-omega/1|rate0.05|simd:neon";
#else
    return "JuniorLandSea|no-slot|media|pin:probe-only|goldend-osai-omega/1|rate0.05|simd:swar64";
#endif
}

uint16_t stars_i2s_energy_gaia(const uint8_t *vec, size_t n_trits) {
    if (!vec || n_trits == 0u) return 0u;
    size_t n_bytes = (n_trits + 3u) >> 2u;
    size_t full_bytes = n_trits >> 2u;
    uint32_t energy = 0u;
    size_t i = 0u;

#if STARS_HAS_NEON
    const uint8x16_t mask55 = vdupq_n_u8(0x55u);
    for (; i + 16u <= full_bytes; i += 16u) {
        uint8x16_t v = vld1q_u8(vec + i);
        uint8x16_t act = vorrq_u8(vandq_u8(v, mask55), vandq_u8(vshrq_n_u8(v, 1), mask55));
        energy += (uint32_t)vaddlvq_u8(vcntq_u8(act));
    }
#endif
    for (; i + 8u <= full_bytes; i += 8u) {
        uint64_t w;
        memcpy(&w, vec + i, 8u);
        uint64_t act = (w & 0x5555555555555555ULL) | ((w >> 1) & 0x5555555555555555ULL);
        energy += popcnt64(act);
    }
    for (; i < full_bytes; ++i) {
        uint8_t b = vec[i];
        energy += popcnt8((uint8_t)((b & 0x55u) | ((b >> 1) & 0x55u)));
    }
    if (n_bytes > full_bytes) {
        uint8_t b = (uint8_t)(vec[full_bytes] & tail_byte_mask(n_trits));
        energy += popcnt8((uint8_t)((b & 0x55u) | ((b >> 1) & 0x55u)));
    }
    return (uint16_t)energy;
}

int32_t stars_i2s_dot_gaia(const uint8_t *a, const uint8_t *b, size_t n_trits) {
    if (!a || !b || n_trits == 0u) return 0;
    size_t n_bytes = (n_trits + 3u) >> 2u;
    size_t full_bytes = n_trits >> 2u;
    int32_t pos_sum = 0;
    int32_t neg_sum = 0;
    size_t i = 0u;

#if STARS_HAS_NEON
    const uint8x16_t mask55 = vdupq_n_u8(0x55u);
    for (; i + 16u <= full_bytes; i += 16u) {
        uint8x16_t va = vld1q_u8(a + i);
        uint8x16_t vb = vld1q_u8(b + i);
        uint8x16_t pa = vandq_u8(va, mask55);
        uint8x16_t ma = vandq_u8(vshrq_n_u8(va, 1), mask55);
        uint8x16_t pb = vandq_u8(vb, mask55);
        uint8x16_t mb = vandq_u8(vshrq_n_u8(vb, 1), mask55);
        uint8x16_t pos = vorrq_u8(vandq_u8(pa, pb), vandq_u8(ma, mb));
        uint8x16_t neg = vorrq_u8(vandq_u8(pa, mb), vandq_u8(ma, pb));
        pos_sum += (int32_t)vaddlvq_u8(vcntq_u8(pos));
        neg_sum += (int32_t)vaddlvq_u8(vcntq_u8(neg));
    }
#endif
    for (; i + 8u <= full_bytes; i += 8u) {
        uint64_t wa, wb;
        memcpy(&wa, a + i, 8u);
        memcpy(&wb, b + i, 8u);
        uint64_t pa = wa & 0x5555555555555555ULL;
        uint64_t ma = (wa >> 1) & 0x5555555555555555ULL;
        uint64_t pb = wb & 0x5555555555555555ULL;
        uint64_t mb = (wb >> 1) & 0x5555555555555555ULL;
        pos_sum += (int32_t)popcnt64((pa & pb) | (ma & mb));
        neg_sum += (int32_t)popcnt64((pa & mb) | (ma & pb));
    }
    for (; i < full_bytes; ++i) {
        uint8_t ba = a[i], bb = b[i];
        uint8_t pa = ba & 0x55u, ma = (uint8_t)((ba >> 1) & 0x55u);
        uint8_t pb = bb & 0x55u, mb = (uint8_t)((bb >> 1) & 0x55u);
        pos_sum += (int32_t)popcnt8((uint8_t)((pa & pb) | (ma & mb)));
        neg_sum += (int32_t)popcnt8((uint8_t)((pa & mb) | (ma & pb)));
    }
    if (n_bytes > full_bytes) {
        uint8_t tmask = tail_byte_mask(n_trits);
        uint8_t ba = (uint8_t)(a[full_bytes] & tmask);
        uint8_t bb = (uint8_t)(b[full_bytes] & tmask);
        uint8_t pa = ba & 0x55u, ma = (uint8_t)((ba >> 1) & 0x55u);
        uint8_t pb = bb & 0x55u, mb = (uint8_t)((bb >> 1) & 0x55u);
        pos_sum += (int32_t)popcnt8((uint8_t)((pa & pb) | (ma & mb)));
        neg_sum += (int32_t)popcnt8((uint8_t)((pa & mb) | (ma & pb)));
    }
    return pos_sum - neg_sum;
}

uint32_t stars_i2s_ham_pq_gaia(const uint8_t *a, const uint8_t *b, size_t n_trits) {
    if (!a || !b || n_trits == 0u) return 0u;
    size_t n_bytes = (n_trits + 3u) >> 2u;
    size_t full_bytes = n_trits >> 2u;
    uint32_t dist = 0u;
    size_t i = 0u;

#if STARS_HAS_NEON
    for (; i + 16u <= full_bytes; i += 16u) {
        uint8x16_t x = veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
        dist += (uint32_t)vaddlvq_u8(vcntq_u8(x));
    }
#endif
    for (; i + 8u <= full_bytes; i += 8u) {
        uint64_t wa, wb;
        memcpy(&wa, a + i, 8u);
        memcpy(&wb, b + i, 8u);
        dist += popcnt64(wa ^ wb);
    }
    for (; i < full_bytes; ++i) {
        dist += popcnt8((uint8_t)(a[i] ^ b[i]));
    }
    if (n_bytes > full_bytes) {
        uint8_t tmask = tail_byte_mask(n_trits);
        dist += popcnt8((uint8_t)((a[full_bytes] ^ b[full_bytes]) & tmask));
    }
    return dist;
}

int stars_batch_energy_bound_topk(
    const uint8_t *query_i2s,
    uint16_t query_energy,
    const uint8_t *arena_i2s,
    const uint16_t *row_energies,
    size_t n_rows,
    size_t n_trits,
    int32_t min_dot,
    size_t top_k,
    int32_t *out_indices,
    int32_t *out_scores,
    size_t *out_hits,
    size_t *out_evaluated,
    size_t *out_pruned
) {
    if (!query_i2s || !arena_i2s || !row_energies || !out_hits || !out_evaluated || !out_pruned) {
        return -1;
    }
    if (top_k > 0u && (!out_indices || !out_scores)) {
        return -1;
    }
    size_t row_bytes = (n_trits + 3u) >> 2u;
    size_t evaluated = 0u;
    size_t pruned = 0u;
    size_t count = 0u;

    for (size_t r = 0u; r < n_rows; ++r) {
        uint16_t er = row_energies[r];
        uint16_t ub = query_energy < er ? query_energy : er;
        if ((int32_t)ub < min_dot) {
            pruned++;
            continue;
        }
        evaluated++;
        int32_t score = stars_i2s_dot_gaia(query_i2s, arena_i2s + r * row_bytes, n_trits);
        if (score < min_dot) {
            continue;
        }
        if (top_k == 0u) {
            continue;
        }
        /* Insert in descending score order (tie-break: lower row index first). */
        size_t pos = count;
        if (count < top_k) {
            count++;
        } else {
            int32_t last_score = out_scores[top_k - 1u];
            int32_t last_idx = out_indices[top_k - 1u];
            if (score < last_score || (score == last_score && (int32_t)r > last_idx)) {
                continue;
            }
            pos = top_k - 1u;
        }
        while (pos > 0u) {
            int32_t ps = out_scores[pos - 1u];
            int32_t pi = out_indices[pos - 1u];
            if (score > ps || (score == ps && (int32_t)r < pi)) {
                out_scores[pos] = ps;
                out_indices[pos] = pi;
                pos--;
            } else {
                break;
            }
        }
        out_scores[pos] = score;
        out_indices[pos] = (int32_t)r;
    }

    *out_hits = count;
    *out_evaluated = evaluated;
    *out_pruned = pruned;
    return 0;
}

int32_t stars_base243_pack(const int8_t *trits, size_t n_trits, uint8_t *out_buf, size_t out_cap) {
    if (!trits || !out_buf) return -1;
    size_t needed = (n_trits + 4u) / 5u;
    if (out_cap < needed) return -1;
    size_t out_i = 0u;
    for (size_t i = 0u; i < n_trits; i += 5u) {
        uint32_t acc = 0u;
        uint32_t mul = 1u;
        for (size_t j = 0u; j < 5u && (i + j) < n_trits; ++j) {
            int8_t t = trits[i + j];
            if (t < -1 || t > 1) return -1;
            /* Live Phase 1 base243 digits: 0 -> 0, +1 -> 1, -1 -> 2. */
            uint32_t digit = (t == 0) ? 0u : ((t > 0) ? 1u : 2u);
            acc += digit * mul;
            mul *= 3u;
        }
        out_buf[out_i++] = (uint8_t)acc;
    }
    return (int32_t)out_i;
}

int32_t stars_base243_unpack(const uint8_t *buf, size_t buf_len, size_t n_trits, int8_t *out_trits) {
    if (!buf || !out_trits) return -1;
    size_t needed = (n_trits + 4u) / 5u;
    if (buf_len < needed) return -1;
    size_t out_i = 0u;
    for (size_t idx = 0u; idx < needed; ++idx) {
        uint8_t b = buf[idx];
        if (b >= 243u) return -1;
        uint32_t rem = b;
        for (size_t j = 0u; j < 5u && out_i < n_trits; ++j) {
            uint32_t digit = rem % 3u;
            out_trits[out_i++] = (digit == 0u) ? (int8_t)0 : ((digit == 1u) ? (int8_t)1 : (int8_t)-1);
            rem /= 3u;
        }
    }
    return (int32_t)out_i;
}

int32_t stars_bitcos_pack(
    const int8_t *trits,
    size_t n_trits,
    uint8_t *pres_out,
    size_t pres_cap,
    uint8_t *signs_out,
    size_t signs_cap
) {
    if (!trits || !pres_out || !signs_out) return -1;
    size_t pres_bytes = (n_trits + 7u) >> 3u;
    if (pres_cap < pres_bytes || signs_cap < pres_bytes) return -1;
    memset(pres_out, 0, pres_bytes);
    memset(signs_out, 0, pres_bytes);

    size_t nnz = 0u;
    for (size_t i = 0u; i < n_trits; ++i) {
        int8_t t = trits[i];
        if (t < -1 || t > 1) return -1;
        if (t != 0) {
            pres_out[i >> 3u] |= (uint8_t)(1u << (i & 7u));
            if (t > 0) {
                signs_out[nnz >> 3u] |= (uint8_t)(1u << (nnz & 7u));
            }
            nnz++;
        }
    }
    return (int32_t)nnz;
}

int32_t stars_bitcos_unpack(
    const uint8_t *pres,
    const uint8_t *signs,
    size_t n_trits,
    size_t nnz,
    int8_t *out_trits
) {
    if (!pres || !signs || !out_trits) return -1;
    size_t k = 0u;
    for (size_t i = 0u; i < n_trits; ++i) {
        if ((pres[i >> 3u] >> (i & 7u)) & 1u) {
            if (k >= nnz) return -1;
            uint8_t s = (uint8_t)((signs[k >> 3u] >> (k & 7u)) & 1u);
            out_trits[i] = s ? 1 : -1;
            k++;
        } else {
            out_trits[i] = 0;
        }
    }
    return (k == nnz) ? 0 : -1;
}
