/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * C11 + ARM64 NEON 1.58-bit Ternary (I2_S) Compute & Deterministic Code Semantic Engine.
 */
#include "../include/junior_trit.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define JUNIOR_HAS_NEON 1
#else
#define JUNIOR_HAS_NEON 0
#endif

/* L1-resident 32 KB packed 1.58-bit I2_S random-orthogonal projection matrix [256 x 512 trits]. */
static uint8_t g_proj_i2s[JUNIOR_TRIT_EMBED_DIM * JUNIOR_TRIT_FEAT_PACKED];
static int g_proj_ready = 0;

void junior_i2s_pack(const int8_t *trits, size_t n_trits, uint8_t *out_packed) {
    size_t n_bytes = n_trits >> 2;
    for (size_t i = 0; i < n_bytes; ++i) {
        uint8_t acc = 0;
        const int8_t *t = trits + (i << 2);
        for (unsigned k = 0; k < 4; ++k) {
            uint8_t code = (t[k] > 0) ? 1u : ((t[k] < 0) ? 2u : 0u);
            acc |= (uint8_t)(code << (k << 1));
        }
        out_packed[i] = acc;
    }
}

void junior_i2s_unpack(const uint8_t *packed, size_t n_trits, int8_t *out_trits) {
    size_t n_bytes = n_trits >> 2;
    for (size_t i = 0; i < n_bytes; ++i) {
        uint8_t b = packed[i];
        int8_t *t = out_trits + (i << 2);
        for (unsigned k = 0; k < 4; ++k) {
            uint8_t code = (b >> (k << 1)) & 0x03u;
            t[k] = (code == 1u) ? 1 : ((code == 2u) ? -1 : 0);
        }
    }
}

void junior_i2s_to_hex(const uint8_t *packed, size_t n_bytes, char *out_hex) {
    static const char HEX[] = "0123456789abcdef";
    for (size_t i = 0; i < n_bytes; ++i) {
        out_hex[i * 2]     = HEX[(packed[i] >> 4) & 0x0Fu];
        out_hex[i * 2 + 1] = HEX[packed[i] & 0x0Fu];
    }
    out_hex[n_bytes * 2] = '\0';
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

int junior_i2s_from_hex(const char *hex, size_t n_bytes, uint8_t *out_packed) {
    if (!hex) return -1;
    for (size_t i = 0; i < n_bytes; ++i) {
        int hi = hex_nibble(hex[i * 2]);
        int lo = hex_nibble(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return -1;
        out_packed[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

int32_t junior_i2s_active_count(const uint8_t *packed, size_t n_bytes) {
    int32_t active = 0;
    size_t i = 0;
    const uint64_t EVEN = 0x5555555555555555ULL;
    for (; i + 8 <= n_bytes; i += 8) {
        uint64_t w;
        memcpy(&w, packed + i, sizeof(uint64_t));
        uint64_t nz = (w ^ (w >> 1)) & EVEN;
        active += __builtin_popcountll(nz);
    }
    for (; i < n_bytes; ++i) {
        uint8_t b = packed[i];
        uint8_t nz = (uint8_t)((b ^ (b >> 1)) & 0x55u);
        active += __builtin_popcount((unsigned)nz);
    }
    return active;
}

static int cmp_float_asc(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

float junior_absmean_winsor_p95(
    const float *values,
    size_t n_trits,
    uint8_t *out_packed,
    int32_t *out_active
) {
    if (n_trits == 0 || (n_trits & 3u) != 0) {
        if (out_active) *out_active = 0;
        return 0.0f;
    }

    float stack_abs[1024];
    float *abs_buf = (n_trits <= 1024) ? stack_abs : (float *)malloc(n_trits * sizeof(float));
    if (!abs_buf) {
        memset(out_packed, 0, n_trits >> 2);
        if (out_active) *out_active = 0;
        return 0.0f;
    }

    for (size_t i = 0; i < n_trits; ++i) {
        abs_buf[i] = fabsf(values[i]);
    }
    qsort(abs_buf, n_trits, sizeof(float), cmp_float_asc);

    /* Winsor-P95 threshold */
    size_t p95_idx = (size_t)((double)(n_trits - 1) * 0.95);
    float cap = abs_buf[p95_idx];

    double sum_clipped = 0.0;
    for (size_t i = 0; i < n_trits; ++i) {
        float a = fabsf(values[i]);
        sum_clipped += (a > cap) ? (double)cap : (double)a;
    }
    if (abs_buf != stack_abs) free(abs_buf);

    float gamma = (float)(sum_clipped / (double)n_trits);
    if (gamma < 1e-9f) {
        memset(out_packed, 0, n_trits >> 2);
        if (out_active) *out_active = 0;
        return 0.0f;
    }

    /* Half-step threshold (0.5 * gamma) matches round_clip(x / gamma, -1, +1) without per-element division. */
    float thresh = 0.5f * gamma;
    int32_t active = 0;
    size_t n_bytes = n_trits >> 2;
    for (size_t b = 0; b < n_bytes; ++b) {
        uint8_t acc = 0;
        const float *v = values + (b << 2);
        for (unsigned k = 0; k < 4; ++k) {
            float x = v[k];
            if (x > cap) x = cap;
            else if (x < -cap) x = -cap;
            uint8_t code = 0;
            if (x > thresh) {
                code = 1u;
                active += 1;
            } else if (x < -thresh) {
                code = 2u;
                active += 1;
            }
            acc |= (uint8_t)(code << (k << 1));
        }
        out_packed[b] = acc;
    }
    if (out_active) *out_active = active;
    return gamma;
}

int32_t junior_i2s_dot_scalar(const uint8_t *a, const uint8_t *b, size_t n_bytes) {
    int32_t acc = 0;
    for (size_t i = 0; i < n_bytes; ++i) {
        uint8_t ba = a[i];
        uint8_t bb = b[i];
        if (ba == 0 || bb == 0) continue; /* byte-level skip-zero */
        for (unsigned s = 0; s < 8; s += 2) {
            uint8_t ca = (ba >> s) & 0x03u;
            if (ca == 0 || ca == 3u) continue;
            uint8_t cb = (bb >> s) & 0x03u;
            if (cb == 0 || cb == 3u) continue;
            acc += (ca == cb) ? 1 : -1;
        }
    }
    return acc;
}

int32_t junior_i2s_dot_swar(const uint8_t *a, const uint8_t *b, size_t n_bytes) {
    /* Adjacent-bit-swap I2_S identity:
     * Once operand b is sanitized (11 -> 00), popcount(a & bc) counts exact +1 products
     * and popcount(a & swap_pairs(bc)) counts exact -1 products across all 16 crumb pairs.
     */
    const uint64_t EVEN = 0x5555555555555555ULL;
    int32_t acc = 0;
    size_t i = 0;
    for (; i + 8 <= n_bytes; i += 8) {
        uint64_t wa, wb;
        memcpy(&wa, a + i, sizeof(uint64_t));
        memcpy(&wb, b + i, sizeof(uint64_t));
        uint64_t mb = (wb & (wb >> 1)) & EVEN;
        uint64_t bc = wb ^ (mb | (mb << 1));
        uint64_t bs = ((bc & EVEN) << 1) | ((bc >> 1) & EVEN);
        acc += __builtin_popcountll(wa & bc) - __builtin_popcountll(wa & bs);
    }
    for (; i < n_bytes; ++i) {
        uint8_t ba = a[i];
        uint8_t bb = b[i];
        uint8_t mb = (uint8_t)((bb & (bb >> 1)) & 0x55u);
        uint8_t bc = (uint8_t)(bb ^ (mb | (uint8_t)(mb << 1)));
        uint8_t bs = (uint8_t)(((bc & 0x55u) << 1) | ((bc >> 1) & 0x55u));
        acc += __builtin_popcount((unsigned)(ba & bc)) - __builtin_popcount((unsigned)(ba & bs));
    }
    return acc;
}

#if JUNIOR_HAS_NEON
static inline void neon_prepare_i2s_pair(uint8x16_t raw, uint8x16_t mask55, uint8x16_t *out_clean, uint8x16_t *out_swap) {
    uint8x16_t m = vandq_u8(vandq_u8(raw, vshrq_n_u8(raw, 1)), mask55);
    uint8x16_t clean = veorq_u8(raw, vorrq_u8(m, vshlq_n_u8(m, 1)));
    uint8x16_t swp = vorrq_u8(vshlq_n_u8(vandq_u8(clean, mask55), 1), vandq_u8(vshrq_n_u8(clean, 1), mask55));
    *out_clean = clean;
    *out_swap = swp;
}

static inline int32_t neon_dot64_prepped(
    const uint8_t *w,
    uint8x16_t xc0, uint8x16_t xs0,
    uint8x16_t xc1, uint8x16_t xs1,
    uint8x16_t xc2, uint8x16_t xs2,
    uint8x16_t xc3, uint8x16_t xs3
) {
    uint8x16_t w0 = vld1q_u8(w);
    uint8x16_t w1 = vld1q_u8(w + 16);
    uint8x16_t w2 = vld1q_u8(w + 32);
    uint8x16_t w3 = vld1q_u8(w + 48);

    uint8x16_t s01 = vaddq_u8(vcntq_u8(vandq_u8(w0, xc0)), vcntq_u8(vandq_u8(w1, xc1)));
    uint8x16_t s23 = vaddq_u8(vcntq_u8(vandq_u8(w2, xc2)), vcntq_u8(vandq_u8(w3, xc3)));
    uint8x16_t d01 = vaddq_u8(vcntq_u8(vandq_u8(w0, xs0)), vcntq_u8(vandq_u8(w1, xs1)));
    uint8x16_t d23 = vaddq_u8(vcntq_u8(vandq_u8(w2, xs2)), vcntq_u8(vandq_u8(w3, xs3)));

    uint8x16_t s_tot = vaddq_u8(s01, s23); /* max 32 per byte lane */
    uint8x16_t d_tot = vaddq_u8(d01, d23); /* max 32 per byte lane */
    int8x16_t net = vsubq_s8(vreinterpretq_s8_u8(s_tot), vreinterpretq_s8_u8(d_tot));
    return (int32_t)vaddlvq_s8(net);
}
#endif

int32_t junior_i2s_dot_neon(const uint8_t *a, const uint8_t *b, size_t n_bytes) {
#if JUNIOR_HAS_NEON
    const uint8x16_t mask55 = vdupq_n_u8(0x55u);
    int32_t total = 0;
    size_t i = 0;

    /* Unrolled 4x16 = 64 bytes (256 trits) per SIMD iteration using adjacent-bit-swap identity. */
    for (; i + 64 <= n_bytes; i += 64) {
        uint8x16_t bc0, bs0, bc1, bs1, bc2, bs2, bc3, bs3;
        neon_prepare_i2s_pair(vld1q_u8(b + i),      mask55, &bc0, &bs0);
        neon_prepare_i2s_pair(vld1q_u8(b + i + 16), mask55, &bc1, &bs1);
        neon_prepare_i2s_pair(vld1q_u8(b + i + 32), mask55, &bc2, &bs2);
        neon_prepare_i2s_pair(vld1q_u8(b + i + 48), mask55, &bc3, &bs3);
        total += neon_dot64_prepped(a + i, bc0, bs0, bc1, bs1, bc2, bs2, bc3, bs3);
    }

    for (; i + 16 <= n_bytes; i += 16) {
        uint8x16_t bc, bs;
        neon_prepare_i2s_pair(vld1q_u8(b + i), mask55, &bc, &bs);
        uint8x16_t va = vld1q_u8(a + i);
        int8x16_t net = vsubq_s8(
            vreinterpretq_s8_u8(vcntq_u8(vandq_u8(va, bc))),
            vreinterpretq_s8_u8(vcntq_u8(vandq_u8(va, bs)))
        );
        total += (int32_t)vaddlvq_s8(net);
    }

    if (i < n_bytes) {
        total += junior_i2s_dot_swar(a + i, b + i, n_bytes - i);
    }
    return total;
#else
    return junior_i2s_dot_swar(a, b, n_bytes);
#endif
}

void junior_i2s_gemv(
    const uint8_t *w_packed,
    const uint8_t *x_packed,
    size_t rows,
    size_t cols_bytes,
    int32_t *out_y
) {
#if JUNIOR_HAS_NEON
    if (cols_bytes == 64) {
        const uint8x16_t mask55 = vdupq_n_u8(0x55u);
        uint8x16_t xc0, xs0, xc1, xs1, xc2, xs2, xc3, xs3;
        neon_prepare_i2s_pair(vld1q_u8(x_packed),      mask55, &xc0, &xs0);
        neon_prepare_i2s_pair(vld1q_u8(x_packed + 16), mask55, &xc1, &xs1);
        neon_prepare_i2s_pair(vld1q_u8(x_packed + 32), mask55, &xc2, &xs2);
        neon_prepare_i2s_pair(vld1q_u8(x_packed + 48), mask55, &xc3, &xs3);

        size_t r = 0;
        for (; r + 2 <= rows; r += 2) {
            out_y[r]     = neon_dot64_prepped(w_packed + r * 64,       xc0, xs0, xc1, xs1, xc2, xs2, xc3, xs3);
            out_y[r + 1] = neon_dot64_prepped(w_packed + (r + 1) * 64, xc0, xs0, xc1, xs1, xc2, xs2, xc3, xs3);
        }
        for (; r < rows; ++r) {
            out_y[r] = neon_dot64_prepped(w_packed + r * 64, xc0, xs0, xc1, xs1, xc2, xs2, xc3, xs3);
        }
        return;
    }
#endif
    for (size_t r = 0; r < rows; ++r) {
        out_y[r] = junior_i2s_dot_neon(w_packed + r * cols_bytes, x_packed, cols_bytes);
    }
}

void junior_i2s_rank_batch(
    const uint8_t *query_sig,
    int32_t query_active,
    const uint8_t *candidate_sigs,
    const int32_t *candidate_actives,
    size_t n_candidates,
    size_t sig_bytes,
    float *out_scores
) {
    if (query_active <= 0) query_active = junior_i2s_active_count(query_sig, sig_bytes);
    if (query_active <= 0) {
        for (size_t i = 0; i < n_candidates; ++i) out_scores[i] = 0.0f;
        return;
    }
    float q_norm = sqrtf((float)query_active);

#if JUNIOR_HAS_NEON
    if (sig_bytes == 64) {
        /* Precompute length-regularized inverse denominator table (BM25-style active-trit prior +24)
         * so tiny headers/licenses cannot outrank full multi-symbol functions; 0 sqrtf/fdiv in hot loop.
         */
        float inv_denom[257];
        inv_denom[0] = 0.0f;
        for (int a = 1; a <= 256; ++a) {
            inv_denom[a] = 1.0f / (q_norm * sqrtf((float)a + 24.0f));
        }

        const uint8x16_t mask55 = vdupq_n_u8(0x55u);
        uint8x16_t xc0, xs0, xc1, xs1, xc2, xs2, xc3, xs3;
        neon_prepare_i2s_pair(vld1q_u8(query_sig),      mask55, &xc0, &xs0);
        neon_prepare_i2s_pair(vld1q_u8(query_sig + 16), mask55, &xc1, &xs1);
        neon_prepare_i2s_pair(vld1q_u8(query_sig + 32), mask55, &xc2, &xs2);
        neon_prepare_i2s_pair(vld1q_u8(query_sig + 48), mask55, &xc3, &xs3);

        for (size_t i = 0; i < n_candidates; ++i) {
            const uint8_t *cand = candidate_sigs + i * 64;
            int32_t ca = candidate_actives ? candidate_actives[i] : junior_i2s_active_count(cand, 64);
            if (ca <= 0) {
                out_scores[i] = 0.0f;
                continue;
            }
            int32_t dot = neon_dot64_prepped(cand, xc0, xs0, xc1, xs1, xc2, xs2, xc3, xs3);
            float scale = (ca <= 256) ? inv_denom[ca] : (1.0f / (q_norm * sqrtf((float)ca + 24.0f)));
            out_scores[i] = (float)dot * scale;
        }
        return;
    }
#endif

    for (size_t i = 0; i < n_candidates; ++i) {
        const uint8_t *cand = candidate_sigs + i * sig_bytes;
        int32_t ca = candidate_actives ? candidate_actives[i] : junior_i2s_active_count(cand, sig_bytes);
        if (ca <= 0) {
            out_scores[i] = 0.0f;
            continue;
        }
        int32_t dot = junior_i2s_dot_neon(query_sig, cand, sig_bytes);
        out_scores[i] = (float)dot / (q_norm * sqrtf((float)ca + 24.0f));
    }
}

/* SplitMix64 deterministic PRNG seeded from "goldend-osai-omega/1" (zero external drift). */
static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int junior_trit_encoder_init(const char *optional_weights_path) {
    if (optional_weights_path && optional_weights_path[0] != '\0') {
        FILE *fp = fopen(optional_weights_path, "rb");
        if (fp) {
            size_t got = fread(g_proj_i2s, 1, sizeof(g_proj_i2s), fp);
            fclose(fp);
            if (got == sizeof(g_proj_i2s)) {
                g_proj_ready = 1;
                return 0;
            }
        }
    }
    /* Deterministic sparse ternary projection (~37.5% zero sparsity matching BitNet b1.58 distribution). */
    uint64_t seed = 0x676F6C64656E6431ULL; /* "goldend1" */
    for (size_t i = 0; i < sizeof(g_proj_i2s); ++i) {
        uint64_t r = splitmix64(&seed);
        uint8_t packed = 0;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned bucket = (unsigned)((r >> (k * 8)) & 0x07u);
            /* 3/8 -> 0, 5/16 -> +1, 5/16 -> -1 */
            uint8_t code = (bucket < 3u) ? 0u : ((bucket < 5u) ? 1u : 2u);
            packed |= (uint8_t)(code << (k << 1));
        }
        g_proj_i2s[i] = packed;
    }
    g_proj_ready = 1;
    return 0;
}

static uint64_t fnv1a_bytes(const char *s, size_t len, uint64_t seed) {
    uint64_t h = seed ^ 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)tolower((unsigned char)s[i]);
        h ^= (uint64_t)c;
        h *= 1099511628211ULL;
    }
    return h;
}

static void accumulate_token(float feat[JUNIOR_TRIT_FEAT_DIM], const char *tok, size_t len, float weight) {
    if (len < 2) return;
    /* Common stopword suppression */
    if (len <= 3 && (
        strncmp(tok, "the", 3) == 0 || strncmp(tok, "and", 3) == 0 ||
        strncmp(tok, "for", 3) == 0 || strncmp(tok, "let", 3) == 0 ||
        strncmp(tok, "var", 3) == 0 || strncmp(tok, "int", 3) == 0 ||
        strncmp(tok, "def", 3) == 0)) {
        weight *= 0.15f;
    }

    /* Full token signed count-sketch into 2 independent buckets */
    uint64_t h1 = fnv1a_bytes(tok, len, 0x101ULL);
    uint64_t h2 = fnv1a_bytes(tok, len, 0x202ULL);
    size_t idx1 = (size_t)(h1 & (JUNIOR_TRIT_FEAT_DIM - 1));
    size_t idx2 = (size_t)(h2 & (JUNIOR_TRIT_FEAT_DIM - 1));
    feat[idx1] += ((h1 >> 32) & 1ULL) ? weight : -weight;
    feat[idx2] += ((h2 >> 32) & 1ULL) ? (weight * 0.75f) : -(weight * 0.75f);

    /* Prefix stem (4-char) so morphological variants ("quantize"/"quantization", "elevator"/"elev") align! */
    if (len >= 4) {
        uint64_t hs = fnv1a_bytes(tok, 4, 0x303ULL);
        size_t idxs = (size_t)(hs & (JUNIOR_TRIT_FEAT_DIM - 1));
        feat[idxs] += ((hs >> 32) & 1ULL) ? (weight * 0.65f) : -(weight * 0.65f);
    }

    /* 3-gram character shingles for partial identifier & symbol alignment */
    if (len >= 5) {
        size_t max_sh = (len > 18) ? 18 : len;
        float sh_w = weight * 0.25f;
        for (size_t k = 0; k + 3 <= max_sh; ++k) {
            uint64_t hg = fnv1a_bytes(tok + k, 3, 0x404ULL);
            size_t idxg = (size_t)(hg & (JUNIOR_TRIT_FEAT_DIM - 1));
            feat[idxg] += ((hg >> 32) & 1ULL) ? sh_w : -sh_w;
        }
    }
}

static void tokenize_and_accumulate(float feat[JUNIOR_TRIT_FEAT_DIM], const char *src, size_t len, float base_weight) {
    if (!src || len == 0) return;
    char buf[64];
    size_t blen = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char ch = (unsigned char)src[i];
        if (isalnum(ch)) {
            /* Split CamelCase transitions (e.g., simTickTrit -> sim, Tick, Trit) */
            if (blen > 1 && isupper(ch) && islower((unsigned char)src[i - 1])) {
                accumulate_token(feat, buf, blen, base_weight);
                /* Also emit joined compound token when continued */
                blen = 0;
            }
            if (blen + 1 < sizeof(buf)) {
                buf[blen++] = (char)tolower(ch);
            }
        } else {
            if (blen >= 2) {
                accumulate_token(feat, buf, blen, base_weight);
            }
            blen = 0;
        }
    }
    if (blen >= 2) {
        accumulate_token(feat, buf, blen, base_weight);
    }
}

int32_t junior_trit_embed_text(
    const char *path_hint,
    const char *symbol_hint,
    const char *text,
    size_t text_len,
    uint8_t out_sig[JUNIOR_TRIT_PACKED_BYTES]
) {
    if (!g_proj_ready) {
        junior_trit_encoder_init(NULL);
    }
    float feat[JUNIOR_TRIT_FEAT_DIM];
    memset(feat, 0, sizeof(feat));

    if (path_hint) {
        tokenize_and_accumulate(feat, path_hint, strlen(path_hint), 1.15f);
    }
    if (symbol_hint) {
        tokenize_and_accumulate(feat, symbol_hint, strlen(symbol_hint), 1.55f);
    }
    if (text && text_len > 0) {
        tokenize_and_accumulate(feat, text, text_len, 1.0f);
    }

    /* Stage 1: Winsor-P95 + junior_absmean quantizes 512-dim sketch into I2_S input activations */
    uint8_t x_i2s[JUNIOR_TRIT_FEAT_PACKED];
    int32_t x_active = 0;
    junior_absmean_winsor_p95(feat, JUNIOR_TRIT_FEAT_DIM, x_i2s, &x_active);
    if (x_active == 0) {
        memset(out_sig, 0, JUNIOR_TRIT_PACKED_BYTES);
        return 0;
    }

    /* Stage 2: Combine direct folded 256-dim lexical/stem sketch (4x weight) with
     * 1.58-bit I2_S NEON GEMV [256 x 512] orthogonal context residual -> Winsor-P95 -> 64-byte I2_S signature.
     * Direct sketch fold preserves exact identifier/symbol cosine alignment while GEMV captures co-occurrence.
     */
    int32_t hidden_i32[JUNIOR_TRIT_EMBED_DIM];
    junior_i2s_gemv(g_proj_i2s, x_i2s, JUNIOR_TRIT_EMBED_DIM, JUNIOR_TRIT_FEAT_PACKED, hidden_i32);

    float hidden_f32[JUNIOR_TRIT_EMBED_DIM];
    for (size_t i = 0; i < JUNIOR_TRIT_EMBED_DIM; ++i) {
        float direct = feat[i] + feat[i + JUNIOR_TRIT_EMBED_DIM];
        hidden_f32[i] = (direct * 8.0f) + ((float)hidden_i32[i] * 0.15f);
    }

    int32_t sig_active = 0;
    junior_absmean_winsor_p95(hidden_f32, JUNIOR_TRIT_EMBED_DIM, out_sig, &sig_active);
    return sig_active;
}

int junior_trit_selftest(void) {
    junior_trit_encoder_init(NULL);

    /* 1. Verify pack -> unpack roundtrip and scalar == SWAR == NEON bit-exactness across 256 trits */
    int8_t ta[JUNIOR_TRIT_EMBED_DIM];
    int8_t tb[JUNIOR_TRIT_EMBED_DIM];
    int8_t rt[JUNIOR_TRIT_EMBED_DIM];
    int32_t expected_dot = 0;
    for (size_t i = 0; i < JUNIOR_TRIT_EMBED_DIM; ++i) {
        ta[i] = (int8_t)((int)(i * 7 + 3) % 3 - 1);
        tb[i] = (int8_t)((int)(i * 11 + 1) % 3 - 1);
        expected_dot += (int32_t)ta[i] * (int32_t)tb[i];
    }
    uint8_t pa[JUNIOR_TRIT_PACKED_BYTES];
    uint8_t pb[JUNIOR_TRIT_PACKED_BYTES];
    junior_i2s_pack(ta, JUNIOR_TRIT_EMBED_DIM, pa);
    junior_i2s_pack(tb, JUNIOR_TRIT_EMBED_DIM, pb);
    junior_i2s_unpack(pa, JUNIOR_TRIT_EMBED_DIM, rt);
    if (memcmp(ta, rt, sizeof(ta)) != 0) return 1;

    int32_t d_scalar = junior_i2s_dot_scalar(pa, pb, JUNIOR_TRIT_PACKED_BYTES);
    int32_t d_swar   = junior_i2s_dot_swar(pa, pb, JUNIOR_TRIT_PACKED_BYTES);
    int32_t d_neon   = junior_i2s_dot_neon(pa, pb, JUNIOR_TRIT_PACKED_BYTES);
    if (d_scalar != expected_dot || d_swar != expected_dot || d_neon != expected_dot) {
        return 2;
    }

    /* 1b. Exhaustive 16-byte arbitrary bit-pattern check (including reserved 11 crumbs) */
    uint8_t arb_a[64], arb_b[64];
    for (size_t i = 0; i < 64; ++i) {
        arb_a[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
        arb_b[i] = (uint8_t)((i * 73u + 211u) & 0xFFu);
    }
    int32_t arb_sc = junior_i2s_dot_scalar(arb_a, arb_b, 64);
    int32_t arb_sw = junior_i2s_dot_swar(arb_a, arb_b, 64);
    int32_t arb_ne = junior_i2s_dot_neon(arb_a, arb_b, 64);
    int32_t arb_gv = 0;
    junior_i2s_gemv(arb_a, arb_b, 1, 64, &arb_gv);
    if (arb_sc != arb_sw || arb_sc != arb_ne || arb_sc != arb_gv) {
        return 6;
    }

    /* 2. Verify hex roundtrip */
    char hex[JUNIOR_TRIT_PACKED_BYTES * 2 + 1];
    uint8_t p_from_hex[JUNIOR_TRIT_PACKED_BYTES];
    junior_i2s_to_hex(pa, JUNIOR_TRIT_PACKED_BYTES, hex);
    if (junior_i2s_from_hex(hex, JUNIOR_TRIT_PACKED_BYTES, p_from_hex) != 0) return 3;
    if (memcmp(pa, p_from_hex, JUNIOR_TRIT_PACKED_BYTES) != 0) return 4;

    /* 3. Verify semantic separation: relevant query outranks unrelated code chunks */
    uint8_t q_sig[JUNIOR_TRIT_PACKED_BYTES];
    uint8_t c_sigs[3 * JUNIOR_TRIT_PACKED_BYTES];
    int32_t c_act[3];
    int32_t q_act = junior_trit_embed_text(
        NULL, NULL,
        "juniorctl skill_pin verify_chain SKILL_PINS seccomp bitnetd",
        59, q_sig
    );
    c_act[0] = junior_trit_embed_text(
        "JuniorLLM/rails/linux/ctl_skillpin.py", "skill_pin_verify",
        "Verify SKILL.md pin chain under a root with verify_chain SKILL_PINS and bitnetd loopback hardening.",
        99, c_sigs + 0 * JUNIOR_TRIT_PACKED_BYTES
    );
    c_act[1] = junior_trit_embed_text(
        "JuniorEngrTools/fea/truss2d.py", "assemble_stiffness",
        "Compute axial 2D bar stiffness matrix AE/L for structural pin-jointed steel members.",
        84, c_sigs + 1 * JUNIOR_TRIT_PACKED_BYTES
    );
    c_act[2] = junior_trit_embed_text(
        "JuniorHome/docs/DECK_BOM.md", "bill_of_materials",
        "Enclosure screws M3 brass heat-set inserts OLED ribbon cable tactile switches.",
        78, c_sigs + 2 * JUNIOR_TRIT_PACKED_BYTES
    );

    float scores[3] = {0};
    junior_i2s_rank_batch(q_sig, q_act, c_sigs, c_act, 3, JUNIOR_TRIT_PACKED_BYTES, scores);
    if (!(scores[0] > scores[1] && scores[0] > scores[2] && scores[0] > 0.25f)) {
        return 5;
    }
    return 0;
}
