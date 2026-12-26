/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Native Hardware Benchmark (bench_pipe: ms/note & GOPS) for JuniorHome 1.58-bit I2_S Kernels.
 * Compares Scalar Skip-Zero C11 vs 64-bit SWAR Popcount vs ARM64 NEON vcntq_u8 Unrolled-4x
 * across T0 notes (N=1,024) and the n >= 1e5 batch gate (N=131,072 x 256 trits = 33.55M MACs).
 * Zero fabricated numbers; 100% observed monotonic wall clock + bit-exact checksum parity.
 */
#include "../include/junior_trit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void fill_deterministic_corpus(uint8_t *buf, size_t n_vecs) {
    uint64_t s = 0xCAFEBABE676F6C64ULL;
    size_t total = n_vecs * JUNIOR_TRIT_PACKED_BYTES;
    for (size_t i = 0; i < total; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        uint64_t r = s * 0x2545F4914F6CDD1DULL;
        uint8_t packed = 0;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned b = (unsigned)((r >> (k * 8)) & 7u);
            uint8_t code = (b < 3u) ? 0u : ((b < 5u) ? 1u : 2u);
            packed |= (uint8_t)(code << (k << 1));
        }
        buf[i] = packed;
    }
}

int main(void) {
    if (junior_trit_selftest() != 0) {
        fprintf(stderr, "FAIL: junior_trit_selftest failed before benchmark\n");
        return 1;
    }

    /* 1. T0 Note Corpus (N = 1,024 x 256 trits = 64 KB I2_S vs 1.0 MB FP32) */
    const size_t N_T0 = 1024;
    const int REPS_T0 = 200;
    uint8_t *corpus_t0 = (uint8_t *)malloc(N_T0 * JUNIOR_TRIT_PACKED_BYTES);
    uint8_t query[JUNIOR_TRIT_PACKED_BYTES];
    fill_deterministic_corpus(corpus_t0, N_T0);
    memcpy(query, corpus_t0, JUNIOR_TRIT_PACKED_BYTES);

    int64_t sum_scalar_t0 = 0, sum_swar_t0 = 0, sum_neon_t0 = 0, sum_gemv_t0 = 0;
    int32_t *dots_t0 = (int32_t *)malloc(N_T0 * sizeof(int32_t));

    double t0 = monotonic_ms();
    for (int r = 0; r < REPS_T0; ++r) {
        for (size_t i = 0; i < N_T0; ++i) {
            sum_scalar_t0 += junior_i2s_dot_scalar(corpus_t0 + i * JUNIOR_TRIT_PACKED_BYTES, query, JUNIOR_TRIT_PACKED_BYTES);
        }
    }
    double ms_scalar_t0 = (monotonic_ms() - t0) / (double)REPS_T0;

    t0 = monotonic_ms();
    for (int r = 0; r < REPS_T0; ++r) {
        for (size_t i = 0; i < N_T0; ++i) {
            sum_swar_t0 += junior_i2s_dot_swar(corpus_t0 + i * JUNIOR_TRIT_PACKED_BYTES, query, JUNIOR_TRIT_PACKED_BYTES);
        }
    }
    double ms_swar_t0 = (monotonic_ms() - t0) / (double)REPS_T0;

    t0 = monotonic_ms();
    for (int r = 0; r < REPS_T0; ++r) {
        for (size_t i = 0; i < N_T0; ++i) {
            sum_neon_t0 += junior_i2s_dot_neon(corpus_t0 + i * JUNIOR_TRIT_PACKED_BYTES, query, JUNIOR_TRIT_PACKED_BYTES);
        }
    }
    double ms_neon_t0 = (monotonic_ms() - t0) / (double)REPS_T0;

    t0 = monotonic_ms();
    for (int r = 0; r < REPS_T0; ++r) {
        junior_i2s_gemv(corpus_t0, query, N_T0, JUNIOR_TRIT_PACKED_BYTES, dots_t0);
        for (size_t i = 0; i < N_T0; ++i) sum_gemv_t0 += dots_t0[i];
    }
    double ms_gemv_t0 = (monotonic_ms() - t0) / (double)REPS_T0;
    free(dots_t0);

    if (sum_scalar_t0 != sum_swar_t0 || sum_scalar_t0 != sum_neon_t0 || sum_scalar_t0 != sum_gemv_t0) {
        fprintf(stderr, "FAIL: checksum mismatch on T0 (%lld vs %lld vs %lld vs %lld)\n",
                (long long)sum_scalar_t0, (long long)sum_swar_t0, (long long)sum_neon_t0, (long long)sum_gemv_t0);
        free(corpus_t0);
        return 2;
    }
    free(corpus_t0);

    /* 2. Large Corpus Gate (N = 131,072 >= 1e5 x 256 trits = 8.0 MB I2_S vs 128.0 MB FP32 = 16x cut) */
    const size_t N_BIG = 131072;
    const int REPS_BIG = 16;
    uint8_t *corpus_big = (uint8_t *)malloc(N_BIG * JUNIOR_TRIT_PACKED_BYTES);
    int32_t *dots_big = (int32_t *)malloc(N_BIG * sizeof(int32_t));
    fill_deterministic_corpus(corpus_big, N_BIG);

    int64_t sum_swar_big = 0, sum_neon_big = 0, sum_gemv_big = 0;
    t0 = monotonic_ms();
    for (int r = 0; r < REPS_BIG; ++r) {
        for (size_t i = 0; i < N_BIG; ++i) {
            sum_swar_big += junior_i2s_dot_swar(corpus_big + i * JUNIOR_TRIT_PACKED_BYTES, query, JUNIOR_TRIT_PACKED_BYTES);
        }
    }
    double ms_swar_big = (monotonic_ms() - t0) / (double)REPS_BIG;

    t0 = monotonic_ms();
    for (int r = 0; r < REPS_BIG; ++r) {
        for (size_t i = 0; i < N_BIG; ++i) {
            sum_neon_big += junior_i2s_dot_neon(corpus_big + i * JUNIOR_TRIT_PACKED_BYTES, query, JUNIOR_TRIT_PACKED_BYTES);
        }
    }
    double ms_neon_big = (monotonic_ms() - t0) / (double)REPS_BIG;

    t0 = monotonic_ms();
    for (int r = 0; r < REPS_BIG; ++r) {
        junior_i2s_gemv(corpus_big, query, N_BIG, JUNIOR_TRIT_PACKED_BYTES, dots_big);
    }
    double ms_gemv_big = (monotonic_ms() - t0) / (double)REPS_BIG;
    for (size_t i = 0; i < N_BIG; ++i) sum_gemv_big += (int64_t)dots_big[i] * REPS_BIG;

    if (sum_swar_big != sum_neon_big || sum_swar_big != sum_gemv_big) {
        fprintf(stderr, "FAIL: checksum mismatch on N=131072\n");
        free(dots_big);
        free(corpus_big);
        return 3;
    }
    free(dots_big);
    free(corpus_big);

    double macs_big = (double)N_BIG * (double)JUNIOR_TRIT_EMBED_DIM; /* 33,554,432 ternary MACs */
    double gops_neon_big = (macs_big / (ms_neon_big * 1e-3)) / 1e9;
    double gops_gemv_big = (macs_big / (ms_gemv_big * 1e-3)) / 1e9;
    double gops_swar_big = (macs_big / (ms_swar_big * 1e-3)) / 1e9;

    /* 3. Winsor-P95 + junior_absmean & 2-stage code chunk embedding throughput */
    float sample_vec[JUNIOR_TRIT_EMBED_DIM];
    for (size_t i = 0; i < JUNIOR_TRIT_EMBED_DIM; ++i) {
        sample_vec[i] = (float)((int)(i * 13) % 29 - 14) * 0.17f;
    }
    uint8_t out_p[JUNIOR_TRIT_PACKED_BYTES];
    int32_t act_sum = 0;
    const int REPS_Q = 10000;
    t0 = monotonic_ms();
    for (int r = 0; r < REPS_Q; ++r) {
        int32_t a = 0;
        junior_absmean_winsor_p95(sample_vec, JUNIOR_TRIT_EMBED_DIM, out_p, &a);
        act_sum += a;
    }
    double us_per_winsor = ((monotonic_ms() - t0) * 1e3) / (double)REPS_Q;

    const char *sample_code =
        "function simTickTrit() { PROBE.ticks += 1; PROBE.scale_knockback = false; "
        "rideLiftsTrit(); followCamTrit(); for (let i = 0; i < P.length; i++) stepFighterTrit(P[i], inpTrit(i), i); }";
    size_t sc_len = strlen(sample_code);
    const int REPS_EMB = 2000;
    t0 = monotonic_ms();
    for (int r = 0; r < REPS_EMB; ++r) {
        act_sum += junior_trit_embed_text("FrameForge2D/site/js/adapter.js", "simTickTrit", sample_code, sc_len, out_p);
    }
    double us_per_embed = ((monotonic_ms() - t0) * 1e3) / (double)REPS_EMB;

    printf("{\n");
    printf("  \"protocol\": \"%s\",\n", JUNIOR_PROTOCOL_ID);
    printf("  \"parity_checksum_t0\": %lld,\n", (long long)sum_neon_t0);
    printf("  \"t0_1024_notes_256trits\": {\n");
    printf("    \"scalar_skip_zero_ms\": %.4f,\n", ms_scalar_t0);
    printf("    \"swar64_popcount_ms\": %.4f,\n", ms_swar_t0);
    printf("    \"arm64_neon_vcnt_ms\": %.4f,\n", ms_neon_t0);
    printf("    \"arm64_neon_gemv_batch_ms\": %.4f,\n", ms_gemv_t0);
    printf("    \"neon_speedup_vs_scalar\": %.2f\n", ms_gemv_t0 > 0 ? (ms_scalar_t0 / ms_gemv_t0) : 0.0);
    printf("  },\n");
    printf("  \"gate_n131072_notes_256trits\": {\n");
    printf("    \"i2s_bytes_mb\": %.2f,\n", (double)(N_BIG * JUNIOR_TRIT_PACKED_BYTES) / (1024.0 * 1024.0));
    printf("    \"fp32_equiv_mb\": %.2f,\n", (double)(N_BIG * JUNIOR_TRIT_EMBED_DIM * 4) / (1024.0 * 1024.0));
    printf("    \"memory_compression_x\": 16.0,\n");
    printf("    \"swar64_ms\": %.4f,\n", ms_swar_big);
    printf("    \"arm64_neon_ms\": %.4f,\n", ms_neon_big);
    printf("    \"arm64_neon_gemv_batch_ms\": %.4f,\n", ms_gemv_big);
    printf("    \"swar64_ternary_gops\": %.2f,\n", gops_swar_big);
    printf("    \"arm64_neon_ternary_gops\": %.2f,\n", gops_neon_big);
    printf("    \"arm64_neon_gemv_batch_gops\": %.2f\n", gops_gemv_big);
    printf("  },\n");
    printf("  \"winsor_p95_junior_absmean_us_per_note\": %.3f,\n", us_per_winsor);
    printf("  \"two_stage_code_embed_us_per_chunk\": %.3f,\n", us_per_embed);
    printf("  \"guard_accumulator\": %d\n", act_sum);
    printf("}\n");
    return 0;
}
