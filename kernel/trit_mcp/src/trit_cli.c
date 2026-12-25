/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * CLI self-test & real measured bench_pipe (ms/note) for the M4 ARM64 NEON I2_S kernel.
 */
#include "../include/junior_trit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int run_bench_pipe(size_t n_notes) {
    if (n_notes < 64) n_notes = 1024;
    junior_trit_encoder_init(NULL);

    uint8_t *sigs = (uint8_t *)malloc(n_notes * JUNIOR_TRIT_PACKED_BYTES);
    int32_t *acts = (int32_t *)malloc(n_notes * sizeof(int32_t));
    float   *scores = (float *)malloc(n_notes * sizeof(float));
    if (!sigs || !acts || !scores) {
        free(sigs); free(acts); free(scores);
        return 1;
    }

    const char *sample = "simTickTrit zero multiply knockback elevator parallax Winsor P95 I2_S";
    size_t slen = strlen(sample);

    double t0 = now_ms();
    for (size_t i = 0; i < n_notes; ++i) {
        char sym[32];
        snprintf(sym, sizeof(sym), "note_%zu", i);
        acts[i] = junior_trit_embed_text("JuniorHome/kernel/trit_mcp", sym, sample, slen, sigs + i * JUNIOR_TRIT_PACKED_BYTES);
    }
    double t_embed = now_ms() - t0;

    /* Compare Scalar vs SWAR vs ARM64 NEON dot-product throughput across packed signatures */
    volatile int32_t sink = 0;
    size_t rounds = 64;

    double s0 = now_ms();
    for (size_t r = 0; r < rounds; ++r) {
        int32_t acc = 0;
        for (size_t i = 0; i < n_notes; ++i) {
            acc += junior_i2s_dot_scalar(sigs, sigs + i * JUNIOR_TRIT_PACKED_BYTES, JUNIOR_TRIT_PACKED_BYTES);
        }
        sink = acc;
    }
    double ms_scalar = now_ms() - s0;

    double w0 = now_ms();
    for (size_t r = 0; r < rounds; ++r) {
        int32_t acc = 0;
        for (size_t i = 0; i < n_notes; ++i) {
            acc += junior_i2s_dot_swar(sigs, sigs + i * JUNIOR_TRIT_PACKED_BYTES, JUNIOR_TRIT_PACKED_BYTES);
        }
        if (acc != sink) { free(sigs); free(acts); free(scores); return 2; }
    }
    double ms_swar = now_ms() - w0;

    double n0 = now_ms();
    for (size_t r = 0; r < rounds; ++r) {
        int32_t acc = 0;
        for (size_t i = 0; i < n_notes; ++i) {
            acc += junior_i2s_dot_neon(sigs, sigs + i * JUNIOR_TRIT_PACKED_BYTES, JUNIOR_TRIT_PACKED_BYTES);
        }
        if (acc != sink) { free(sigs); free(acts); free(scores); return 3; }
    }
    double ms_neon = now_ms() - n0;

    junior_i2s_rank_batch(sigs, acts[0], sigs, acts, n_notes, JUNIOR_TRIT_PACKED_BYTES, scores);

    printf(
        "{\"protocol\":\"%s\",\"selftest\":\"PASS\",\"notes\":%zu,"
        "\"embed_ms_per_note\":%.6f,\"dot_rounds\":%zu,"
        "\"dot_scalar_ms\":%.4f,\"dot_swar_ms\":%.4f,\"dot_neon_ms\":%.4f,"
        "\"parity_checksum\":%d,\"top_self_score\":%.4f}\n",
        JUNIOR_PROTOCOL_ID,
        n_notes,
        t_embed / (double)n_notes,
        rounds,
        ms_scalar,
        ms_swar,
        ms_neon,
        (int)sink,
        scores[0]
    );

    free(sigs);
    free(acts);
    free(scores);
    return 0;
}

int main(int argc, char **argv) {
    int rc = junior_trit_selftest();
    if (rc != 0) {
        fprintf(stderr, "FAIL: junior_trit_selftest returned %d\n", rc);
        return rc;
    }
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) {
            size_t n = (i + 1 < argc) ? (size_t)atol(argv[i + 1]) : 1024;
            return run_bench_pipe(n);
        }
    }
    printf("{\"protocol\":\"%s\",\"selftest\":\"PASS\",\"rate\":%.2f,\"embed_trits\":%d}\n",
           JUNIOR_PROTOCOL_ID, JUNIOR_TRIT_RATE, JUNIOR_TRIT_EMBED_DIM);
    return 0;
}
