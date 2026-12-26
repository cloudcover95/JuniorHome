/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Standalone C99 parity harness for x86_64 and aarch64 (NEON & non-NEON).
 * Loads a GGUF file, runs fwd_step on a fixed prompt, prints deterministic logits checksum & values.
 */
#include "fwd.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    char err[256] = {0};
    fwd_model *m = fwd_load_gguf(argv[1], err, sizeof(err));
    if (!m) {
        fprintf(stderr, "load error: %s\n", err);
        return 1;
    }
    fwd_state *st = fwd_state_create(&m->cfg);
    if (!st) {
        fwd_model_free(m);
        return 1;
    }
    uint32_t prompt[6] = {1, 5, 12, 3, 7, 2};
    for (uint32_t p = 0; p < 6; ++p) {
        uint32_t tok = prompt[p] % m->cfg.vocab_size;
        if (fwd_step(m, st, tok, p) != 0) {
            fprintf(stderr, "fwd_step failed at %u\n", p);
            fwd_state_free(st);
            fwd_model_free(m);
            return 1;
        }
    }
    printf("neon=%d vocab=%u\n", fwd_has_neon(), m->cfg.vocab_size);
    uint32_t show = m->cfg.vocab_size < 8 ? m->cfg.vocab_size : 8;
    for (uint32_t i = 0; i < show; ++i) {
        printf("logit[%u]=%.6f\n", i, st->logits[i]);
    }
    uint32_t gen[4] = {0};
    size_t ng = fwd_generate(m, st, prompt, 4, gen, 4, 0.0f, 1, 0xFFFFFFFFu, 42);
    printf("greedy=%zu:", ng);
    for (size_t i = 0; i < ng; ++i) printf(" %u", gen[i]);
    printf("\n");

    fwd_state_free(st);
    fwd_model_free(m);
    return 0;
}
