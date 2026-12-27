/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * fwd_mt: POSIX-pthreads multithreaded forward pass for the C99 ternary
 * decoder in fwd.c. BitLinear matvec rows and output-head rows are split
 * across threads. Pure user-space (ring 3); no kernel component.
 *
 * Thread count: explicit argument > 0 wins; otherwise the FWD_THREADS
 * environment variable; otherwise 1. Values are clamped to [1, 256].
 */
#ifndef JUNIOR_FWD_MT_H
#define JUNIOR_FWD_MT_H

#include "fwd.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FWD_MT_PROTOCOL_ID "goldend-osai-omega/1"
#define FWD_MT_MAX_THREADS 256

typedef struct fwd_mt_pool fwd_mt_pool;

/* Resolve the thread count from requested (if > 0) or FWD_THREADS. */
int fwd_mt_resolve_threads(int requested);

fwd_mt_pool *fwd_mt_pool_create(int n_threads);
void fwd_mt_pool_free(fwd_mt_pool *pool);
int fwd_mt_pool_threads(const fwd_mt_pool *pool);

/* Row-parallel BitLinear matvec. With n_threads == 1 this calls
 * fwd_bitlinear_gemv directly. */
void fwd_mt_bitlinear_gemv(
    fwd_mt_pool *pool,
    const uint8_t *w_packed,
    float w_scale,
    const float *x,
    size_t rows,
    size_t cols,
    int8_t *xq_scratch,
    float *out_y
);

/* Same contract and return codes as fwd_step; logits in st->logits. */
int fwd_mt_step(fwd_mt_pool *pool, const fwd_model *m, fwd_state *st, uint32_t token_id, uint32_t pos);

/* Same contract as fwd_generate, using fwd_mt_step. */
size_t fwd_mt_generate(
    fwd_mt_pool *pool,
    const fwd_model *m,
    fwd_state *st,
    const uint32_t *prompt_ids,
    size_t n_prompt,
    uint32_t *out_ids,
    size_t max_new,
    float temperature,
    uint32_t top_k,
    uint32_t eos_id,
    uint64_t seed
);

#ifdef __cplusplus
}
#endif

#endif /* JUNIOR_FWD_MT_H */
