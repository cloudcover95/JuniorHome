/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * fwd_mt: POSIX-pthreads row-parallel forward pass for fwd.c.
 * Pure user-space (ring 3); no kernel component.
 *
 * Bit-identical design: fwd.c is included unchanged into this translation
 * unit, so the multithreaded path reuses the exact same static kernels
 * (activation quantization, scalar / NEON I2_S dot, RMSNorm, RoPE, softmax).
 * Each output row of a matvec is computed by exactly one thread with the
 * same per-row arithmetic and the same accumulation order as the
 * single-thread loop, and threads write disjoint output rows, so the
 * results do not depend on the thread count.
 *
 * Build (shared library, from the repo root):
 *   cc -O3 -std=c99 -fPIC -shared -pthread ports/fwd/fwd_mt.c -lm -o libfwd_mt.so
 */
#define _POSIX_C_SOURCE 200809L

#include "fwd_mt.h"

/* Reuse the unchanged single-thread implementation and its static helpers. */
#include "fwd.c"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>

enum { JOB_GEMV = 1, JOB_HEAD = 2 };

typedef struct {
    int kind;
    const uint8_t *w_packed;
    const int8_t *xq;
    float combined;
    size_t cols;
    size_t cols_bytes;
    const float *head;
    const float *x;
    uint32_t dim;
    float *out;
    size_t rows;
} fwd_mt_job;

struct fwd_mt_pool {
    int n;
    pthread_t *threads;   /* n - 1 workers */
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    unsigned long gen;
    int stop;
    int pending;
    fwd_mt_job job;
};

static void gemv_rows(const fwd_mt_job *j, size_t r0, size_t r1) {
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t *w_row = j->w_packed + r * j->cols_bytes;
#if FWD_USE_NEON
        int32_t acc = dot_i2s_int8_neon(w_row, j->xq, j->cols_bytes);
#else
        int32_t acc = dot_i2s_int8_scalar(w_row, j->xq, j->cols_bytes);
#endif
        j->out[r] = (float)acc * j->combined;
    }
}

static void head_rows(const fwd_mt_job *j, size_t r0, size_t r1) {
    for (size_t v = r0; v < r1; ++v) {
        const float *row = j->head + v * (size_t)j->dim;
        float s = 0.0f;
        for (uint32_t i = 0; i < j->dim; ++i) s += j->x[i] * row[i];
        j->out[v] = s;
    }
}

static void run_slice(const fwd_mt_job *j, int idx, int n) {
    size_t r0 = (j->rows * (size_t)idx) / (size_t)n;
    size_t r1 = (j->rows * (size_t)(idx + 1)) / (size_t)n;
    if (j->kind == JOB_GEMV) gemv_rows(j, r0, r1);
    else head_rows(j, r0, r1);
}

typedef struct {
    fwd_mt_pool *pool;
    int idx;
} worker_arg;

static void *worker_main(void *argp) {
    worker_arg *wa = (worker_arg *)argp;
    fwd_mt_pool *p = wa->pool;
    int idx = wa->idx;
    free(wa);
    unsigned long seen = 0;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->stop && p->gen == seen) pthread_cond_wait(&p->cv_start, &p->mu);
        if (p->stop) break;
        seen = p->gen;
        fwd_mt_job j = p->job;
        int n = p->n;
        pthread_mutex_unlock(&p->mu);
        run_slice(&j, idx, n);
        pthread_mutex_lock(&p->mu);
        if (--p->pending == 0) pthread_cond_signal(&p->cv_done);
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

int fwd_mt_resolve_threads(int requested) {
    long n = requested;
    if (n <= 0) {
        const char *e = getenv("FWD_THREADS");
        n = 1;
        if (e && *e) {
            char *end = NULL;
            errno = 0;
            long v = strtol(e, &end, 10);
            if (errno == 0 && end != e && *end == '\0' && v > 0) n = v;
        }
    }
    if (n < 1) n = 1;
    if (n > FWD_MT_MAX_THREADS) n = FWD_MT_MAX_THREADS;
    return (int)n;
}

fwd_mt_pool *fwd_mt_pool_create(int n_threads) {
    int n = fwd_mt_resolve_threads(n_threads);
    fwd_mt_pool *p = (fwd_mt_pool *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->n = n;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    if (n > 1) {
        p->threads = (pthread_t *)calloc((size_t)(n - 1), sizeof(pthread_t));
        if (!p->threads) { fwd_mt_pool_free(p); return NULL; }
        for (int i = 1; i < n; ++i) {
            worker_arg *wa = (worker_arg *)malloc(sizeof(*wa));
            if (!wa) { p->n = i; fwd_mt_pool_free(p); return NULL; }
            wa->pool = p;
            wa->idx = i;
            if (pthread_create(&p->threads[i - 1], NULL, worker_main, wa) != 0) {
                free(wa);
                p->n = i; /* workers [1, i) exist */
                fwd_mt_pool_free(p);
                return NULL;
            }
        }
    }
    return p;
}

void fwd_mt_pool_free(fwd_mt_pool *p) {
    if (!p) return;
    if (p->threads) {
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_start);
        pthread_mutex_unlock(&p->mu);
        for (int i = 1; i < p->n; ++i) pthread_join(p->threads[i - 1], NULL);
        free(p->threads);
    }
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_start);
    pthread_cond_destroy(&p->cv_done);
    free(p);
}

int fwd_mt_pool_threads(const fwd_mt_pool *p) {
    return p ? p->n : 0;
}

static void dispatch(fwd_mt_pool *p, const fwd_mt_job *j) {
    pthread_mutex_lock(&p->mu);
    p->job = *j;
    p->pending = p->n - 1;
    p->gen++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    run_slice(j, 0, p->n);

    pthread_mutex_lock(&p->mu);
    while (p->pending > 0) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

void fwd_mt_bitlinear_gemv(
    fwd_mt_pool *pool,
    const uint8_t *w_packed,
    float w_scale,
    const float *x,
    size_t rows,
    size_t cols,
    int8_t *xq_scratch,
    float *out_y
) {
    if (!pool || pool->n <= 1 || rows < 2) {
        fwd_bitlinear_gemv(w_packed, w_scale, x, rows, cols, xq_scratch, out_y);
        return;
    }
    int8_t stack_xq[2048];
    int8_t *xq = xq_scratch ? xq_scratch : (cols <= 2048 ? stack_xq : (int8_t *)malloc(cols));
    /* Quantize once, exactly as fwd_bitlinear_gemv does, then share read-only. */
    float x_scale = quantize_act_int8(x, cols, xq);
    fwd_mt_job j;
    memset(&j, 0, sizeof(j));
    j.kind = JOB_GEMV;
    j.w_packed = w_packed;
    j.xq = xq;
    j.combined = w_scale * x_scale;
    j.cols = cols;
    j.cols_bytes = cols >> 2;
    j.out = out_y;
    j.rows = rows;
    dispatch(pool, &j);
    if (!xq_scratch && cols > 2048) free(xq);
}

int fwd_mt_step(fwd_mt_pool *pool, const fwd_model *m, fwd_state *st, uint32_t token_id, uint32_t pos) {
    if (!pool || pool->n <= 1) return fwd_step(m, st, token_id, pos);
    if (!m || !st) return -1;
    const fwd_config *c = &m->cfg;
    if (token_id >= c->vocab_size || pos >= c->max_seq_len) return -2;

    uint32_t dim = c->dim;
    uint32_t head_dim = dim / c->n_heads;
    uint32_t kv_dim = head_dim * c->n_kv_heads;
    uint32_t kv_mul = c->n_heads / c->n_kv_heads;
    float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);

    memcpy(st->x, m->tok_emb + (size_t)token_id * dim, dim * sizeof(float));

    for (uint32_t l = 0; l < c->n_layers; ++l) {
        const fwd_layer *ly = &m->layers[l];
        rmsnorm(st->xb, st->x, ly->attn_norm, dim, c->rms_eps);

        fwd_mt_bitlinear_gemv(pool, ly->wq.w_packed, ly->wq.scale, st->xb, dim, dim, st->xq_buf, st->q);
        fwd_mt_bitlinear_gemv(pool, ly->wk.w_packed, ly->wk.scale, st->xb, kv_dim, dim, st->xq_buf, st->k);
        fwd_mt_bitlinear_gemv(pool, ly->wv.w_packed, ly->wv.scale, st->xb, kv_dim, dim, st->xq_buf, st->v);

        apply_rope(st->q, c->n_heads, head_dim, pos, c->rope_theta);
        apply_rope(st->k, c->n_kv_heads, head_dim, pos, c->rope_theta);

        size_t loff = (size_t)l * c->max_seq_len * kv_dim;
        memcpy(st->k_cache + loff + (size_t)pos * kv_dim, st->k, kv_dim * sizeof(float));
        memcpy(st->v_cache + loff + (size_t)pos * kv_dim, st->v, kv_dim * sizeof(float));

        for (uint32_t h = 0; h < c->n_heads; ++h) {
            const float *qh = st->q + (size_t)h * head_dim;
            float *att = st->att + (size_t)h * c->max_seq_len;
            uint32_t kvh = h / kv_mul;
            for (uint32_t t = 0; t <= pos; ++t) {
                const float *kh = st->k_cache + loff + (size_t)t * kv_dim + (size_t)kvh * head_dim;
                float s = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) s += qh[d] * kh[d];
                att[t] = s * inv_sqrt_hd;
            }
            softmax_inplace(att, pos + 1);
            float *out_h = st->xb + (size_t)h * head_dim;
            memset(out_h, 0, head_dim * sizeof(float));
            for (uint32_t t = 0; t <= pos; ++t) {
                const float *vh = st->v_cache + loff + (size_t)t * kv_dim + (size_t)kvh * head_dim;
                float a = att[t];
                for (uint32_t d = 0; d < head_dim; ++d) out_h[d] += a * vh[d];
            }
        }

        fwd_mt_bitlinear_gemv(pool, ly->wo.w_packed, ly->wo.scale, st->xb, dim, dim, st->xq_buf, st->xb2);
        for (uint32_t i = 0; i < dim; ++i) st->x[i] += st->xb2[i];

        rmsnorm(st->xb, st->x, ly->ffn_norm, dim, c->rms_eps);
        fwd_mt_bitlinear_gemv(pool, ly->w_gate.w_packed, ly->w_gate.scale, st->xb, c->ffn_dim, dim, st->xq_buf, st->hb);
        fwd_mt_bitlinear_gemv(pool, ly->w_up.w_packed,   ly->w_up.scale,   st->xb, c->ffn_dim, dim, st->xq_buf, st->hb2);
        for (uint32_t i = 0; i < c->ffn_dim; ++i) {
            float g = st->hb[i];
            float silu = g / (1.0f + expf(-g));
            st->hb[i] = silu * st->hb2[i];
        }
        fwd_mt_bitlinear_gemv(pool, ly->w_down.w_packed, ly->w_down.scale, st->hb, dim, c->ffn_dim, st->xq_buf, st->xb2);
        for (uint32_t i = 0; i < dim; ++i) st->x[i] += st->xb2[i];
    }

    rmsnorm(st->xb, st->x, m->final_norm, dim, c->rms_eps);
    {
        fwd_mt_job j;
        memset(&j, 0, sizeof(j));
        j.kind = JOB_HEAD;
        j.head = m->lm_head ? m->lm_head : m->tok_emb;
        j.x = st->xb;
        j.dim = dim;
        j.out = st->logits;
        j.rows = c->vocab_size;
        dispatch(pool, &j);
    }
    return 0;
}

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
) {
    if (!m || !st || !prompt_ids || n_prompt == 0) return 0;
    fwd_state_reset(st);
    uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    uint32_t pos = 0;
    for (size_t i = 0; i < n_prompt && pos < m->cfg.max_seq_len; ++i) {
        if (fwd_mt_step(pool, m, st, prompt_ids[i], pos) != 0) return 0;
        ++pos;
    }
    size_t generated = 0;
    while (generated < max_new && pos < m->cfg.max_seq_len) {
        uint32_t next_tok = fwd_sample(st->logits, m->cfg.vocab_size, temperature, top_k, &rng);
        out_ids[generated++] = next_tok;
        if (eos_id != 0xFFFFFFFFu && next_tok == eos_id) break;
        if (generated < max_new && pos < m->cfg.max_seq_len) {
            if (fwd_mt_step(pool, m, st, next_tok, pos) != 0) break;
            ++pos;
        }
    }
    return generated;
}
