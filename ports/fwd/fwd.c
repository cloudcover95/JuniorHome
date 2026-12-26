/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Portable C99 ternary transformer forward pass (BitNet b1.58 + I2_S).
 * Optional ARM64 NEON SIMD path guarded by __ARM_NEON / __aarch64__ and !FWD_NO_NEON.
 */
#include "fwd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(FWD_NO_NEON)
#include <arm_neon.h>
#define FWD_USE_NEON 1
#else
#define FWD_USE_NEON 0
#endif

int fwd_has_neon(void) {
    return FWD_USE_NEON;
}

void fwd_i2s_pack(const int8_t *trits, size_t n_trits, uint8_t *out_packed) {
    size_t n_bytes = n_trits >> 2;
    for (size_t b = 0; b < n_bytes; ++b) {
        const int8_t *t = trits + (b << 2);
        uint8_t acc = 0;
        for (unsigned k = 0; k < 4; ++k) {
            uint8_t code = (t[k] > 0) ? 1u : ((t[k] < 0) ? 2u : 0u);
            acc |= (uint8_t)(code << (k << 1));
        }
        out_packed[b] = acc;
    }
}

void fwd_i2s_unpack(const uint8_t *packed, size_t n_trits, int8_t *out_trits) {
    static const int8_t lut[4] = {0, 1, -1, 0};
    size_t n_bytes = n_trits >> 2;
    for (size_t b = 0; b < n_bytes; ++b) {
        uint8_t v = packed[b];
        int8_t *o = out_trits + (b << 2);
        o[0] = lut[v & 3u];
        o[1] = lut[(v >> 2) & 3u];
        o[2] = lut[(v >> 4) & 3u];
        o[3] = lut[(v >> 6) & 3u];
    }
}

static inline float quantize_act_int8(const float *x, size_t cols, int8_t *xq) {
    float absmax = 0.0f;
    for (size_t i = 0; i < cols; ++i) {
        float a = fabsf(x[i]);
        if (a > absmax) absmax = a;
    }
    float x_scale = (absmax > 1e-5f ? absmax : 1e-5f) / 127.0f;
    float inv_scale = 1.0f / x_scale;
    for (size_t i = 0; i < cols; ++i) {
        float v = roundf(x[i] * inv_scale);
        if (v > 127.0f) v = 127.0f;
        else if (v < -128.0f) v = -128.0f;
        xq[i] = (int8_t)v;
    }
    return x_scale;
}

static inline int32_t dot_i2s_int8_scalar(const uint8_t *w_row, const int8_t *xq, size_t cols_bytes) {
    int32_t acc = 0;
    for (size_t b = 0; b < cols_bytes; ++b) {
        uint8_t v = w_row[b];
        if (v == 0) continue;
        const int8_t *xp = xq + (b << 2);
        uint8_t c0 = v & 3u;
        uint8_t c1 = (v >> 2) & 3u;
        uint8_t c2 = (v >> 4) & 3u;
        uint8_t c3 = (v >> 6) & 3u;
        if (c0 == 1u) acc += xp[0]; else if (c0 == 2u) acc -= xp[0];
        if (c1 == 1u) acc += xp[1]; else if (c1 == 2u) acc -= xp[1];
        if (c2 == 1u) acc += xp[2]; else if (c2 == 2u) acc -= xp[2];
        if (c3 == 1u) acc += xp[3]; else if (c3 == 2u) acc -= xp[3];
    }
    return acc;
}

#if FWD_USE_NEON
static inline int32_t dot_i2s_int8_neon(const uint8_t *w_row, const int8_t *xq, size_t cols_bytes) {
    const uint8x16_t mask3 = vdupq_n_u8(3u);
    const uint8x16_t one   = vdupq_n_u8(1u);
    const uint8x16_t two   = vdupq_n_u8(2u);
    int32x4_t acc32 = vdupq_n_s32(0);
    size_t b = 0;
    for (; b + 16 <= cols_bytes; b += 16) {
        uint8x16_t wb = vld1q_u8(w_row + b);
        int8x16x4_t xv = vld4q_s8(xq + (b << 2));

        uint8x16_t c0 = vandq_u8(wb, mask3);
        uint8x16_t c1 = vandq_u8(vshrq_n_u8(wb, 2), mask3);
        uint8x16_t c2 = vandq_u8(vshrq_n_u8(wb, 4), mask3);
        uint8x16_t c3 = vshrq_n_u8(wb, 6);

        int16x8_t sum16 = vsubq_s16(
            vpaddlq_s8(vandq_s8(xv.val[0], vreinterpretq_s8_u8(vceqq_u8(c0, one)))),
            vpaddlq_s8(vandq_s8(xv.val[0], vreinterpretq_s8_u8(vceqq_u8(c0, two))))
        );
        sum16 = vaddq_s16(sum16, vsubq_s16(
            vpaddlq_s8(vandq_s8(xv.val[1], vreinterpretq_s8_u8(vceqq_u8(c1, one)))),
            vpaddlq_s8(vandq_s8(xv.val[1], vreinterpretq_s8_u8(vceqq_u8(c1, two))))
        ));
        sum16 = vaddq_s16(sum16, vsubq_s16(
            vpaddlq_s8(vandq_s8(xv.val[2], vreinterpretq_s8_u8(vceqq_u8(c2, one)))),
            vpaddlq_s8(vandq_s8(xv.val[2], vreinterpretq_s8_u8(vceqq_u8(c2, two))))
        ));
        sum16 = vaddq_s16(sum16, vsubq_s16(
            vpaddlq_s8(vandq_s8(xv.val[3], vreinterpretq_s8_u8(vceqq_u8(c3, one)))),
            vpaddlq_s8(vandq_s8(xv.val[3], vreinterpretq_s8_u8(vceqq_u8(c3, two))))
        ));
        acc32 = vpadalq_s16(acc32, sum16);
    }
    int32_t acc = vaddvq_s32(acc32);
    if (b < cols_bytes) {
        acc += dot_i2s_int8_scalar(w_row + b, xq + (b << 2), cols_bytes - b);
    }
    return acc;
}
#endif

void fwd_bitlinear_gemv(
    const uint8_t *w_packed,
    float w_scale,
    const float *x,
    size_t rows,
    size_t cols,
    int8_t *xq_scratch,
    float *out_y
) {
    int8_t stack_xq[2048];
    int8_t *xq = xq_scratch ? xq_scratch : (cols <= 2048 ? stack_xq : (int8_t *)malloc(cols));
    float x_scale = quantize_act_int8(x, cols, xq);
    float combined = w_scale * x_scale;
    size_t cols_bytes = cols >> 2;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *w_row = w_packed + r * cols_bytes;
#if FWD_USE_NEON
        int32_t acc = dot_i2s_int8_neon(w_row, xq, cols_bytes);
#else
        int32_t acc = dot_i2s_int8_scalar(w_row, xq, cols_bytes);
#endif
        out_y[r] = (float)acc * combined;
    }
    if (!xq_scratch && cols > 2048) free(xq);
}

static void rmsnorm(float *out, const float *x, const float *w, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (size_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

static void apply_rope(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta) {
    for (uint32_t h = 0; h < n_heads; ++h) {
        float *v = vec + (size_t)h * head_dim;
        for (uint32_t i = 0; i < head_dim; i += 2) {
            float freq = 1.0f / powf(theta, (float)i / (float)head_dim);
            float angle = (float)pos * freq;
            float c = cosf(angle);
            float s = sinf(angle);
            float v0 = v[i];
            float v1 = v[i + 1];
            v[i]     = v0 * c - v1 * s;
            v[i + 1] = v0 * s + v1 * c;
        }
    }
}

static void softmax_inplace(float *x, size_t n) {
    float mx = x[0];
    for (size_t i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

fwd_state *fwd_state_create(const fwd_config *cfg) {
    fwd_state *st = (fwd_state *)calloc(1, sizeof(fwd_state));
    if (!st) return NULL;
    st->cfg = *cfg;
    uint32_t dim = cfg->dim;
    uint32_t kv_dim = (dim / cfg->n_heads) * cfg->n_kv_heads;
    size_t max_act = dim > cfg->ffn_dim ? dim : cfg->ffn_dim;

    st->x       = (float *)calloc(dim, sizeof(float));
    st->xb      = (float *)calloc(dim, sizeof(float));
    st->xb2     = (float *)calloc(dim, sizeof(float));
    st->q       = (float *)calloc(dim, sizeof(float));
    st->k       = (float *)calloc(kv_dim, sizeof(float));
    st->v       = (float *)calloc(kv_dim, sizeof(float));
    st->att     = (float *)calloc((size_t)cfg->n_heads * cfg->max_seq_len, sizeof(float));
    st->hb      = (float *)calloc(cfg->ffn_dim, sizeof(float));
    st->hb2     = (float *)calloc(cfg->ffn_dim, sizeof(float));
    st->logits  = (float *)calloc(cfg->vocab_size, sizeof(float));
    st->k_cache = (float *)calloc((size_t)cfg->n_layers * cfg->max_seq_len * kv_dim, sizeof(float));
    st->v_cache = (float *)calloc((size_t)cfg->n_layers * cfg->max_seq_len * kv_dim, sizeof(float));
    st->xq_buf  = (int8_t *)calloc(max_act, sizeof(int8_t));

    if (!st->x || !st->xb || !st->xb2 || !st->q || !st->k || !st->v ||
        !st->att || !st->hb || !st->hb2 || !st->logits ||
        !st->k_cache || !st->v_cache || !st->xq_buf) {
        fwd_state_free(st);
        return NULL;
    }
    return st;
}

void fwd_state_reset(fwd_state *st) {
    if (!st) return;
    uint32_t kv_dim = (st->cfg.dim / st->cfg.n_heads) * st->cfg.n_kv_heads;
    size_t cache_n = (size_t)st->cfg.n_layers * st->cfg.max_seq_len * kv_dim;
    memset(st->k_cache, 0, cache_n * sizeof(float));
    memset(st->v_cache, 0, cache_n * sizeof(float));
}

void fwd_state_free(fwd_state *st) {
    if (!st) return;
    free(st->x); free(st->xb); free(st->xb2);
    free(st->q); free(st->k); free(st->v);
    free(st->att); free(st->hb); free(st->hb2);
    free(st->logits); free(st->k_cache); free(st->v_cache);
    free(st->xq_buf);
    free(st);
}

int fwd_step(const fwd_model *m, fwd_state *st, uint32_t token_id, uint32_t pos) {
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

        fwd_bitlinear_gemv(ly->wq.w_packed, ly->wq.scale, st->xb, dim, dim, st->xq_buf, st->q);
        fwd_bitlinear_gemv(ly->wk.w_packed, ly->wk.scale, st->xb, kv_dim, dim, st->xq_buf, st->k);
        fwd_bitlinear_gemv(ly->wv.w_packed, ly->wv.scale, st->xb, kv_dim, dim, st->xq_buf, st->v);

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

        fwd_bitlinear_gemv(ly->wo.w_packed, ly->wo.scale, st->xb, dim, dim, st->xq_buf, st->xb2);
        for (uint32_t i = 0; i < dim; ++i) st->x[i] += st->xb2[i];

        rmsnorm(st->xb, st->x, ly->ffn_norm, dim, c->rms_eps);
        fwd_bitlinear_gemv(ly->w_gate.w_packed, ly->w_gate.scale, st->xb, c->ffn_dim, dim, st->xq_buf, st->hb);
        fwd_bitlinear_gemv(ly->w_up.w_packed,   ly->w_up.scale,   st->xb, c->ffn_dim, dim, st->xq_buf, st->hb2);
        for (uint32_t i = 0; i < c->ffn_dim; ++i) {
            float g = st->hb[i];
            float silu = g / (1.0f + expf(-g));
            st->hb[i] = silu * st->hb2[i];
        }
        fwd_bitlinear_gemv(ly->w_down.w_packed, ly->w_down.scale, st->hb, dim, c->ffn_dim, st->xq_buf, st->xb2);
        for (uint32_t i = 0; i < dim; ++i) st->x[i] += st->xb2[i];
    }

    rmsnorm(st->xb, st->x, m->final_norm, dim, c->rms_eps);
    const float *head = m->lm_head ? m->lm_head : m->tok_emb;
    for (uint32_t v = 0; v < c->vocab_size; ++v) {
        const float *row = head + (size_t)v * dim;
        float s = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) s += st->xb[i] * row[i];
        st->logits[v] = s;
    }
    return 0;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline float rng_uniform01(uint64_t *s) {
    return (float)(xorshift64(s) >> 40) * (1.0f / 16777216.0f);
}

typedef struct { float val; uint32_t idx; } val_idx;

static int cmp_val_idx_desc(const void *a, const void *b) {
    float va = ((const val_idx *)a)->val;
    float vb = ((const val_idx *)b)->val;
    return (va < vb) ? 1 : ((va > vb) ? -1 : 0);
}

uint32_t fwd_sample(
    const float *logits,
    uint32_t vocab_size,
    float temperature,
    uint32_t top_k,
    uint64_t *rng_state
) {
    if (temperature <= 0.0f || top_k == 1) {
        uint32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    uint32_t k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;
    val_idx *arr = (val_idx *)malloc((size_t)vocab_size * sizeof(val_idx));
    if (!arr) return 0;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        arr[i].val = logits[i] / temperature;
        arr[i].idx = i;
    }
    if (k < vocab_size) {
        qsort(arr, vocab_size, sizeof(val_idx), cmp_val_idx_desc);
    }
    float mx = arr[0].val;
    for (uint32_t i = 1; i < k; ++i) if (arr[i].val > mx) mx = arr[i].val;
    double sum = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        arr[i].val = expf(arr[i].val - mx);
        sum += (double)arr[i].val;
    }
    double r = (double)rng_uniform01(rng_state) * sum;
    double cdf = 0.0;
    uint32_t chosen = arr[k - 1].idx;
    for (uint32_t i = 0; i < k; ++i) {
        cdf += (double)arr[i].val;
        if (r <= cdf) { chosen = arr[i].idx; break; }
    }
    free(arr);
    return chosen;
}

size_t fwd_generate(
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
        if (fwd_step(m, st, prompt_ids[i], pos) != 0) return 0;
        ++pos;
    }
    size_t generated = 0;
    while (generated < max_new && pos < m->cfg.max_seq_len) {
        uint32_t next_tok = fwd_sample(st->logits, m->cfg.vocab_size, temperature, top_k, &rng);
        out_ids[generated++] = next_tok;
        if (eos_id != 0xFFFFFFFFu && next_tok == eos_id) break;
        if (generated < max_new && pos < m->cfg.max_seq_len) {
            if (fwd_step(m, st, next_tok, pos) != 0) break;
            ++pos;
        }
    }
    return generated;
}

/* --- Minimal GGUF v3 reader for junior_bitnet --- */
typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
} mem_reader;

static int mr_read(mem_reader *r, void *dst, size_t n) {
    if (r->pos + n > r->len) return -1;
    if (dst) memcpy(dst, r->buf + r->pos, n);
    r->pos += n;
    return 0;
}
static int mr_u32(mem_reader *r, uint32_t *out) { return mr_read(r, out, 4); }
static int mr_u64(mem_reader *r, uint64_t *out) { return mr_read(r, out, 8); }
static int mr_f32(mem_reader *r, float *out)    { return mr_read(r, out, 4); }

static size_t gguf_fixed_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static int mr_skip_val(mem_reader *r, uint32_t t) {
    size_t fs = gguf_fixed_size(t);
    if (fs) return mr_read(r, NULL, fs);
    if (t == 8) {
        uint64_t slen = 0;
        if (mr_u64(r, &slen) != 0) return -1;
        return mr_read(r, NULL, (size_t)slen);
    }
    if (t == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (mr_u32(r, &et) != 0 || mr_u64(r, &cnt) != 0) return -1;
        size_t efs = gguf_fixed_size(et);
        if (efs) return mr_read(r, NULL, (size_t)cnt * efs);
        if (et == 8) {
            for (uint64_t i = 0; i < cnt; ++i) {
                if (mr_skip_val(r, 8) != 0) return -1;
            }
            return 0;
        }
        return -1;
    }
    return -1;
}

typedef struct {
    char name[128];
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t gtype;
    uint64_t offset;
} gguf_tinfo;

static const gguf_tinfo *find_tensor(const gguf_tinfo *arr, size_t n, const char *name) {
    for (size_t i = 0; i < n; ++i) {
        if (strcmp(arr[i].name, name) == 0) return &arr[i];
    }
    return NULL;
}

static void set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0) {
        snprintf(buf, cap, "%s", msg);
    }
}

fwd_model *fwd_load_gguf(const char *path, char *err_buf, size_t err_cap) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { set_err(err_buf, err_cap, "cannot open gguf file"); return NULL; }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    if (fsz <= 24) { fclose(fp); set_err(err_buf, err_cap, "gguf file too small"); return NULL; }
    fseek(fp, 0, SEEK_SET);
    uint8_t *blob = (uint8_t *)malloc((size_t)fsz);
    if (!blob) { fclose(fp); set_err(err_buf, err_cap, "oom reading gguf"); return NULL; }
    if (fread(blob, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(blob); fclose(fp); set_err(err_buf, err_cap, "short read on gguf"); return NULL;
    }
    fclose(fp);

    mem_reader r = { blob, (size_t)fsz, 0 };
    if (memcmp(blob, "GGUF", 4) != 0) { free(blob); set_err(err_buf, err_cap, "bad GGUF magic"); return NULL; }
    r.pos = 4;
    uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (mr_u32(&r, &ver) != 0 || mr_u64(&r, &n_tensors) != 0 || mr_u64(&r, &n_kv) != 0 || (ver != 2 && ver != 3)) {
        free(blob); set_err(err_buf, err_cap, "bad GGUF header"); return NULL;
    }

    fwd_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;
    cfg.tie_embeddings = 1;
    uint32_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        uint64_t klen = 0;
        if (mr_u64(&r, &klen) != 0 || r.pos + klen > r.len) {
            free(blob); set_err(err_buf, err_cap, "truncated kv key"); return NULL;
        }
        char key[160];
        size_t copy_n = klen < sizeof(key) - 1 ? (size_t)klen : sizeof(key) - 1;
        memcpy(key, r.buf + r.pos, copy_n);
        key[copy_n] = '\0';
        r.pos += (size_t)klen;
        uint32_t vtype = 0;
        if (mr_u32(&r, &vtype) != 0) { free(blob); set_err(err_buf, err_cap, "truncated kv type"); return NULL; }

        if (strcmp(key, "general.alignment") == 0 && vtype == 4) { mr_u32(&r, &alignment); }
        else if (strcmp(key, "junior_bitnet.vocab_size") == 0 && vtype == 4) { mr_u32(&r, &cfg.vocab_size); }
        else if (strcmp(key, "junior_bitnet.context_length") == 0 && vtype == 4) { mr_u32(&r, &cfg.max_seq_len); }
        else if (strcmp(key, "junior_bitnet.embedding_length") == 0 && vtype == 4) { mr_u32(&r, &cfg.dim); }
        else if (strcmp(key, "junior_bitnet.block_count") == 0 && vtype == 4) { mr_u32(&r, &cfg.n_layers); }
        else if (strcmp(key, "junior_bitnet.attention.head_count") == 0 && vtype == 4) { mr_u32(&r, &cfg.n_heads); }
        else if (strcmp(key, "junior_bitnet.attention.head_count_kv") == 0 && vtype == 4) { mr_u32(&r, &cfg.n_kv_heads); }
        else if (strcmp(key, "junior_bitnet.feed_forward_length") == 0 && vtype == 4) { mr_u32(&r, &cfg.ffn_dim); }
        else if (strcmp(key, "junior_bitnet.rope.freq_base") == 0 && vtype == 6) { mr_f32(&r, &cfg.rope_theta); }
        else if (strcmp(key, "junior_bitnet.attention.layer_norm_rms_epsilon") == 0 && vtype == 6) { mr_f32(&r, &cfg.rms_eps); }
        else if (strcmp(key, "junior_bitnet.tie_embeddings") == 0 && vtype == 7) {
            uint8_t b = 1; mr_read(&r, &b, 1); cfg.tie_embeddings = b ? 1u : 0u;
        } else {
            if (mr_skip_val(&r, vtype) != 0) { free(blob); set_err(err_buf, err_cap, "bad kv value"); return NULL; }
        }
    }

    gguf_tinfo *tinfos = (gguf_tinfo *)calloc((size_t)n_tensors, sizeof(gguf_tinfo));
    if (!tinfos) { free(blob); set_err(err_buf, err_cap, "oom tinfos"); return NULL; }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        uint64_t nlen = 0;
        if (mr_u64(&r, &nlen) != 0 || r.pos + nlen > r.len) {
            free(tinfos); free(blob); set_err(err_buf, err_cap, "truncated tensor name"); return NULL;
        }
        size_t cn = nlen < sizeof(tinfos[i].name) - 1 ? (size_t)nlen : sizeof(tinfos[i].name) - 1;
        memcpy(tinfos[i].name, r.buf + r.pos, cn);
        tinfos[i].name[cn] = '\0';
        r.pos += (size_t)nlen;
        if (mr_u32(&r, &tinfos[i].ndims) != 0 || tinfos[i].ndims > 4) {
            free(tinfos); free(blob); set_err(err_buf, err_cap, "bad tensor ndims"); return NULL;
        }
        for (uint32_t d = 0; d < tinfos[i].ndims; ++d) {
            if (mr_u64(&r, &tinfos[i].dims[d]) != 0) {
                free(tinfos); free(blob); set_err(err_buf, err_cap, "bad tensor dim"); return NULL;
            }
        }
        if (mr_u32(&r, &tinfos[i].gtype) != 0 || mr_u64(&r, &tinfos[i].offset) != 0) {
            free(tinfos); free(blob); set_err(err_buf, err_cap, "bad tensor meta"); return NULL;
        }
    }

    size_t data_base = (r.pos + alignment - 1) & ~((size_t)alignment - 1);
    if (data_base > r.len) { free(tinfos); free(blob); set_err(err_buf, err_cap, "data_base past eof"); return NULL; }

    fwd_model *m = (fwd_model *)calloc(1, sizeof(fwd_model));
    if (!m) { free(tinfos); free(blob); set_err(err_buf, err_cap, "oom model"); return NULL; }
    m->cfg = cfg;
    m->owned_blob = blob;
    m->owned_size = (size_t)fsz;
    m->layers = (fwd_layer *)calloc(cfg.n_layers, sizeof(fwd_layer));
    if (!m->layers) { free(tinfos); fwd_model_free(m); set_err(err_buf, err_cap, "oom layers"); return NULL; }

    const gguf_tinfo *ti_emb = find_tensor(tinfos, (size_t)n_tensors, "token_embd.weight");
    const gguf_tinfo *ti_fn  = find_tensor(tinfos, (size_t)n_tensors, "output_norm.weight");
    if (!ti_emb || !ti_fn) { free(tinfos); fwd_model_free(m); set_err(err_buf, err_cap, "missing emb or output_norm"); return NULL; }
    m->tok_emb    = (const float *)(blob + data_base + (size_t)ti_emb->offset);
    m->final_norm = (const float *)(blob + data_base + (size_t)ti_fn->offset);
    if (!cfg.tie_embeddings) {
        const gguf_tinfo *ti_out = find_tensor(tinfos, (size_t)n_tensors, "output.weight");
        if (!ti_out) { free(tinfos); fwd_model_free(m); set_err(err_buf, err_cap, "missing output.weight"); return NULL; }
        m->lm_head = (const float *)(blob + data_base + (size_t)ti_out->offset);
    }

    uint32_t kv_dim = (cfg.dim / cfg.n_heads) * cfg.n_kv_heads;
    char tname[128], sname[128];
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        fwd_layer *ly = &m->layers[l];
        snprintf(tname, sizeof(tname), "blk.%u.attn_norm.weight", l);
        const gguf_tinfo *an = find_tensor(tinfos, (size_t)n_tensors, tname);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_norm.weight", l);
        const gguf_tinfo *fn = find_tensor(tinfos, (size_t)n_tensors, tname);
        if (!an || !fn) { free(tinfos); fwd_model_free(m); set_err(err_buf, err_cap, "missing layer norm"); return NULL; }
        ly->attn_norm = (const float *)(blob + data_base + (size_t)an->offset);
        ly->ffn_norm  = (const float *)(blob + data_base + (size_t)fn->offset);

        struct { const char *sub; fwd_bitlinear *dst; uint32_t rows; uint32_t cols; } mats[7] = {
            {"attn_q",      &ly->wq,     cfg.dim,     cfg.dim},
            {"attn_k",      &ly->wk,     kv_dim,      cfg.dim},
            {"attn_v",      &ly->wv,     kv_dim,      cfg.dim},
            {"attn_output", &ly->wo,     cfg.dim,     cfg.dim},
            {"ffn_gate",    &ly->w_gate, cfg.ffn_dim, cfg.dim},
            {"ffn_up",      &ly->w_up,   cfg.ffn_dim, cfg.dim},
            {"ffn_down",    &ly->w_down, cfg.dim,     cfg.ffn_dim},
        };
        for (int k = 0; k < 7; ++k) {
            snprintf(tname, sizeof(tname), "blk.%u.%s.weight", l, mats[k].sub);
            snprintf(sname, sizeof(sname), "blk.%u.%s.scale",  l, mats[k].sub);
            const gguf_tinfo *tw = find_tensor(tinfos, (size_t)n_tensors, tname);
            const gguf_tinfo *ts = find_tensor(tinfos, (size_t)n_tensors, sname);
            if (!tw || !ts) { free(tinfos); fwd_model_free(m); set_err(err_buf, err_cap, "missing bitlinear tensor"); return NULL; }
            mats[k].dst->rows     = mats[k].rows;
            mats[k].dst->cols     = mats[k].cols;
            mats[k].dst->w_packed = blob + data_base + (size_t)tw->offset;
            mats[k].dst->scale    = *(const float *)(blob + data_base + (size_t)ts->offset);
        }
    }

    free(tinfos);
    return m;
}

void fwd_model_free(fwd_model *m) {
    if (!m) return;
    free(m->layers);
    free(m->owned_blob);
    free(m);
}
