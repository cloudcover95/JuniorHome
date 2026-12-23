/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Portable C99 decoder-only ternary (BitNet b1.58 / I2_S) transformer forward pass.
 * Canonical I2_S 2-bit encoding (4 trits per byte, LSB-first):
 *   0b00 (0) ->  0
 *   0b01 (1) -> +1
 *   0b10 (2) -> -1
 */
#ifndef JUNIOR_FWD_H
#define JUNIOR_FWD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FWD_PROTOCOL_ID "goldend-osai-omega/1"

typedef struct {
    uint32_t vocab_size;
    uint32_t dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t ffn_dim;
    uint32_t max_seq_len;
    float rope_theta;
    float rms_eps;
    uint32_t tie_embeddings;
} fwd_config;

typedef struct {
    uint32_t rows;
    uint32_t cols;
    const uint8_t *w_packed; /* rows * (cols / 4) bytes, canonical I2_S */
    float scale;             /* per-tensor absmean scale */
} fwd_bitlinear;

typedef struct {
    const float *attn_norm;  /* [dim] */
    fwd_bitlinear wq;        /* [dim, dim] */
    fwd_bitlinear wk;        /* [kv_dim, dim] */
    fwd_bitlinear wv;        /* [kv_dim, dim] */
    fwd_bitlinear wo;        /* [dim, dim] */
    const float *ffn_norm;   /* [dim] */
    fwd_bitlinear w_gate;    /* [ffn_dim, dim] */
    fwd_bitlinear w_up;      /* [ffn_dim, dim] */
    fwd_bitlinear w_down;    /* [dim, ffn_dim] */
} fwd_layer;

typedef struct {
    fwd_config cfg;
    const float *tok_emb;    /* [vocab_size, dim] */
    fwd_layer *layers;       /* [n_layers] */
    const float *final_norm; /* [dim] */
    const float *lm_head;    /* [vocab_size, dim] or NULL if tied to tok_emb */
    void *owned_blob;        /* non-NULL if loaded via fwd_load_gguf */
    size_t owned_size;
} fwd_model;

typedef struct {
    fwd_config cfg;
    float *x;
    float *xb;
    float *xb2;
    float *q;
    float *k;
    float *v;
    float *att;
    float *hb;
    float *hb2;
    float *logits;
    float *k_cache; /* [n_layers * max_seq_len * kv_dim] */
    float *v_cache; /* [n_layers * max_seq_len * kv_dim] */
    int8_t *xq_buf; /* scratch for int8 quantized activations */
} fwd_state;

int fwd_has_neon(void);

void fwd_i2s_pack(const int8_t *trits, size_t n_trits, uint8_t *out_packed);
void fwd_i2s_unpack(const uint8_t *packed, size_t n_trits, int8_t *out_trits);

void fwd_bitlinear_gemv(
    const uint8_t *w_packed,
    float w_scale,
    const float *x,
    size_t rows,
    size_t cols,
    int8_t *xq_scratch,
    float *out_y
);

fwd_state *fwd_state_create(const fwd_config *cfg);
void fwd_state_reset(fwd_state *st);
void fwd_state_free(fwd_state *st);

int fwd_step(const fwd_model *m, fwd_state *st, uint32_t token_id, uint32_t pos);

uint32_t fwd_sample(
    const float *logits,
    uint32_t vocab_size,
    float temperature,
    uint32_t top_k,
    uint64_t *rng_state
);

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
);

fwd_model *fwd_load_gguf(const char *path, char *err_buf, size_t err_cap);
void fwd_model_free(fwd_model *m);

#ifdef __cplusplus
}
#endif

#endif /* JUNIOR_FWD_H */
