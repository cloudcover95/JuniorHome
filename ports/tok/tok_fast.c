/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Portable C99 fast-path byte-level BPE encoder.
 * Matches ports/tok/bpe.py bit-for-bit on all inputs (including non-UTF-8 bytes).
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define TOK_FIRST_MERGE_ID 260u
#define TOK_MAX_CHUNK 128u
#define TOK_NO_RANK 0xFFFFFFFFu

typedef struct {
    uint64_t key;   /* ((uint64_t)left << 32) | right; 0xFFFFFFFFFFFFFFFFULL = empty */
    uint32_t rank;  /* merge rank 0..n_merges-1 */
} tok_entry;

typedef struct {
    tok_entry *table;
    size_t mask;
    size_t n_merges;
} tok_handle;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

tok_handle *tok_create(const uint32_t *merges_flat, size_t n_merges) {
    tok_handle *h = (tok_handle *)calloc(1, sizeof(tok_handle));
    if (!h) return NULL;
    size_t cap = 64;
    while (cap < n_merges * 4 + 16) cap <<= 1;
    h->table = (tok_entry *)malloc(cap * sizeof(tok_entry));
    if (!h->table) {
        free(h);
        return NULL;
    }
    for (size_t i = 0; i < cap; ++i) {
        h->table[i].key = UINT64_MAX;
        h->table[i].rank = TOK_NO_RANK;
    }
    h->mask = cap - 1;
    h->n_merges = n_merges;
    for (size_t r = 0; r < n_merges; ++r) {
        uint64_t left = merges_flat[2 * r];
        uint64_t right = merges_flat[2 * r + 1];
        uint64_t k = (left << 32) | right;
        size_t idx = (size_t)(mix64(k) & h->mask);
        while (h->table[idx].key != UINT64_MAX && h->table[idx].key != k) {
            idx = (idx + 1) & h->mask;
        }
        if (h->table[idx].key == UINT64_MAX) {
            h->table[idx].key = k;
            h->table[idx].rank = (uint32_t)r;
        }
    }
    return h;
}

void tok_free(tok_handle *h) {
    if (!h) return;
    free(h->table);
    free(h);
}

static inline uint32_t lookup_rank(const tok_handle *h, uint32_t left, uint32_t right) {
    uint64_t k = ((uint64_t)left << 32) | (uint64_t)right;
    size_t idx = (size_t)(mix64(k) & h->mask);
    for (;;) {
        uint64_t tk = h->table[idx].key;
        if (tk == k) return h->table[idx].rank;
        if (tk == UINT64_MAX) return TOK_NO_RANK;
        idx = (idx + 1) & h->mask;
    }
}

static inline int is_nl(uint8_t b) { return b == 10u || b == 13u; }
static inline int is_sp(uint8_t b) { return b == 32u || b == 9u; }
static inline int is_ws(uint8_t b) { return is_nl(b) || is_sp(b); }

static size_t encode_chunk(const tok_handle *h, const uint8_t *chunk, size_t n, uint32_t *out) {
    uint32_t buf[TOK_MAX_CHUNK];
    for (size_t i = 0; i < n; ++i) buf[i] = (uint32_t)chunk[i];
    size_t cur = n;
    while (cur >= 2) {
        uint32_t best_rank = TOK_NO_RANK;
        for (size_t i = 0; i + 1 < cur; ++i) {
            uint32_t r = lookup_rank(h, buf[i], buf[i + 1]);
            if (r < best_rank) best_rank = r;
        }
        if (best_rank == TOK_NO_RANK) break;
        uint32_t new_id = TOK_FIRST_MERGE_ID + best_rank;
        size_t w = 0;
        size_t i = 0;
        while (i < cur) {
            if (i + 1 < cur && lookup_rank(h, buf[i], buf[i + 1]) == best_rank) {
                buf[w++] = new_id;
                i += 2;
            } else {
                buf[w++] = buf[i++];
            }
        }
        cur = w;
    }
    memcpy(out, buf, cur * sizeof(uint32_t));
    return cur;
}

/* Encode raw bytes into token IDs. Output length is always <= len.
 * Returns number of tokens written (or required if out_ids == NULL).
 */
size_t tok_encode_bytes(
    const tok_handle *h,
    const uint8_t *data,
    size_t len,
    uint32_t *out_ids,
    size_t out_cap
) {
    if (!h || !data || len == 0) return 0;
    size_t total = 0;
    size_t i = 0;
    uint32_t tmp[TOK_MAX_CHUNK];
    while (i < len) {
        size_t start = i;
        size_t limit = start + TOK_MAX_CHUNK;
        if (limit > len) limit = len;
        if (is_nl(data[i])) {
            while (i < limit && is_nl(data[i])) ++i;
        } else if (is_sp(data[i])) {
            if (i + 1 < limit && !is_ws(data[i + 1])) {
                ++i;
                while (i < limit && !is_ws(data[i])) ++i;
            } else {
                while (i < limit && is_sp(data[i])) ++i;
            }
        } else {
            while (i < limit && !is_ws(data[i])) ++i;
        }
        size_t c_len = i - start;
        size_t m = encode_chunk(h, data + start, c_len, tmp);
        if (out_ids && total + m <= out_cap) {
            memcpy(out_ids + total, tmp, m * sizeof(uint32_t));
        }
        total += m;
    }
    return total;
}
