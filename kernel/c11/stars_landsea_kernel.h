/* kernel/c11/stars_landsea_kernel.h
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 */
#ifndef JUNIOR_STARS_LANDSEA_KERNEL_H
#define JUNIOR_STARS_LANDSEA_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical read-only identity string (JuniorLand/JuniorSea kernel filter surface;
 * registry stays 28 modules with no sea slot; C kernel owner is goldend). */
const char *stars_kernel_identity(void);

/* Exact energy E(x) = sum(|x_i|) of a gaia-packed I2_S vector. */
uint16_t stars_i2s_energy_gaia(const uint8_t *vec, size_t n_trits);

/* Multiply-free ternary dot product <a, b> on gaia-packed I2_S vectors. */
int32_t stars_i2s_dot_gaia(const uint8_t *a, const uint8_t *b, size_t n_trits);

/* Exact bit-plane Hamming distance ham_pq(a, b) = popcnt(a ^ b) on gaia I2_S. */
uint32_t stars_i2s_ham_pq_gaia(const uint8_t *a, const uint8_t *b, size_t n_trits);

/* Fused zero-FN exact energy upper-bound filter + deterministic top-K search.
 * Tie-break: higher score first, then lower row index (exact match with Python T0).
 * Returns 0 on success, -1 on invalid args. */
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
);

/* Exact base-243 (5 balanced trits/byte) codec. Returns bytes written or -1 on error. */
int32_t stars_base243_pack(const int8_t *trits, size_t n_trits, uint8_t *out_buf, size_t out_cap);
int32_t stars_base243_unpack(const uint8_t *buf, size_t buf_len, size_t n_trits, int8_t *out_trits);

/* Exact BITCOS (1-bit presence bitmap + 1-bit compacted signs) codec.
 * pack returns nnz >= 0 or -1 on error; unpack returns 0 on success or -1 on error. */
int32_t stars_bitcos_pack(
    const int8_t *trits,
    size_t n_trits,
    uint8_t *pres_out,
    size_t pres_cap,
    uint8_t *signs_out,
    size_t signs_cap
);

int32_t stars_bitcos_unpack(
    const uint8_t *pres,
    const uint8_t *signs,
    size_t n_trits,
    size_t nnz,
    int8_t *out_trits
);

#ifdef __cplusplus
}
#endif

#endif /* JUNIOR_STARS_LANDSEA_KERNEL_H */
