/* tile32k.h - 32 KiB tile-memory budget + I2_S scale profiles (C99).
 * Protocol: goldend-osai-omega/1
 * Pure user-space (ring 3). No kernel or BIOS claim.
 * SPDX-License-Identifier: MIT
 */
#ifndef TILE32K_H
#define TILE32K_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TILE32K_BYTES 32768u
#define TILE32K_FMT_FP32 0
#define TILE32K_FMT_FP16 1
#define TILE32K_FMT_INT8 2
#define TILE32K_FMT_I2S  3
#define TILE32K_NFMT 4

/* Bytes to hold elems state values in fmt.
 * I2_S: ceil(elems/4) packed bytes + one float32 AbsMean scale. */
uint64_t tile32k_layer_bytes(int fmt, uint32_t elems);

/* Deterministic synthetic layer state (LCG) as trits in {-1,0,+1}. */
void tile32k_fill_trits(int8_t *trits, uint32_t elems, uint32_t seed);

/* gaia I2_S map: 0->00, +1->01, -1->10, LSB-first, 4 trits/byte. */
void tile32k_pack_gaia(const int8_t *trits, uint32_t n, uint8_t *out);
void tile32k_unpack_gaia(const uint8_t *packed, uint32_t n, int8_t *out);

/* IEEE-754 binary16 bits for an integer-valued float in [-2048, 2048]. */
uint16_t tile32k_f32_to_f16_small(float v);
float tile32k_f16_to_f32(uint16_t h);

#ifdef __cplusplus
}
#endif
#endif
