/* SPDX-License-Identifier: MIT */
/* kernel/c11/star_trit_kernel.h - STARS pack97 optional accelerator.
 * goldend-osai-omega/1 rate0.05 loopback flags false. Python L0
 * reference goldend/stars.py; parity exact or rejected. */
#ifndef JUNIORHOME_STAR_TRIT_KERNEL_H
#define JUNIORHOME_STAR_TRIT_KERNEL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Energy-bound prune mask: out[i]=1 keep iff min(eq,energies[i])>=theta.
 * Exact: dot(q,r) <= min(Eq,Er), zero false negatives. Returns kept. */
int64_t star_energy_prune_mask(int64_t eq, const int64_t *energies,
                               int64_t n, int64_t theta, uint8_t *out);
/* Dot of gaia I2_S packed trits (00=0,01=+1,10=-1,11=reject -2).
 * LSB-first 4 trits/byte. Returns dot or -1000000 on bad trit/arg. */
int64_t star_dot_i2s_gaia(const uint8_t *a, const uint8_t *b, int64_t n);
/* Energy (nonzero count) of gaia I2_S trits, SWAR64. -1000000 on bad. */
int64_t star_energy_i2s_gaia(const uint8_t *a, int64_t n);
/* Batch dot: rows x stride_bytes gaia I2_S vs query. 0 ok, -1000000 bad. */
int64_t star_dot_batch_i2s_gaia(const uint8_t *query, const uint8_t *arena,
                                int64_t rows, int64_t stride_bytes,
                                int64_t dim, int64_t *out_dots);
const char *star_kernel_identity(void);
#ifdef __cplusplus
}
#endif
#endif
