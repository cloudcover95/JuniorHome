/* tile32k.c - 32 KiB tile-memory budget bench and I2_S scale profiles (C99).
 * Protocol: goldend-osai-omega/1
 * Pure user-space (ring 3). No kernel, BIOS, or device tile-memory claim.
 * The 32768-byte limit is a software budget modeled after the tile-memory
 * hard limit named in the request; this program does not program a GPU.
 * SPDX-License-Identifier: MIT
 */
#define _POSIX_C_SOURCE 200809L
#include "tile32k.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

uint64_t tile32k_layer_bytes(int fmt, uint32_t elems) {
    switch (fmt) {
    case TILE32K_FMT_FP32: return (uint64_t)elems * 4u;
    case TILE32K_FMT_FP16: return (uint64_t)elems * 2u;
    case TILE32K_FMT_INT8: return (uint64_t)elems + 4u;
    case TILE32K_FMT_I2S:  return ((uint64_t)elems + 3u) / 4u + 4u;
    default: return 0;
    }
}

void tile32k_fill_trits(int8_t *trits, uint32_t elems, uint32_t seed) {
    uint32_t x = seed ? seed : 1u;
    uint32_t i;
    for (i = 0; i < elems; ++i) {
        x = x * 1664525u + 1013904223u;
        uint32_t r = (x >> 16) % 3u;
        trits[i] = (r == 0u) ? (int8_t)0 : (r == 1u ? (int8_t)1 : (int8_t)-1);
    }
}

void tile32k_pack_gaia(const int8_t *trits, uint32_t n, uint8_t *out) {
    uint32_t nbytes = (n + 3u) / 4u;
    uint32_t b, k;
    for (b = 0; b < nbytes; ++b) {
        uint8_t acc = 0;
        for (k = 0; k < 4u; ++k) {
            uint32_t i = b * 4u + k;
            uint8_t code = 0;
            if (i < n) {
                if (trits[i] > 0) code = 1u;
                else if (trits[i] < 0) code = 2u;
            }
            acc |= (uint8_t)(code << (k * 2u));
        }
        out[b] = acc;
    }
}

void tile32k_unpack_gaia(const uint8_t *packed, uint32_t n, int8_t *out) {
    uint32_t i;
    for (i = 0; i < n; ++i) {
        uint8_t code = (uint8_t)((packed[i >> 2] >> ((i & 3u) * 2u)) & 3u);
        out[i] = (code == 1u) ? (int8_t)1 : (code == 2u ? (int8_t)-1 : (int8_t)0);
    }
}

uint16_t tile32k_f32_to_f16_small(float v) {
    /* Exact for integers -1, 0, +1 which is all this bench stores. */
    if (v == 0.0f) return 0;
    if (v == 1.0f) return 0x3c00u;
    if (v == -1.0f) return 0xbc00u;
    return 0;
}

float tile32k_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t man = (uint32_t)h & 0x3ffu;
    float val;
    if (exp == 0u) {
        val = (float)man * (1.0f / 16777216.0f); /* 2^-24 */
    } else if (exp == 31u) {
        val = 0.0f;
    } else {
        int e = (int)exp - 15;
        val = (1.0f + (float)man / 1024.0f);
        while (e > 0) { val *= 2.0f; --e; }
        while (e < 0) { val *= 0.5f; ++e; }
    }
    return sign ? -val : val;
}

static void store_f32(uint8_t *p, float v) {
    memcpy(p, &v, 4);
}
static float load_f32(const uint8_t *p) {
    float v;
    memcpy(&v, p, 4);
    return v;
}
static void store_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)(v >> 8);
}
static uint16_t load_u16(const uint8_t *p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

/* AbsMean scale of trit values is mean(|t|). Stored as float32. */
static float absmean_scale(const int8_t *trits, uint32_t n) {
    uint64_t s = 0;
    uint32_t i;
    if (n == 0) return 1.0f;
    for (i = 0; i < n; ++i) s += (uint64_t)(trits[i] < 0 ? -trits[i] : trits[i]);
    {
        float sc = (float)s / (float)n;
        return sc < 1e-5f ? 1e-5f : sc;
    }
}

typedef struct {
    uint8_t *blob;
    uint32_t *off;     /* byte offset of each layer */
    float *scales;
    uint64_t total;
    uint32_t layers;
    uint32_t elems;
    int fmt;
} stack_t;

static int stack_build(stack_t *st, int fmt, uint32_t layers, uint32_t elems) {
    uint32_t L;
    uint64_t per = tile32k_layer_bytes(fmt, elems);
    int8_t *trits;
    memset(st, 0, sizeof(*st));
    st->fmt = fmt;
    st->layers = layers;
    st->elems = elems;
    st->total = per * (uint64_t)layers;
    st->blob = (uint8_t *)calloc((size_t)(st->total ? st->total : 1), 1);
    st->off = (uint32_t *)calloc(layers ? layers : 1, sizeof(uint32_t));
    st->scales = (float *)calloc(layers ? layers : 1, sizeof(float));
    trits = (int8_t *)malloc(elems ? elems : 1);
    if (!st->blob || !st->off || !st->scales || !trits) {
        free(trits);
        return -1;
    }
    for (L = 0; L < layers; ++L) {
        uint8_t *p = st->blob + per * (uint64_t)L;
        uint32_t i;
        float sc;
        tile32k_fill_trits(trits, elems, 0xC0FFEEu + L * 17u);
        sc = absmean_scale(trits, elems);
        st->off[L] = (uint32_t)(per * (uint64_t)L);
        st->scales[L] = sc;
        if (fmt == TILE32K_FMT_FP32) {
            for (i = 0; i < elems; ++i) store_f32(p + (size_t)i * 4u, (float)trits[i]);
        } else if (fmt == TILE32K_FMT_FP16) {
            for (i = 0; i < elems; ++i) store_u16(p + (size_t)i * 2u, tile32k_f32_to_f16_small((float)trits[i]));
        } else if (fmt == TILE32K_FMT_INT8) {
            for (i = 0; i < elems; ++i) p[i] = (uint8_t)trits[i];
            store_f32(p + elems, sc);
        } else if (fmt == TILE32K_FMT_I2S) {
            uint32_t packed = (elems + 3u) / 4u;
            tile32k_pack_gaia(trits, elems, p);
            store_f32(p + packed, sc);
        }
    }
    free(trits);
    return 0;
}

static void stack_free(stack_t *st) {
    free(st->blob);
    free(st->off);
    free(st->scales);
    memset(st, 0, sizeof(*st));
}

/* Decode one layer and accumulate position-weighted trit sum.
 * Weighting makes the checksum order-sensitive. Integer arithmetic so
 * x86_64 and aarch64 agree exactly. */
static int64_t layer_accum(const stack_t *st, uint32_t L) {
    const uint8_t *p = st->blob + st->off[L];
    uint32_t i;
    int64_t acc = 0;
    uint32_t elems = st->elems;
    if (st->fmt == TILE32K_FMT_FP32) {
        for (i = 0; i < elems; ++i) {
            float v = load_f32(p + (size_t)i * 4u);
            int t = (v > 0.5f) ? 1 : (v < -0.5f ? -1 : 0);
            acc += (int64_t)t * (int64_t)(i + 1u);
        }
    } else if (st->fmt == TILE32K_FMT_FP16) {
        for (i = 0; i < elems; ++i) {
            float v = tile32k_f16_to_f32(load_u16(p + (size_t)i * 2u));
            int t = (v > 0.5f) ? 1 : (v < -0.5f ? -1 : 0);
            acc += (int64_t)t * (int64_t)(i + 1u);
        }
    } else if (st->fmt == TILE32K_FMT_INT8) {
        for (i = 0; i < elems; ++i) {
            int t = (int)(int8_t)p[i];
            acc += (int64_t)t * (int64_t)(i + 1u);
        }
    } else {
        for (i = 0; i < elems; ++i) {
            uint8_t code = (uint8_t)((p[i >> 2] >> ((i & 3u) * 2u)) & 3u);
            int t = (code == 1u) ? 1 : (code == 2u ? -1 : 0);
            acc += (int64_t)t * (int64_t)(i + 1u);
        }
    }
    return acc;
}

static int64_t stack_checksum(const stack_t *st) {
    int64_t acc = 0;
    uint32_t L;
    for (L = 0; L < st->layers; ++L) {
        acc += layer_accum(st, L) * (int64_t)(L + 1u);
    }
    return acc;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const char *fmt_name(int fmt) {
    switch (fmt) {
    case TILE32K_FMT_FP32: return "fp32";
    case TILE32K_FMT_FP16: return "fp16";
    case TILE32K_FMT_INT8: return "int8";
    case TILE32K_FMT_I2S: return "i2s";
    default: return "?";
    }
}

/* Tile accounting for one stack of layer states.
 * fit: whole stack <= 32768
 * tiles_needed: ceil(total / 32768)
 * spill_tiles: tiles_needed - 1 if tiles_needed > 0 else 0
 * spill_bytes: max(0, total - 32768)
 * offchip_bytes: total + spill_bytes
 *   Model: every state byte is read once from off-chip into the tile budget;
 *   bytes that do not fit are spilled and read back once more.
 */
static void emit_row(int fmt, uint32_t layers, uint32_t elems, int reps) {
    stack_t st;
    uint64_t per, total, tiles, spill_tiles, spill_bytes, offchip;
    int fit;
    int64_t sum = 0;
    double t0, t1, elapsed, best;
    int r;
    uint64_t elems_done;
    if (stack_build(&st, fmt, layers, elems) != 0) {
        fprintf(stderr, "tile32k: allocation failed\n");
        exit(2);
    }
    per = tile32k_layer_bytes(fmt, elems);
    total = st.total;
    fit = total <= (uint64_t)TILE32K_BYTES;
    tiles = (total + TILE32K_BYTES - 1u) / TILE32K_BYTES;
    if (total == 0) tiles = 0;
    spill_tiles = tiles > 0 ? tiles - 1u : 0u;
    spill_bytes = total > TILE32K_BYTES ? total - TILE32K_BYTES : 0u;
    offchip = total + spill_bytes;

    /* warmup */
    sum = stack_checksum(&st);
    best = 1e300;
    {
        int inner = 8;
        for (r = 0; r < reps; ++r) {
            int k;
            t0 = now_sec();
            for (k = 0; k < inner; ++k) sum += stack_checksum(&st);
            t1 = now_sec();
            elapsed = (t1 - t0) / (double)inner;
            if (elapsed < best) best = elapsed;
        }
    }
    /* recompute clean checksum (xor loop mixes it) */
    sum = stack_checksum(&st);
    elems_done = (uint64_t)layers * (uint64_t)elems;
    {
        double ms = best * 1000.0;
        double tiles_d = tiles ? (double)tiles : 1.0;
        double ms_per_tile = ms / tiles_d;
        double ops = (double)elems_done;
        double ops_s = best > 0.0 ? ops / best : 0.0;
        printf("{\"fmt\":\"%s\",\"layers\":%u,\"elems_per_layer\":%u,"
               "\"layer_bytes\":%llu,\"total_bytes\":%llu,\"tile_bytes\":%u,"
               "\"fit\":%s,\"tiles_needed\":%llu,\"spill_tiles\":%llu,"
               "\"spill_bytes\":%llu,\"offchip_bytes\":%llu,"
               "\"checksum\":%lld,\"ms_pass\":%.6f,\"ms_per_tile\":%.6f,"
               "\"ops\":%llu,\"ops_per_s\":%.3f}\n",
               fmt_name(fmt), layers, elems,
               (unsigned long long)per, (unsigned long long)total, TILE32K_BYTES,
               fit ? "true" : "false",
               (unsigned long long)tiles, (unsigned long long)spill_tiles,
               (unsigned long long)spill_bytes, (unsigned long long)offchip,
               (long long)sum, ms, ms_per_tile,
               (unsigned long long)elems_done, ops_s);
    }
    stack_free(&st);
}

static int cmd_bench(uint32_t elems, int reps) {
    static const uint32_t layers_list[] = {8u, 16u, 32u, 64u};
    int f;
    size_t li;
    if (reps < 1) reps = 1;
    for (f = 0; f < TILE32K_NFMT; ++f) {
        for (li = 0; li < sizeof(layers_list) / sizeof(layers_list[0]); ++li) {
            emit_row(f, layers_list[li], elems, reps);
        }
    }
    return 0;
}

static int cmd_check(void) {
    int8_t trits[16];
    int8_t back[16];
    uint8_t packed[4];
    uint32_t i;
    tile32k_fill_trits(trits, 16, 7);
    tile32k_pack_gaia(trits, 16, packed);
    tile32k_unpack_gaia(packed, 16, back);
    for (i = 0; i < 16; ++i) {
        if (trits[i] != back[i]) {
            fprintf(stderr, "tile32k: pack roundtrip mismatch at %u\n", i);
            return 1;
        }
    }
    /* known gaia codes: 0, +1, -1, 0 -> 00, 01, 10, 00 = 0x04? LSB first:
       bits 0-1: 00, bits 2-3: 01, bits 4-5: 10, bits 6-7: 00
       = 0 | (1<<2) | (2<<4) | 0 = 4 + 32 = 36 = 0x24 */
    {
        int8_t k[4] = {0, 1, -1, 0};
        uint8_t b = 0;
        tile32k_pack_gaia(k, 4, &b);
        if (b != 0x24u) {
            fprintf(stderr, "tile32k: gaia code mismatch got 0x%02x\n", b);
            return 1;
        }
    }
    if (tile32k_layer_bytes(TILE32K_FMT_I2S, 4096) != 1024u + 4u) return 1;
    if (tile32k_layer_bytes(TILE32K_FMT_FP32, 4096) != 16384u) return 1;
    printf("{\"selfcheck\":true,\"tile_bytes\":%u}\n", TILE32K_BYTES);
    return 0;
}

int main(int argc, char **argv) {
    uint32_t elems = 4096;
    int reps = 5;
    int i;
    const char *cmd = "bench";
    if (argc > 1) cmd = argv[1];
    for (i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--elems") == 0 && i + 1 < argc) elems = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = atoi(argv[++i]);
        else {
            fprintf(stderr, "tile32k: unknown arg %s\n", argv[i]);
            return 2;
        }
    }
    if (strcmp(cmd, "bench") == 0) return cmd_bench(elems, reps);
    if (strcmp(cmd, "check") == 0) return cmd_check();
    fprintf(stderr, "usage: tile32k bench|check [--elems N] [--reps N]\n");
    return 2;
}
