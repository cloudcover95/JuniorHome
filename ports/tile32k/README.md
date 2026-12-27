# ports/tile32k

Protocol: goldend-osai-omega/1
Privilege: pure user-space (ring 3). No kernel module, no BIOS boundary, no socket.

This module measures a software 32 KiB tile budget (32768 bytes) for layer state stored as FP32, FP16, INT8, or gaia I2_S (2-bit, 4 trits/byte, plus one float32 AbsMean scale per layer). It also flips a deterministic parameter-scale profile: 6m, 4b, 12b, 24b, 24b+.

It does not program GPU tile memory. The 32 KiB figure is the hard limit named for the image-compiler / tile-memory comparison. All code here runs in user space.

## Commands

From the JuniorHome repo root:

    python3 ports/tile32k/tile32k.py selftest
    python3 ports/tile32k/tile32k.py bench --elems 4096 --reps 5
    python3 ports/tile32k/tile32k.py profiles
    python3 ports/tile32k/tile32k.py flip --scale 4b --rail both
    python3 ports/tile32k/tests/test_tile32k.py

The C99 binary is built into a temporary file and removed. Do not commit binaries.

## Accounting

One layer state is elems_per_layer values (default 4096), filled with a deterministic LCG of trits in {-1, 0, +1}.

| format | bytes per layer |
| --- | --- |
| fp32 | elems * 4 |
| fp16 | elems * 2 |
| int8 | elems + 4 byte scale |
| i2s | ceil(elems / 4) + 4 byte AbsMean scale |

- fit: total stack bytes <= 32768
- tiles_needed: ceil(total_bytes / 32768)
- spill_tiles: tiles_needed - 1
- spill_bytes: max(0, total_bytes - 32768)
- offchip_bytes: total_bytes + spill_bytes (one read of the stack, plus one extra read of the spilled tail)

Packed I2_S is 16x denser than FP32 before the scale word, about 15.94x with one scale per 4096-element layer. The ~20x figure is the information ratio 32 / log2(3) = 20.1897, not the packed-byte ratio.

## Scale profiles

Shapes are local definitions, not downloaded models. Parameter counts follow ports/fwd/ref.py ModelConfig.param_count: embeddings, final norm, and per layer two norms plus wq, wk, wv, wo, gate, up, down.

Linear weights are counted as I2_S. Embeddings and norms stay FP32 in the mixed footprint.

KV tokens in one tile is how many tokens of K and V, across every layer, fit in 32768 bytes.

## Rails

flip attaches the selected profile to:

- the LLM rail: ports/goldend_local_infer.py, imported read-only
- the web3node rail: presence of web3node/trit_cache.py and web3node/compute_profiles.py

memsys: stdlib reimplementation of JuniorMemSys-Suite bit-drift, mean(|sign_a - sign_b| / 2), with zero mapped to -1.

JuniorFetch: in-memory chunk index using the same 800/120 window as kernel/engines/fetch_adapter.chunk_text. No disk write under the home directory.

Config: tile32k.conf. bind=127.0.0.1, rate=0.05, mint=false, socket=false, model_pull=false.
