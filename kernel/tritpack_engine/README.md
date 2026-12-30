# tritpack — standalone trit-pack compiler engine

Self-contained ternary packing compiler. **Zero dependencies** (Python 3.10+ stdlib).
Extracted with canonical semantics from JuniorCloud goldend / JuniorHome.

## Formats
| format | encoding | bpw |
|---|---|---|
| `i2s_gaia` | 0→00, +1→01, −1→10, LSB-first, 4 trits/byte (`[0,1,-1,0]=0x24`) | 2.0 |
| `i2s_ms` | −1→00, 0→01, +1→10, labelled export only (`[0,1,-1,0]=0x49`) | 2.0 |
| `base243` | 5 trits/byte, MSB `acc=acc*3+(t+1)`, byte>242 corrupt | 1.6 |
| `bitcos` | nonzero bitmap + sign bits | 2−z |
| `csr_ternary` | delta-1 varint indices + sign bits (z>0.85) | variable |
| `block_adaptive` | 256-trit blocks, per-block argmin actual bytes (base243/bitcos/csr/i2s), 3B/block header | mixed-z best |
| `auto` | hot→i2s_gaia; cold z≤0.375 base243, z≥0.40 bitcos (hysteresis 0.375–0.40, crossover z=0.40), z>0.85 csr; compiles global vs block_adaptive, picks smaller payload | — |

Quantizer: `junior_absmean` (winsor-p95, scale=mean|w|, threshold 0.5·scale; symbol locked).
Scorer: `key = 11·dot − 9·ham_l1`, ham_l1=sum|x−y| (opposite-sign counts 2), gate −320 @ dim64; `ham_pos`=count(x≠y) legacy labelled only, key delta 9d. Strict unpack: exact length, zero-trit padding, canonical varints.
2-bit_count plane form `29a − 11d − 9(ea+eb)`; energy-bound prune, zero false negatives.
Invalid input is **rejected, not repaired** (non-trit, non-finite, corrupt payload).
Packed trits are never a crypto key/address/nonce.

## CLI
```sh
python3 -m tritpack pack weights.json -o weights.tpk          # trits or floats, auto format
python3 -m tritpack pack weights.json -o w.tpk --format base243
python3 -m tritpack verify weights.tpk
python3 -m tritpack unpack weights.tpk -o back.json
python3 -m tritpack quantize floats.json
python3 -m tritpack score a.json b.json --gate -320
python3 -m tritpack bench --n 100000 --rows 5445 --dim 64
python3 -m tritpack audit . --expected JuniorHome,goldend  # registry28/wire/wildcard, read-only
```
Input: JSON list or whitespace/comma-separated numbers. Floats are quantized via
`junior_absmean` (scale stored in container header); pure {-1,0,1} ints pack as-is.

## Container `.tpk`
`TPK1` magic + u32be header length + JSON header (format/n/nnz/z/bpw/scale)
+ payload + SHA-256(header‖payload) trailer. Deterministic for identical input.

## Library
```python
from tritpack import pack, unpack, junior_absmean, score, compile_container, parse_container
p = pack([1,0,-1,1], "auto"); assert unpack(p["data"], p["n"], p["format"], p["nnz"]) == [1,0,-1,1]
```

## Tests
```sh
python3 -m unittest discover -s tests -v
```

## Optional C11 kernel
`kernel/tritpack_pure_dist.{c,h}` + `kernel/star_trit_kernel.{c,h}` from JuniorHome `kernel/c11/`; star kernel v2 SWAR64 dot (2 popcounts/32 trits, 8.34× scalar measured x86, parity exact; NEON not shipped in engine; Cloud-measured M4 parity 2026-12-28 (JuniorHome main c8df301 c11_neon_swar64, L0-vs-C exact, gate-160 test-only keep -320, watts false, not Phoenix-measured); no `.so`).
Build check: `make kernel` (cc -std=c11 -O2 -c). Python path needs no compiler.

MIT. No network, no telemetry, no account.

## v1.1.0 (gemipacker116)
Block-adaptive compiler: mixed dense/sparse n=16384 → 2337B vs best-global 3124B (−25.19%); auto never pays block header when global wins. Strict codecs, ham_l1/ham_pos split, `audit` command.

## v1.2.0 (m4_bench_v2_116)
Zero-dict raw API: `scan_raw(query, rows, gate=-320, out_idx, out_key)`
caller-owned `array('i')` buffers + `argmax_raw`; parity exact vs dict
`scan()`. Motivated by Cloud-measured M4 v2 (5c93869, real 5445x64):
raw_gate 17.4us vs dicts_horizon 185-262us, dict materialization
90.6-93.2% of dict path. Gate -320 kept canonical.

## v1.3.0 (dual_parity116)
Dual-parity Tanimoto lane (parallel candidate, legacy gate −320 held):
`dual_parity_score`, `topk_tanimoto` (exact rational |J|=|dot|/U,
polarity, idx order), `scan_tanimoto_raw` zero-dict buffers,
`energy_window` zero-FN. J(−q,−r)=+J, J(q,−r)=−J, disjoint J=0
(legacy sparse 15/15 key −270 passes −320). Real corpus5445: legacy
wins noisy retrieval, bucket skip ~0 at τ≤0.5 dense — not a
replacement. `kernel/dual_parity_dim64.{c,h}` NEON 4-row vpadd
(byte-sim exact, M4 wall unmeasured) + scalar parity exact.
