# tritpack — standalone trit-pack compiler engine

Self-contained ternary packing compiler. **Zero dependencies** (Python 3.10+ stdlib).
Canonical semantics extracted from JuniorCloud goldend / JuniorHome (`goldend-osai-omega/1`).

This is the pure-Python **T0** path. Production kernels (C11 + ARM64 NEON, SWAR64, Triton, zero-crate Rust) live in `JuniorHome/kernel/trit_mcp/` and are parity-checked against this engine. Rate 0.05. mint/socket/model_pull/UE5/0.0.0.0 false. Loopback only.

## Formats
| format | encoding | bpw |
|---|---|---|
| `i2s_gaia` | 0→00, +1→01, −1→10, LSB-first, 4 trits/byte (`[0,1,-1,0]=0x24`) | 2.0 |
| `i2s_ms` | −1→00, 0→01, +1→10, labelled export only (`[0,1,-1,0]=0x49`) | 2.0 |
| `base243` | 5 trits/byte, MSB `acc=acc*3+(t+1)`, byte>242 corrupt | 1.6 |
| `bitcos` | nonzero bitmap + sign bits | 2−z |
| `csr_ternary` | delta-1 varint indices + sign bits (z>0.85) | variable |
| `auto` | hot→i2s_gaia; cold z≤0.375 base243, z≥0.40 bitcos (hysteresis 0.375–0.40, crossover z=0.40), z>0.85 csr | — |

**Quantizer (symbol locked):** `junior_absmean`  
Winsor-P95 → scale = mean|clipped| → threshold 0.5·scale → {-1,0,+1}.

**Scorer (legacy receipt back-compat):**  
`key = 11·dot − 9·ham_L1` = `29a − 11d − 9(E_q + E_r)`, gate −320 @ dim64.  
Energy-bound prune, zero false negatives on the pure path.

**Preferred retrieval distance (JuniorHome / OSai / Flagstaff canonical):**  
Signed Ternary Tanimoto (exact integer, same two popcounts):

$$
J = \frac{a-d}{E_q+E_r-a-d}\in[-1,1]
$$

Rank by cross-multiply (`dot1·U2 > dot2·U1`). Scale-invariant, removes sparse-disjoint false positives and energy bias of the legacy key. Use for all new semantic search / goldend / production_cycle gates.

Invalid input is **rejected, not repaired** (non-trit, non-finite, corrupt payload).  
Packed trits are never a crypto key, address, or nonce.

## Measured substrate (JuniorHome M4, worktree 5c93869+)
- 5 445 × 64 full scan: **17.4 µs** (77.8× vs L0)
- argmax: **13.6 µs** (68×)
- Sustained 60 s battery: **335.9 M rows/s**, **21.5 ternary GOPS**, throttle 0.9886, RSS 23.8 MiB
- Block-adaptive: **1.3947 bpw** (−30.26 % vs I2_S)
- Dict-marshaling remains the dominant cost inside `scan_horizon` (≈10.6×)

These numbers are fact (measured). Anything else is modelled.

## CLI
```sh
python3 -m tritpack pack weights.json -o weights.tpk          # trits or floats, auto format
python3 -m tritpack pack weights.json -o w.tpk --format base243
python3 -m tritpack verify weights.tpk
python3 -m tritpack unpack weights.tpk -o back.json
python3 -m tritpack quantize floats.json
python3 -m tritpack score a.json b.json --gate -320           # legacy key
python3 -m tritpack bench --n 100000 --rows 5445 --dim 64
```
Input: JSON list or whitespace/comma-separated numbers. Floats go through `junior_absmean` (scale stored in container header); pure {-1,0,1} ints pack as-is.

## Container `.tpk`
`TPK1` magic + u32be header length + JSON header (format/n/nnz/z/bpw/scale)  
+ payload + SHA-256(header‖payload) trailer. Deterministic for identical input.

## Library
```python
from tritpack import pack, unpack, junior_absmean, score, compile_container, parse_container
p = pack([1,0,-1,1], "auto")
assert unpack(p["data"], p["n"], p["format"], p["nnz"]) == [1,0,-1,1]
```

## Tests
```sh
python3 -m unittest discover -s tests -v
```

## Optional C11 kernels (parity source only)
`kernel/tritpack_pure_dist.{c,h}` + `kernel/star_trit_kernel.{c,h}` are the exact source copied from JuniorHome `kernel/c11/` / `trit_mcp`.  
Build check: `make kernel` (`cc -std=c11 -O2 -c`).  
No `.so` is shipped with this package; production acceleration lives in JuniorHome.

## Protocol invariants (JuniorHome / goldend)
- Protocol: `goldend-osai-omega/1`
- Rate 0.05, mint false, socket false, model_pull false, ue5_launch false
- Bind 127.0.0.1 only
- Additive only, never delete, never force-push
- Reject-not-repair, zero network, zero telemetry

MIT. No network, no telemetry, no account.
