# Trit Distance — Preferred Formula & Measured Substrate

Protocol: `goldend-osai-omega/1`  
Rate 0.05 · mint false · socket false · model_pull false · bind 127.0.0.1

## Preferred retrieval distance (canonical for OSai / Flagstaff / production_cycle / goldend)

**Signed Ternary Tanimoto** (exact integer, zero floats):

$$
J = \frac{a - d}{E_q + E_r - a - d} \in [-1, 1]
$$

where
- $a$ = count of positions where both trits are equal and non-zero
- $d$ = count of positions where trits are opposite and non-zero
- $E_q, E_r$ = nonzero counts (energies)
- $U = E_q + E_r - a - d$ = active support union

**Rank by cross-multiply** (avoids division):
`dot1 * U2 > dot2 * U1`

Same two `vcntq_u8` / popcount operations as the legacy path. Scale-invariant. Removes sparse-disjoint false positives and energy/density bias.

## Legacy key (receipt back-compat only)

$$
key = 11 \cdot dot - 9 \cdot ham_{L1} = 29a - 11d - 9(E_q + E_r)
$$

Gate historically held at $-320$ @ dim64. Energy-bound prune still zero-FN on pure path. Do **not** use for new semantic search or goldend gates.

## Measured substrate (Apple M4, worktree 5c93869+)

| Metric | Value |
|---|---|
| Full scan 5 445 × 64 | **17.4 µs** (77.8× vs L0) |
| argmax | **13.6 µs** (68×) |
| Sustained 60 s battery | **335.9 M rows/s**, **21.5 ternary GOPS** |
| Throttle ratio (battery) | 0.9886 |
| Peak RSS | 23.8 MiB |
| Block-adaptive bpw | 1.3947 (−30.26 % vs I2_S) |
| Dict-marshaling tax inside scan_horizon | ≈10.6× |

These numbers are **fact** (measured on device). All other claims are modelled.

## Integration notes

- `junior_absmean` (Winsor-P95) remains the locked quantizer.
- T0 pure-Python path is the portable reference (see `docs/TRITPACK.md`).
- T1/T2 acceleration lives in `kernel/trit_mcp/` (C11 + NEON / SWAR / Triton).
- Reject-not-repair for any non-trit / non-finite / corrupt payload.
- Packed trits are never a crypto key, address, or nonce.

Additive only. Never delete. Never force-push.
