# Goldend MLIR-Style Dialects

Protocol: goldend-osai-omega/1

## Why dialects

The stack already has a kinship engine (parametric degree/removal) that resolves arbitrary relations from a single homogeneous structure instead of one file per cousin type. Dialects do the same for compute:

- One identity for an operation
- Multiple legal lowerings
- Cross-compatible across Home workflows, tritvec, and the trit kernel

## Dialect stack

| Dialect | Level | Owns |
|---------|-------|------|
| `goldend` | Protocol | Receipts, closes, rate, mint/socket/model_pull flags, Flagstaff votes |
| `home` | Workflow | Six runtimes (vault/media/notes/stock/cad/os), pin-driven envelopes, Obsidian groups |
| `tritvec` | Data | I2_S vector insert, index, Hamming search |
| `trit` | Compute | `i2s_gemv`, `i2s_pack`, `winsor_p95`, per-channel / group-wise quant |
| `osai` | Audit | Canonical close, chain verification, phase-0 fixtures |

## Homogeneous identity

Every op carries a stable identity triple:

```
(dialect, op_name, signature_hash)
```

- `signature_hash` is computed from operand types + attributes (not from the lowering).
- The same identity can lower to Python T0, C11/NEON, or a future backend.
- Kinship-style: two ops are "related" if their identities match or if one is a declared refinement of the other (e.g. `trit.i2s_gemv` refines `home.infer`).

This is the agnostic characteristic: the identity does not encode the backend.

## Example ops

```
goldend.receipt {close, note, rate=0.05, mint=false}
home.workflow {runtime="notes", pin="..."}
home.infer {envelope_id}
tritvec.insert {vec, meta}
tritvec.search {query, k}
trit.i2s_pack {values} -> i2s
trit.i2s_gemv {a: i2s, x: f32} -> f32
osai.close {prev, pack, text} -> close16
```

## Lowering rules (phase-0)

1. `home.infer` → `trit.i2s_gemv` sequence (from compiled envelope)
2. `trit.i2s_pack` → existing Winsor-P95 → I2_S path
3. `tritvec.search` → tritvec index Hamming
4. Any successful lowering emits `goldend.receipt` + `osai.close`

Bit-exactness gate: Python T0 and C kernel must produce the same I2_S and the same close on the phase-0 fixture.

## Animal-kingdom note

The parametric kinship engine showed that a single homogeneous resolver could replace dozens of near-identical cousin files. Dialects apply the same idea to ops: one identity, many legal lowerings, no per-backend duplication of the high-level meaning.

## Constraints

- model_pull: false
- loopback / stdio only
- Additive. Existing kernels remain the concrete lowering target.
