# Golden-Rectangle Trit-Pack Cycle — Architecture & Compute Profile

Protocol: goldend-osai-omega/1

## What the 3-cycle actually is

- Fixed geometry: 12 vertices → 36 floats.
- 3-fold rotation is a coordinate permutation (x,y,z) → (y,z,x). No trig, no matrix multiply.
- Winsor-P95 → trit → I2_S is O(n) with n=36 (or a small multiple if you tile it).
- Full cycle produces three I2_S packs that are deterministically related.

## Compute / inference cost

| Operation | Cost | Notes |
|-----------|------|-------|
| Vertex generation | ~constant | 12 points from Φ |
| One 120° cycle | 12 permutations | Cheaper than a 3×3 matmul |
| Full 3-cycle + pack | ~100s of ops | Fits in L1, negligible vs any GEMV |
| Memory | 36 floats + 3 short hex strings | Tiny |

Compared with a real trit-pack GEMV (4096×11008 class), this is noise. It does not accelerate general inference. It is not a drop-in replacement for matrix multiplies.

## Where it has real utility

1. **Deterministic feature / symmetry regularizer**  
   Cheap, reproducible 3-way signature. Useful for:
   - Audit hashes (OSai / Goldend)
   - Multi-agent agreement seeds
   - Low-bit positional or cyclic embeddings that must stay bit-exact across Python/C/JS

2. **Training-pipeline probe**  
   Phase-0 / small phase-1 can use the cycle as a fixed, known-good transform to verify that a new ternary kernel or receipt chain is bit-exact. Not a training objective by itself.

3. **JuniorLLM skill-pin / kinship style use**  
   Similar to the parametric kinship engine: a small, exact, local structure you can query without external state. Can serve as a cyclic "kinship" or rotation key for local notes.

4. **Terraforms ablation marker**  
   A stable, tiny input that always produces the same three packs. Good for regression tests when you change packing or Winsor logic.

## Where it is mostly novel

- It does not reduce FLOPs of a transformer layer.
- It does not improve batch-1 GEMV throughput.
- It does not replace the existing trit MCP kernel or the privilege-split gate.
- Using it as a general "inference math" for arbitrary inputs requires an explicit mapping step you still have to design and measure.

## Recommended wiring (additive, optional)

- **OSai / Goldend**: optional cycle signature inside a receipt when you want a geometric audit field.
- **JuniorLLM**: optional cyclic key or skill-pin decoration; not on the hot path.
- **Terraforms**: phase-0 regression fixture.
- **JuniorHome**: already benched and hooked into the Obsidian `icosa/` group and Gaia mesh.

Keep it off the critical path of any latency-sensitive inference. Use it where determinism, auditability, and tiny reproducible features matter.
