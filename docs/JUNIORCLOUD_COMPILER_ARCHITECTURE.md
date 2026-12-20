# JuniorCloud SDK Compiler Architecture

Protocol: goldend-osai-omega/1

## Design process (scientific method applied)

1. **Observe** — Home workflows, formulated weights, tritvec inserts, and goldend-osai receipts are currently Python-orchestrated.
2. **Hypothesize** — A small, explicit compiler can lower those high-level descriptions into trit-kernel / tritvec operations with measurable gains in determinism and (where relevant) throughput, while keeping iteration speed high at the scripting layer.
3. **Experiment** — Phase-0 fixtures compare scripted vs compiled paths on bit-exactness, receipt close stability, and latency for batch-1 GEMV-style ops.
4. **Measure** — Record closes, error bounds, and wall time in the Gaia mesh.
5. **Iterate** — Only promote a lowering once the phase-0 gate passes.

## Why a compiler here

Modern AI stacks hide compiler infrastructure (MLIR, XLA, NVCC) behind clean APIs. JuniorCloud does the same at a smaller, local scale:

- High-level: Home module workflows, pin-driven envelopes, formulated weights, Obsidian notes.
- Mid-level: tritvec compiler specs, quantization choice, goldend-osai receipts.
- Low-level: trit MCP kernel (C11/NEON/SWAR), I2_S packs, stdio JSON-RPC.

Scripting stays for fast iteration. Compilation is used where determinism, auditability, or batch-1 throughput matter.

## Compiler stages

| Stage | Input | Output | Gate |
|-------|-------|--------|------|
| **Parse** | Workflow JSON / pin / formulated weights | Typed IR (layers, vectors, quant, runtime) | Schema valid |
| **Quantize** | Float or already-trit weights | I2_S packs + scales | Error bound recorded |
| **Index** | Trit vectors + meta | Tritvec index entries | Insert receipt |
| **Lower** | Typed IR | Trit-kernel op sequence (GEMV, pack, search) | Bit-exact vs Python T0 |
| **Emit** | Op sequence | Local envelope + Gaia receipt | Close matches fixture |

## IR sketch

```json
{
  "ir_version": 1,
  "name": "user_notes_retriever",
  "quant": "winsor_p95",
  "layers": [{"op": "i2s_gemv", "in": 64, "out": 128}],
  "vectors": [{"id": "...", "hex": "..."}],
  "backend": "junior_trit_mcp",
  "model_pull": false
}
```

## Integration points

- **Trit kernel** — lowering target for GEMV and pack ops. Existing NEON/SWAR path remains the runtime.
- **Tritvec** — index and search are first-class ops in the IR.
- **Goldend-osai-LLM-omega-terraform** — every successful emit produces a receipt; phase-0 fixtures live in the terraform training layout.
- **Home module workflows** — the six runtimes (vault, media, notes, stock, cad, os) can request a compile; the compiler writes the envelope and returns a close.

## Scripting vs compilation

- Scripting (Python T0 / harness) — default for development, ablations, and one-off notes.
- Compilation (this pipeline) — used when the same workflow will be invoked repeatedly, must be bit-exact across agents, or benefits from the C kernel.
- Both paths must produce identical I2_S packs and the same receipt close on the phase-0 fixture.

## Constraints

- No model pull.
- Loopback / stdio only.
- Additive. Existing kernels and gates are not replaced; they are the lowering target.
- Larger training remains operator-gated.
