# End-User Neural Weights + Trit Vector DB / Index / Compiler

Protocol: goldend-osai-omega/1

## Purpose

Give JuniorHome end users a local path to:

1. Formulate small neural weight envelopes (I2_S / ternary)
2. Store and index custom trit vectors
3. Compile those into a spec the existing trit MCP kernel can consume

All of this stays inside the edge-native envelope. No model pull. No external training required for the formulation step.

## Modules

| Path | Role |
|------|------|
| `kernel/weights/formulate.py` | End-user weight formulation from layers + optional pin |
| `kernel/tritvec/db.py` | Local JSONL trit vector store + simple meta search |
| `kernel/tritvec/compiler.py` | Compiles weights + vectors into a local inference spec |

## Flow

1. User (or pin-driven layer) calls `formulate(name, layers, pin=...)`.
2. Trit vectors are inserted via `insert(vec_hex, meta)`.
3. `compile_spec(weights, vectors)` produces a JSON spec under `~/.juniorhome/notes/quant_brain/compiled/`.
4. The spec can be handed to the trit MCP kernel / harness for local inference or used as a phase-0 training fixture.

## Stack integration

- JuniorHome: hub, Obsidian vault, Gaia mesh receipts, pin ledger.
- JuniorLLM: optional consumer of compiled specs for FieldCore / skill-pin decoration.
- JuniorOmega: optional spatial / sensor vectors can be packed and inserted into the tritvec DB.
- JuniorStock / web3node: research signals can be turned into trit vectors for indexing.
- Terraforms: phase-0 / small phase-1 can use formulated envelopes as ablation fixtures.

## Constraints

- Precision: I2_S only at this layer.
- Bind: 127.0.0.1 / stdio.
- model_pull: false.
- Larger training (7B–35B) remains operator-gated external compute.
- Additive only. Existing kernels and gates are unchanged.

This is the formulation and indexing surface. Actual GEMV / search still runs through the existing trit MCP kernel.
