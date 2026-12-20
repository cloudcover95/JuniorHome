# Tritvec DB Indexing, Compiling, Quantization & Local Model Writer

Protocol: goldend-osai-omega/1

## 1. Tritvec database & indexing

**Store** (`kernel/tritvec/db.py`)
- Append-only JSONL of I2_S hex vectors + metadata
- Local path: `~/.juniorhome/notes/quant_brain/tritvec.jsonl`

**Index** (`kernel/tritvec/index.py`)
- In-memory inverted index on meta keys
- Optional active-trit count and gamma buckets for fast filtering
- Rebuildable from the JSONL at any time

**Search**
- Meta filter first, then optional Hamming-style distance on the packed bytes (stdlib only)
- Returns ranked hits with source and close hash if present

## 2. Compiler

**`kernel/tritvec/compiler.py`**
- Input: formulated weights + selected trit vectors
- Output: local inference spec (`compiled/*.json`) that names:
  - weight envelope id
  - layer shapes
  - precision (I2_S)
  - backend (`junior_trit_mcp`)
  - vector set reference
- Spec is consumable by the existing trit MCP kernel or by a phase-0 training fixture

## 3. Adjacent quantization methods

Sitting next to the existing Winsor-P95 → trit → I2_S path:

| Method | Module | Notes |
|--------|--------|-------|
| Winsor-P95 absmean (canonical) | existing `junior_absmean` | Default. Rate 0.05 compatible. |
| Per-channel scale | `kernel/quant/per_channel.py` | One gamma per output channel. Still packs to I2_S. |
| Group-wise (block) | `kernel/quant/groupwise.py` | Fixed block size (e.g. 64). Useful for larger local envelopes. |
| Symmetric ternary clip | `kernel/quant/symmetric_clip.py` | Hard clip to {-1,0,1} before packing. Lowest error on already-sparse data. |

All methods emit I2_S. None require external libraries. Choice is recorded in the weight envelope so the compiler and kernel stay in sync.

## 4. Local edge-native model writer

**`kernel/models/local_writer.py`**

Given a user workflow (pins, formulated weights, selected vectors, quantization choice):

1. Calls `formulate` if weights are not already present
2. Selects or inserts trit vectors
3. Runs the chosen quantizer
4. Compiles the spec
5. Writes a small JuniorLLM-style local model envelope under `~/.juniorhome/notes/quant_brain/models/`
6. Appends the whole chain to the pin ledger and emits a Gaia receipt

The envelope is a JSON description + optional packed weight blobs (hex). It is not a downloaded checkpoint. It is generated on-device from the user’s workflow.

## 5. End-user workflow examples

- **Notes runtime**: user highlights text → trit vector inserted → local retrieval model envelope written
- **Stock runtime**: research signal → trit vector → small classifier envelope (paper only)
- **Training pipeline**: phase-0 fixture uses a formulated envelope + group-wise quant to verify kernel bit-exactness
- **Multi-agent**: agreement seed pins the exact weight + vector set so every local agent reconstructs the same envelope

## 6. Stack placement

- JuniorHome: formulation, tritvec DB/index, compiler, quantizers, model writer, Obsidian, Gaia
- JuniorLLM: consumes compiled envelopes for FieldCore or skill-pin decoration (optional)
- JuniorOmega: sensor/spatial vectors can be packed and inserted
- JuniorStock / web3node: research signals become indexed vectors
- Terraforms: phase-0 / small phase-1 ablations use the writer output as fixtures

## 7. Constraints

- Precision at this layer: I2_S
- model_pull: false
- Bind: 127.0.0.1 / stdio
- Larger training remains operator-gated external compute
- Additive only
