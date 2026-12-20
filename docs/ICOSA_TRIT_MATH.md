# Icosahedron Golden-Rectangle Trit-Pack Inference

Protocol: goldend-osai-omega/1

Reference: three orthogonal 1×Φ rectangles generate the 12 vertices of a regular icosahedron. A 120° rotation about a 3-fold axis cycles the rectangles (symmetry of the solid).

## Module

`kernel/math/icosa_trit.py`

- `golden_rectangles()` — the three orthogonal rectangles
- `rotate_3fold(p, turns)` — 120° cycle
- `icosa_trit_pack(turns)` — rotate then Winsor-P95 → I2_S
- `cycle_signature()` — full 3-cycle packed

## Bench

`kernel/bench/icosa_trit_bench.py`

- Runs the 3-cycle pack
- Calls the training phase gate (phase 0 local)
- Emits a Gaia receipt and appends to `~/.juniorhome/gaia_mesh/icosa_trit_bench.jsonl`
- JuniorHome nodes can monitor the log or the receipt close

Local only. No model pull. Rate 0.05, mint/socket/model_pull false.
