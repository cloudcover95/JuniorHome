# opt — glass efficiencies

Mask-native glass219. Same summary body, seal and
counts; close parity is the proof, timing is
bench-measured per host, never sealed.

- pos/neg 64-bit masks primary; no vec or 768 cell
  dicts on the summary path, O(planes) memory.
- Score `11*dot-9*ham_L1` gate-320 tie photon-held
  by `bit_count` arithmetic, no dim64 loop. Ham:
  one-zero counts 1, opposite counts 2.
- Reflect folds are index-XOR mask permutations by
  block swaps; rot90/transpose use lazy byte-chunk
  tables, 8 lookups per mask; invert swaps masks.
- Pack/unpack Gaia I2_S `0x24` internal, MS `0x49`
  export-only labelled, via byte-spread table,
  8 words per row. Code-3 refused.
- Shells, octants and plane×octant UI nodes are
  popcount intersections; absent plane never a
  measured zero, denominators fixed (768, fold 27).
- Cells remain a lazy generator, O(1) memory,
  glass219 cell dicts on demand only.

Integer only, float refused. `JUNIOR_SVD=0`: no SVD,
no linalg, no numpy/torch/mlx. Flags false sealed
incl. etch/laser/train, analogue_only=true,
hardware absent, weights absent, goldend bench not
trained/future-proof. Pore fold counts candidate,
not wired. MIT, AS IS, not responsible: verify
independently; if unsure, do not run.
