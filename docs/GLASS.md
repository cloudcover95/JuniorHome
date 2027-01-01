# glass — 5D Descartes folding arrays

JuniorHome slot1, goldend slot28 protocol consumed never
forked. Expands align218 (6 planes x dim64) into a 5D
logical address space. Staged candidate, nothing wired.

## Contract
- Axes: Descartes `x/y/z` (dim64 = 4x4x4 cube,
  `j = x + 4y + 16z`) x `plane`
  (os/vault/notes/media/cad/stock) x `bitplane`
  (pos/neg). 6 x 64 x 2 = 768 addresses, fixed
  denominator. Lossless: trit = pos bit - neg bit,
  `reconstruct` is the exact inverse per plane.
- Cell: 5D address, plane, x/y/z, bitplane, bit, trit,
  orientation milli `(trit+1)*500`, retardance milli
  (row mag on etched bit, else 0), radial shell `r2`
  and octant from doubled centre offsets, integer only.
- Absent plane: no cells emitted, counted against 768,
  `present_mask` bit clear. Absent is never a measured
  zero row; measured zero keeps its bit and cells.
- Folds: mirror x/y/z and bitplane per plane, plus
  plane pairs os/stock, vault/cad, notes/media. Score
  vec vs mirrored vec `11*dot - 9*ham`, gate-320, tie
  photon-held; etched/photon/passed/absent counted,
  fold denominator 27. `fold_vec` mirror-folds one
  Descartes axis to dim32 sign-sum, tie/conflict 0.
- Descartes transforms: reflect x/y/z, rot90 x/y/z,
  transpose_xy, invert. Each a column permutation
  (bijection), rot90^4 = identity, reflect/invert
  involutions. Unknown op refused.
- Packed form: 96 bytes Gaia I2_S row-major (0x24
  internal) + present_mask + mags + split_id;
  `unpack_glass` exact inverse. MS hex (0x49)
  export-only labelled.
- Duplicate/unknown plane, dim != 64, float/bool trit,
  negative mag, split mismatch, tampered row: refused.

## Globe UI learnings (212-214)
- `ui(g)`: node x branch tree over cells, dense
  aggregation plane x octant (48 nodes max), branches
  parent plane -> node, branch cells sum to cell_count.
- Nodes: density/radius/ring milli, visible/culled by
  view-axis front half, badge etched count, label
  cell+count only. Names never in payload; no personal
  data, zero tiles/CDN/network/map service.
- Focus order visible-only, density descending.
  Rails `mce:temporals`/`mce:actives` strand-qualified,
  bare `mce` refused. Pipes pack/corpus/inference/mem/
  scene/stock etch chips: inference carries fold counts
  denominator 27, others empty labelled denominator 0.
- Breadcrumb, detail, empty labelled. `apply_ui` pure
  reducer: select/clear, expand/collapse, toggle
  rail/layer, rotate view axis; invalid refused, input
  untouched.

## Honest bounds
- 5D glass here is a logical address space, not
  physical 5D optical storage. No laser, no glass
  medium, no etch: `etch`/`laser` flags false,
  `analogue_only=true`, `hardware_present=false`.
- Plane and bitplane are logical axes, not physical
  dimensions. Orientation/retardance milli are derived
  labels from trit/mag, not measured birefringence.
- Flagstaff v1-v6 carry zero plane vectors; fold
  counts are candidate pore input beside v1-v6, on
  Cloud's word, not wired.
- goldend/indexing.py plane tail diverges; rows enter
  by plane name, never position alone.

Gate-320 tie photon-held, Flagstaff deny=held, flags
false sealed, JUNIOR_SVD=0, train=false, weights absent,
goldend bench not trained/future-proof.

## Compliance / licensing — not responsible
MIT, "AS IS", no warranty. Operator solely responsible
for any wiring or deployment.
