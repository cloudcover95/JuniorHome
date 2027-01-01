# align — trit arrays x plane vectors

JuniorHome slot1, goldend slot28 protocol consumed never
forked. Follows plane217 audit: plane identity was lost at
every layer. This is the crossing shape, staged candidate,
nothing wired.

## Contract
- One array = 6 rows x dim64 = 384 trits, row-major,
  canonical plane order `os/vault/notes/media/cad/stock`.
  Column j is the same slot in every row.
- Row carries plane, vec, pos/neg masks+counts, magnitude
  milli outside the trits, `split_id`, Gaia I2_S hex
  internal, MS hex export-only labelled, `float_bytes=0`.
- Missing plane = absent placeholder, `present_mask` bit
  clear, mag 0. Absent is never a measured zero row; a
  measured zero row keeps its bit. Pair scores against an
  absent row are class `absent`, denominators stay 36.
- Duplicate plane, unknown plane, dim != 64, float/bool
  trit, negative mag, split mismatch, tampered mask/packed
  hex: refused. No silent reorder, no silent fallback.
- Packed form: 96 bytes Gaia row-major + present_mask +
  mags + split_id; `unpack_array` is the exact inverse.
  MS packed form is export-only, labelled.
- Column fold: sign of sum over present rows, tie 0;
  per-plane agreement milli vs fold, absent = null.
- Pair matrix 6x6: `11*dot - 9*ham`, gate-320, tie
  photon-held, etched/photon/passed/absent counted.
- `row_milli`: integer junior_absmean, Winsor-P95 cap,
  strict deadband, tie 0. Name never renamed.

## Divergences named, not flipped
- `goldend/indexing.py` PLANES tail is stock/cad/media
  vs canonical media/cad/stock. Remap by plane name
  (`LEGACY_TO_CANON`), never by position alone.
- corpus5445 domain is not plane; no corpus row enters an
  array without plane + split_id + mag_milli supplied.
- Flagstaff v1-v6 carry zero plane vectors;
  `present_mask` + pair counts are candidate pore input
  beside v1-v6, on Cloud's word, not wired.
- Desktop one-tab telemetry is one untagged vec; array
  rows give per-plane tagged telemetry.

Gate-320 tie photon-held, Flagstaff deny=held, flags
false sealed, JUNIOR_SVD=0, train=false, weights absent,
goldend bench not trained/future-proof.

## Compliance / licensing — not responsible
MIT, "AS IS", no warranty. Operator solely responsible
for any wiring or deployment.
