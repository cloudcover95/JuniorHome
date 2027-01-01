# rooms246 — palace rooms + SceneForge maps

Test bench codifying optimized develops of rooms in palace
bounds and generative SceneForge maps. Stage246, staged only.

- Palace wing/hall/room (wings = 6 planes), hard bounds:
  inside map with wall margin, min size 3, capacity <= area,
  1-cell gap; overlap / out-of-bounds held, never trimmed.
- Seeded LCG placement, bounded attempts (64 candidate),
  unplaced rooms counted held; L-corridors center to center,
  door cells counted; occupancy row bitmasks, popcount areas.
- SceneForge structured box ops milli-mm out; emit only,
  apply=false, render_claim=false, host never imports bpy;
  operator Blender worker separate, phase0 GLB unproven.
- Steps place -> carve -> score -> decide -> record, pure,
  tuple work; summary close=None not a record; seal once.
- Room vec dim64 geometry buckets, scorer 11dot-9ham
  gate-320 tie photon-held, present_mask absent null,
  Gaia I2_S 0x24 internal / MS 0x49 export-labelled,
  vote_mask pore candidate deny=held not wired.
- Float/bool refused in; booleans record boundary only.
  JUNIOR_SVD=0, flags false sealed, train=false,
  weights absent, synthetic bench labelled, no render or
  accuracy claim. AS IS, not responsible.
