# Land & Sea sandbox bench
Deterministic Land/Sea agent-team bench adapted from bold-summit-wood-quiet
skills (building-games, controls, AGENTS.md) for JuniorHome. Stdlib Python,
fixed timestep 1/60, trit MCP-style tools, Goldend goldend-osai-omega/1 receipts (rate 0.05, Flagstaff 6 votes, close=sha256(prev||pack||note)[:16]), auth/db off.
- sim.py — JuniorLandTouring + SeaCraft (buoyancy/drag/current), A=left control law
- tools.py — MCP tool schema + dispatch (land_move, sea_throttle, coord_handoff…)
- receipts.py — hash-chained receipts, canonical I2_S trit packing
- bench.py — control self-test, determinism, physics, tamper, throughput
- prompts/ — Grok Bot system prompts (Navigator, Pilot, Coordinator)
Run sandboxed: python3 -c "import sys; sys.path.insert(0,'..'); from sandbox import run_sandboxed; print(run_sandboxed(['python3','/bench/landsea/bench.py','--out','/out'],'landsea/results'))"

## Versus / co-op (versus.py)
Deterministic shoreline capture race: mirrored starts land (-20,0) / sea
(20,0), zone centre (0,-60) radius 4, sea adverse current (0.3,0), fixed
1/60, heading-error trit controllers (steer +1 = A = left). First into the
zone wins; both finishing is co-op completion. Score per team =
max(0, 1000 - capture_tick - 10 * mean_cross_track). Receipts every 60 ticks
per team plus capture; coordinator composite (`coord_versus_result`) binds
both team tips. Goldend receipts only, flags false, auth/db off.
Names: flow `landsea_trit_automation`, workflow `osai-landsea-handoff`,
server `juniormce_landsea`, pieces `piece:land-nav` / `piece:sea-pilot` /
`piece:coord-handoff`. Run: `python3 versus.py --selftest`,
`python3 tests/test_versus.py`. Also wired into bench.py as `versus` scenario.
Measured: winner land, capture ticks land 484 / sea 561, scores
513.1583 / 427.9377, chain tip bf4b1df8243e4619.

## Tournament (tournament.py)
Deterministic 9-match series: sea current 0 / 0.3 / 0.6 m/s x 3 layouts
(zone (0,-60)/(-10,-70)/(10,-50), varied start offsets). Aggregates
wins/draws, mean scores, mean capture ticks, co-op completions.
Coordinator receipt per match (`coord_tournament_match`) + series composite
(`coord_tournament_series`) binding all 9 match tips. A=left preserved.
Run: `python3 tournament.py --selftest`, `python3 tests/test_tournament.py`.
Measured: land wins 9/9, sea 0, draws 0, co-op 9/9; mean scores
land 507.871 / sea 421.9484; mean capture ticks land 489.67 / sea 566.89;
series tip a77df3894b430593, deterministic, sandboxed rc=0. Sea terminal
speed 7.88 m/s vs land 8.0 plus current cost explains the sweep — balance
lever is sea thrust/drag or head-start offsets, not controller sign.

## Land terrain/sensor/fabrication (land_terrain.py, additive)
Analytic heightfield (amp 1.2 m, wavelength 40 m; amp=0 flat), grade
resistance + traction mu in [0.35,1], A=left/dt=1/60, sensors (fwd/left/
right height, grade, mu, steep-slope range), fabrication dry-run tile plan
(hash-sealed G-code in memory, solid-raster upper-bound path/time, no
machine output). Flat reproduces versus land baseline exactly: capture
484, score 513.1583, max dev vs JuniorLandTouring 0.0. Terrain: capture 491
(+7 ticks, +0.117 s), score 506.2482 (-6.9101), mean cross-track 0.275183,
slip 0 ticks, 9 receipts verify, tip 6cbeacaf6dd0fad9, deterministic.
Fabrication 21x21 grid, 20 m @1:100: relief 21.5226 mm, 108 layers @0.2 mm,
path 453600 mm, volume 40824 mm3, est 11340 s upper bound, 327 G-code lines.
KoiRig parity vs goldend/goldend/koirig.py: dt/cap/turn/max/steer all match.
Run: `python3 land_terrain.py --selftest`, `python3 tests/test_land_terrain.py`.
Flags false, loopback 127.0.0.1, pin:probe-only, no commits, pack hold.

## Terrain MCP tools (2026-12-26 JuniorLand cycle)
`land_terrain_sensors` (read-only, current rover pose), `land_terrain_course`
(receipt binds course tip), `land_fabrication_plan` (dry-run, receipt binds
gcode sha256) wired in tools.py + mcp_tools.json (9 tools, schema-synced by
test). Bounds: amplitude 0..3, wavelength 10..200, grid 2..101; NaN/out-of-
range rejected. Measured via tools: flat 484/513.1583, terrain
491/506.2482 tip 6cbeacaf6dd0fad9, fabrication 108 layers dry-run.
KoiRig parity now step-for-step: flat JuniorLandTouringTerrain vs Craft("land") 390-tick
mixed trit script, max dev 0.0 (was constants-only). Scorer landsea_sim seed
extended with terrain vocabulary: delta peak key -354 -> -222 (gate >=-320).
Tests: landsea 31/31. Flags false, bind 127.0.0.1, pin:probe-only, no commits.

## Sea MCP tools + KoiRig step parity (2026-12-26 JuniorSea cycle)
`sea_mission` (baseline 561/427.9377; disturbed tick180 y+0.8 vy+2.5 ->
622/365.8567, receipt binds mission tip; bounds tick 1..3600, y -3..3,
vy -6..6, NaN/bool rejected) and `sea_koirig_parity` (read-only) wired in
tools.py + mcp_tools.json (11 tools, schema-synced by test). KoiRig parity
upgraded from straight-line speed-only (stale x0.1-drag note removed) to
step-for-step: 390-tick mixed trit script (reverse/coast/steer both ways,
current (0.3,-0.1), displaced y=0.8/vy=2.5, start speed -1) SeaCraft vs
Craft("sea") max dev 0.0 across x/y/z/yaw/speed/vy; final x 11.993137
z -4.458498 yaw 1.417464 speed 0.176383. Straight 600t speed 7.867285 both,
divergence 0.0, terminal 7.880168. Versus land 484/513.1583 sea
561/427.9377; tournament land 9/9 co-op 9/9 mean 507.871/421.9484.
Scorer landsea_sim key -277 (gate >=-320). Tests: landsea 33/33, goldend
86/86. Flags false, bind 127.0.0.1, pin:probe-only, no commits.
