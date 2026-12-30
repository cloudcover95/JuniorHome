# JuniorHome compiled desktop UI — modern pair

Two compiled pages + shared kernel, zero CDN (vendor assets are
the in-tree local Tailwind-compiled CSS and the local Canvas2D
THREE replacement, both MIT, labelled in-file):

- architecture.html — Production Linux OS x Tanimoto integration
  (L0-L5 layers, STARS wireframe canvas, parity_tanimoto120 proof).
- desktop.html — 15-module desktop grid, loopback /api/*/status
  live reads with compiled pack118 fallback state.
- options.js — Shared Kernel / Infrastructure: end-user options
  store (theme system/light/dark, accent, contrast, density,
  reduced motion, font scale), localStorage persistence
  (jc-options-v1), reactive CustomEvent, reset path.
- settings.js — Interaction Layer: settings panel surfacing every
  option; no domain logic in presentation.
- vendor/jc-tailwind.css, vendor/jc-three.js — local compiled
  assets; JC_THREE_LOCAL renderer is Canvas2D, no WebGL, labelled.

Layer map (modernization contract): Presentation = the two HTML
pages + tokens; Interaction = settings.js + desktop fetch glue;
Domain = goldend proof/registry invariants the pages state;
Infrastructure = options.js; Shared Kernel = vendor + options.
WCAG: focus-visible rings, aria labels, reduced-motion honoured.
Protocol goldend-osai-omega/1 rate 0.05 loopback, JUNIOR_SVD=0.

## Full build-out (2026-12-30)
- rails.js — Domain Layer data: 8 JuniorMCE rails (filters,
  temporals, actives, packers, converters, harness/MCP,
  pipelines/GEP, receipts) + all 28 registry modules with
  slot/plane/pin + pure search/byPlane resolvers.
- app.js — Interaction Layer: tab controller (Modules / Rails /
  Sub-index), plane filter, live search, per-module Refresh
  status buttons (loopback /api/*/status, compiled fallback in
  file mode), A-Z sub-index with jump-to-module, command palette
  (Ctrl+K, Esc closes) with 11 commands, Alt+1/2/3 tab hooks.
- desktop.html — hosts the tabs, palette dialog, filter/search
  controls and aria-live module count.

## Deck build-out (2026-12-30)
Modernized against JuniorDeck last commits (.trit/pin_core.toml
d9f4192, .trit/mcp.toml d1fbe05) and the FieldCore x StoneField
rail. Desktop gains a fourth tab, Deck, with three sub-layers:
Capability schematic and Geode pinout (the landed SVGs, committed
under assets/), and Pin core (rails.js pinout domain data: RP2040
GPIO 0-29 map, ADC knob assignments, mux/DMA facts, all flags
false, package unsynced). Architecture page embeds the Geode
schematic in its L3 section. Alt+4 opens the Deck tab; three new
palette commands jump to each sub-layer.

## Local Models tab (2026-12-30)
Fifth tab (Alt+5): local model array (JuniorLLM-Trit-3B blueprint
schematic committed under assets/, BitNet 4B config, measured STE
small model, JEPA lambda0.5 candidate — every figure labelled
blueprint/reported/measured/candidate), injections list (Tracks
A/B/C, SceneForge generator injection, GEP channels, Skill-Pin
router), data streams (corpus5445, candidate6097, WikiText shard
status, finance lake, Drive packs), and an admin panel whose hard
flags are shown locked (goldend Flagstaff receipt only) with
UI-only controls and the last pack seal readout.

## MCP / Links / Ports tab (2026-12-30)
Sixth tab (Alt+6): JuniorHome MCP x JuniorMCE surfaces (JuniorMCE
stdio, trit MCP tools with the sqlite3.h skip labelled,
github-mcp-server path drift, 2026-07-28 automation gate),
module linking admin (8 GEP/receipt links with local UI toggles;
underlying links change only via goldend receipts), and numeric
ports (I2_S, base243, F16 comparison surface, F32 scale side,
INT8 accumulator bypass, BITCOS/CSR) with bits/use/rule each.
