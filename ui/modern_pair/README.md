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
