# globe UI — node x branch, rails x pipes

`globe/ui.py` turns a `globe/1` node/layers payload
(globe213) into a `globe-ui/1` element tree renderers
(SwiftUI `GlobePanelView`, deck HTML) consume directly.

- Nodes: cell id, count, density, integer radius/ring
  milli, visible/culled state, selected/expanded,
  keyboard focus order over visible nodes only,
  truncated-leaf badge. Labels are cell + count only.
- Branches: parent-cell edges aggregated over children,
  expandable rows, counts sum to payload total.
- Rails: MCE `mce:temporals` / `mce:actives` toggles,
  strand-qualified only; bare `mce` refused.
- Pipes: pack/corpus/inference/mem/scene/stock etch
  chips, etched/photon/passed/held with scored
  denominator, gate-320, tie photon-held.
- Reducer: pure `apply(state, action)` — select,
  expand/collapse, toggle rail/layer, set level,
  rotate center. Input state untouched, invalid
  actions refused, no I/O.
- Breadcrumb by level, detail element for selection,
  empty payload renders empty, labelled.

No personal data: names, list links and place names
never enter payload, panel or receipt. No fetch, no
tiles, no CDN, no map service. JuniorHome slot1 hub,
goldend slot28 protocol consumed, flags false sealed,
JUNIOR_SVD=0, train=false, weights absent.

Compliance: MIT, "AS IS", no warranty, not
responsible. Operator-local data stays on device;
verify independently before relying on any count.
