# globe — local globe, SwiftUI rails

JuniorHome slot1. Open source, no personal data:
operator layers live in local files on the operator
device only; this repo ships engine + view, zero places.

- Core `globe/globe.py`: integer `lat_e6/lon_e6` records,
  names stripped, KML local parse only, cell branch
  density/centroid/kinds/leaf cap, orthographic milli
  node payload `globe/1`, multi-layer `layers()` with
  generic layer ids (`layer_a`, …) — display names,
  list links, counts of personal lists never enter
  payload, receipt, or repo.
- SwiftUI `SwiftApp/Sources/Globe/GlobeView.swift`:
  Canvas orthographic render, drag rotate, layer toggles,
  empty state labelled. No MapKit, no tiles, no
  CoreLocation, no network, no account.
- Import is operator-side: export a list to a local
  KML/JSON file, feed records to `layers()`, hand the
  payload to `GlobeLayersView`. A shared list link is
  never fetched (`fetch=false` sealed).
- Gate-320 tie photon-held, Flagstaff 6-vote pore,
  flags false sealed incl. fetch/tiles, JUNIOR_SVD=0,
  train=false, weights absent, goldend slot28 protocol
  consumed not forked, registry 28/22.

## Compliance / licensing — not responsible
MIT, "AS IS", no warranty. Operator solely responsible
for place data imported, privacy, and any use. Verify
independently; if unsure, do not import.
