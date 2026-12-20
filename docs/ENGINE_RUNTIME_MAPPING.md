# Engine Capabilities → Home Runtimes

Protocol: goldend-osai-omega/1

## Question

Does Home need new runtimes for StoneField, JCLLCDrive, JuniorFetch, JuniorPython, etc.?

## Answer

No new core runtimes. The existing six (vault, media, notes, stock, cad, os) already cover the surfaces. Harvest primitives the same way FrameForge was harvested.

## Mapping

| Engine | Repo | Maps to | Notes |
|--------|------|---------|-------|
| JuniorFetch | cloudcover95/JuniorFetch | notes + tritvec | Local offline file search / RAG. Feeds tritvec index. |
| JuniorDrive | cloudcover95/JuniorDrive | cad (optional drive module) | Robotics / driving sim / sim-to-real. Spatial constraints already live under cad. |
| JuniorPython-Suite | cloudcover95/JuniorPython-Suite | os | Local Python IDE / tool registry / agent tooling. |
| JuniorPiThon | cloudcover95/JuniorPiThon | os | Edge Python runtime (Pi / Apple Silicon). |
| FrameForge / FrameForge2D | existing | optional consumer | Primitives already harvested. |
| StoneField | not present as public repo | — | No harvest target found. |

## Why not new runtimes

- Keeps the six-runtime contract stable for harnesses, dialect lowering, and Gaia receipts.
- Avoids proliferating loopback ports and Flagstaff gates.
- Engines remain optional modules that emit into existing runtimes and the tritvec Obsidian brain.

## Optional module slots

If a capability later proves orthogonal, it can be added as an optional module under the closest runtime (e.g. `cad/drive`, `notes/fetch`, `os/python`) without becoming a seventh core runtime.
