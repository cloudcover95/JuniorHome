<!-- SPDX-License-Identifier: MIT -->
# NAMING_ALIGNMENT — locked naming contracts

Codified 2026-12-30 from the naming-contract analysis across
the Matrix Mesh blueprint, NAMING.md, and brain/gaia_bus.py.
Executable registry: goldend `naming_alignment128`
(ecosystem 149). History is record; new surfaces use the
canonical forms below; migration is file by file with legacy
read-compat, never a silent flip.

## 1. Core protocol and goldend naming
- Protocol ID `goldend-osai-omega/1` (registry tag
  `proto:goldend-osai-omega-1`); loopback 127.0.0.1 only,
  rate 0.05, `junior_absmean` frozen, never renamed.
- Allowed schema URIs: `junior://osai/gaia.system`,
  `junior://osai/golden`, `junior://omega/job`.
- Canonical goldend runtime symbols: `GoldendTritBody`,
  `GoldendTritAABB`, `goldend_trit_step`,
  `libgoldend_trit_step.so`, `GoldendSimKernel`,
  `GoldendComputeBus`, `handle_goldend_sim_mcp`,
  `goldend_parity_gate.jsonl`.
- Seal/tag naming: `close_256` full 64-hex authoritative
  chain seal; `close` 16-hex display alias only, never chain
  identity; `trit256` non-cryptographic dual-tag candidate
  alongside sha256, never a silent replacement. Normalized
  close shape for new records: close + close_256 +
  audit_date + evidence label; no float, no wall-clock in
  any seal. train=false hard.

## 2. MCE (JuniorMCE) naming
- Expansion: JuniorMCE = Mesh x Compute x Envelope.
- Seven strands, always strand-qualified; bare "MCE" is
  refused; only `portal.core` writes.
- Core paths/servers: brain/mce_contract.py,
  ports/osai/mce.py, web3node/mce_node.py,
  native/jhapp/mce_screen.py; MCP server `juniormce_tripack`
  (127.0.0.1:8765/api/mcp), LandxSea candidate
  `juniormce_landsea`. Ledgers `mce_gate_ledger.jsonl`
  (LandxSea/MCE), `web3node_mce_ledger.jsonl`
  (LandxSea/W3N-MCE).
- Tri-pack casing split: Temporal workflows kebab-case
  (osai-tripack-4b, osai-landsea-handoff; durable type
  durable_mce_land_vs_sea_goldend); Activepieces
  `piece:<kebab>` (piece:junior-mce, piece:goldend-bus,
  piece:trit-pack, piece:temporal-durable, piece:land-nav,
  piece:sea-pilot, piece:coord-handoff); flows, node IDs,
  and MCP tools snake_case, no dots (osai_w3n_mce,
  4b_trit_automation, land_vs_sea_mce_goldend, ap_flow_*,
  ap_piece_*).

## 3. Chronos and the Land vs Sea partition (22-ledger Gaia Bus)
Canonical spelling is **Chronos** — not Cronus, not Chronus.
Chronos belongs to the Land kingdom:
brain_activity_ledger.jsonl (Land/Chronos, notes plane),
osai_boot_ledger.jsonl (Land/Chronos+Gaia, os plane).

| Partition | Kingdom / bridge names | Ledger bindings |
|---|---|---|
| Land (9) | Chronos, Chronos+Gaia, Gaia, Mnemosyne, Themis, Hephaestus, Envelope | brain_activity (Land/Chronos, notes), osai_boot (Land/Chronos+Gaia, os) |
| Sea (6) | Poseidon, Poseidon+Omega, Pontus, Prometheus, Hermes | web3node_gravity, juniorstock_paper_gate, stellation_sandbox, model_router, hermes_ipc |
| LandxSea bridge (7) | Olympus, Autonomy, Pipelines, MCE, W3N-MCE, Temporal, Activepieces | mce_gate (LandxSea/MCE), web3node_mce (LandxSea/W3N-MCE), temporal_durable, activepieces_flows |

Registry relation unchanged: JuniorLand slot26 / JuniorSea
slot27 / goldend slot28 pin:live; JuniorLandSea composite
slot=None probe-only. The kingdom partition is ledger
naming, not registry governance; never conflated.

### Chronus superseded alias — migration note
Chronus is a superseded alias of Chronos. The Themis->Chronus
rename (2026-12-30) is history and stays as record in prior
commits and docs. New surfaces use Chronos. Functional-id
migration (chronus_veto / COMMIT_TO_CHRONUS /
SEALED_BY_CHRONUS -> chronos forms) is its own directed
slice, file by file, with legacy read-compat for sealed
records carrying the old ids. Alias resolution must label
the supersession, never silently rewrite sealed records.
The JuniorLLM intent_router `crono_node` import mismatch is
recorded; it fixes when that tree is present, never invented.

## 4. Consensus naming
- Flagstaff 6-vote AND across the 6 planes
  os/vault/notes/media/cad/stock, fail-closed unless all
  six votes return 1.
- Vote keys: lowercase `v1_`-`v6_` canonical for
  emitter/receipt surfaces (v1_protocol_id,
  v2_rate_005, v3_safety_flags_locked,
  v4_loopback_127_only, v5_pack_bytes_valid,
  v6_structured_note). Uppercase gate keys `V1_`-`V6_`
  (V1_loopback_policy, V2_trit_pack_parity,
  V3_gravity_bound, V4_cavity_clearance,
  V5_tip_continuity, V6_compliance_paper_gate) are legacy
  read-compat: verifiers accept both casings on read,
  emitters write lowercase only; gate-side rename is a
  file-by-file slice.
- Triad consensus: stell-06 (Compound of Five Octahedra)
  consensus / mass anchor, stell-08 chiral torque,
  stell-09 cavity shear <= 0.85.
