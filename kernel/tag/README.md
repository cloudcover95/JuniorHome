# kernel/tag — JuniorHome tag convergence

<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 JuniorCloud LLC (cloudcover95). -->

One tag function for new work, legacy forms verified forever.
Codified from the SHA_ARCHITECTURE126 census (JuniorHome main
`23d6d8e`): 2,915 Python files, 1,571 mentioning sha256, 1,809
truncated-tag sites storing 16-hex as identity, and
`canonical_close` defined at 15 sites in 4 incompatible
constructions.

## Canonical form (new seals)

```
canonical_json(body) = json.dumps(body, sort_keys=True, separators=(",", ":"))
close_256  = sha256(prev_256 | canonical_json(body))   full 64-hex, stored
alias16    = close_256[:16]                            display/index only
arc_key_16 = sha256(canonical_json(body))[:16]         content address
```

- `sha_tag.py` — the unified form plus verbatim legacy verifiers.
- `tag_tools.py` — read-only verification surface (`tag_close`,
  `tag_verify`, `legacy_verify`, `tag_status`), MCP-shaped
  descriptors, `write_tools = []`. trit_mcp registers these
  read-only; nothing here writes.
- `capability_probe.py` — crash-safe native capability probing:
  safe FFI/filesystem/platform checks before any native library
  load; absent capability is a labelled skip, never a crash.

## Rules

1. **close_256 is the only chain identity**, stored full 64-hex.
2. **alias16 is display-only** and is never accepted where a
   prev/chain identity is required (fail-closed).
3. **No wall-clock field inside a sealed body**, at any depth.
   Deterministic reruns reproduce closes exactly.
4. **arc_key_16 (content) is distinct from close_256
   (position).** Same body, same arc key, different close per
   chain.
5. **Existing chains verify under their legacy form forever.**
   History is never rewritten or re-sealed. Convergence is
   additive: new seals use the unified form; verifiers dispatch
   on the recorded form.
6. **Seals cover parsed core / manifest content**, not volatile
   repo state that moves every commit.
7. I2_S / base243 / route_key are routing math, never keys or
   chain addresses.

## Legacy forms (verification only)

All truncated to 16 hex. Identical (prev, pack, note) yields 4
distinct closes; a chain sealed under one form fails verification
under every other (18 of 20 cross directions; A-bytes and D
coincide on valid hex by accident of the decode).

| Form | Construction | Definition sites (census) |
|---|---|---|
| A-bytes | `sha256(prev.encode ‖ pack_bytes ‖ text.encode)` | 6: trit_mcp/gaia_receipt_emitter, ports/landsea_bridge, ports/i2sd_home_hook_acceptance, trit_mcp/kernels/triton_i2s_gemv, cad/deck_dfm_gate, bench/landsea/receipts |
| A-str | `sha256((prev ‖ pack_str ‖ text).encode)` | 4: src/juniorctl_recursive_pin, ports/ui_live_connectivity, ports/mcp_os_mce_rail, ports/compute_env |
| B | `sha256(prev ‖ "\|\|" ‖ pack ‖ "\|\|" ‖ note)` | 2: kernel/registry/pin_state, kernel/engines/carrier_layer |
| C | `sha256(f"{prev}\|{pack}\|{note}")` | 2: ports/osai/juniorllm/engine, ports/goldend_agi_workflow (+ kernel/ledgers `_close`, which also stores full hex) |
| D | gaia_bus: `prev.encode ‖ bytes.fromhex(pack_hex)` (silent str fallback) `‖ note.encode` | 1: brain/gaia_bus (93 importers — de facto standard nobody chose) |

Already-correct surfaces stay untouched: the tritpack `.tpk`
binary sha256 trailer, identity_binding's full seal + alias,
image-builder sha256sums sidecars, and the pack chain's stored
close_256.

## Convergence order (file by file, additive)

Each step keeps legacy bytes identical for existing chains; new
seals move to the unified form; definition sites collapse into
imports of `kernel.tag.sha_tag` one at a time.

1. `kernel/tag/sha_tag.py` + `capability_probe.py` — landed.
2. `kernel/tag/tag_tools.py` read-only surface — this slice.
3. trit_mcp gaia receipt emitter: new receipts carry close_256
   (full stored, alias carried) alongside the legacy close;
   existing receipt chains keep verifying under variant A.
4. trit_mcp registers `tag_verify` / `tag_close` read-only from
   the descriptors in `tag_tools.py`.
5. Form parameters with legacy defaults at the 15 definition
   sites, highest import gravity first: brain/gaia_bus (D),
   kernel/registry/pin_state (B), then A-bytes, A-str, C sites
   as listed above.
6. kernel/ledgers pool: new rows seal unified; legacy rows
   verify as variant C; arc_key spelling converges to compact
   separators for new rows only.
7. Fleet bundle: bundle close chains over full `bundle_sha256`,
   not the 16-hex prefix; verification dispatches per recorded
   form so old bundles still import.
8. Image seals move onto parsed-core / manifest content to end
   reseal churn.
9. Remaining definition sites become imports; the census count
   of local `canonical_close` definitions goes to zero.

Protocol goldend-osai-omega/1, rate 0.05, loopback 127.0.0.1;
flags mint/socket/fetch/model_pull/ue5_launch/ml_kem/train all
false. MIT.
