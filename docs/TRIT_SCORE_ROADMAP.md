# Trit pack score / filter / compile roadmap

Date: 2026-12-27. Protocol: goldend-osai-omega/1. Rate 0.05. model_pull false. Bind 127.0.0.1.
Aligned to `ui/desktop.html` tokens. Additive only. No new registry slot.

## Tokens (from desktop)

| Role | Token | Hex |
|------|-------|-----|
| Base | --bg | #0c0f14 |
| Text | --text | #dce3ec |
| Accent | --cyan | #58c4dd |
| Land | --maroon / --gold | #8b2346 / #d4af37 |
| Sea | --sea-purple / --sea-violet / --sea-cyan | #7c4dff / #b78cff / #4fe3d0 |
| Pass | --emerald | #38c982 |
| Warn | --amber | #e2a44b |

## What the module does

`kernel/bench/trit_score_filter.py`

1. Score: Winsor-P95, gamma, trit {-1,0,1}, I2_S hex. Trit energy = non-zero / n.
2. Filter: keep rows whose energy is in [lo, hi]. Default 0.15–0.85. Zero-energy and saturated rows drop.
3. Compile: map domain and layer to a desktop payload. Land → maroon/gold. Sea → purple/violet/cyan. Pass → emerald. Fallback → amber.

No model pull. No C kernel. L0 always. L1 numpy optional, kept only on exact parity.

## Phases

| Phase | Work | Gate |
|-------|------|------|
| 0 | Module + selftest. Desktop token map. | PASS, close recorded. |
| 1 | Wire a read-only payload into the desktop status or a telemetry line. No HTML rewrite. | Token hex matches desktop.css root. |
| 2 | Feed land pins (Omega, EngrTools, Climbs, Drive) and the sea domain envelope through the filter. | No sea registry slot added. |
| 3 | Optional L1 path only when parity holds. | Fallback to L0 on mismatch. |
| 4 | Larger robotics data (Open X-Embodiment slices) only with operator approval. No Gemini weight pull. | model_pull remains false. |

## Constraints

- Home is not a Linux kernel tree.
- Land and Sea are not C kernels. C kernel is goldend only.
- No HID on equity. Watts unmeasured. No M4 numbers on x86 without a rerun.
- Additive only. No pin_registry.toml sea slot.

## Current closes (2026-12-27, `main` `3088698`)

`kernel/bench/trit_score_filter.py` selftest PASS on x86_64 (watts unmeasured): Land close `8328162180324b3d`, sea close `a310437101d52562`, kept 33/40 (7 dropped) for both domains. Canonical Winsor-P95 I2_S, energy-band filter 0.15-0.85 on top, chained close `sha256(prev || pack || note)[:16]`. `docs/ROADMAP.md` records the same closes.

## Pack 80 Horizon Trit-Pack Scoring, Filtering & Inference Math (2026-12-27)

Codified in `kernel/bench/horizon_trit_math.py` (pure stdlib, zero SVD, loopback `127.0.0.1`, `model_pull=false`, `watts_measured=false`, rejected-not-repaired) and wired additively into `kernel/bench/trit_score_filter.py`, `ports/compute_env.py` (`task="horizon_pack80"`), `ports/telemetry_rail.py` (`--horizon-pack80`), `ports/mcp_os_mce_rail.py` (`trinity_horizon_pack80_status`), and `GET /api/trit/horizon`:

- **Bit-plane 2-`bit_count` route key (pack76, bench close `a625c5e3b8c3ab3c`):** `route_key_planes` computes `key = 11*dot - 9*ham = 29*a - 11*d - 9*(ea + eb)` in 2 `bit_count` calls (down from 6), paired with exact energy-bound pruning (`29*min(ea, eb) - 9*(ea + eb)`, pack44 close `a45acba3fd3c442f`).
- **Pure-distance linear matrix scan (pack77, bench close `c4c02b22eb07aaed`):** `2*key = 11*eq - D` with per-coordinate table `DIST_C` and exact early-abandon lower bound `S - 11*rem_qnz` (`query_first` / `ltr` / `rtl`).
- **Across-matrix event-horizon abstention & meteor curriculum (pack79, bench close `ce40169671daa2d9`):** exact across asymmetry `D(q,r) - D(r,q) = 11*(eq - er)`; horizon radius `D_h = 11*eq - 2*g` classifying `inside` / `photon` / `escaped` with monotonic coverage-vs-accuracy abstention (`signal=0` when no row is inside); deterministic kinematic meteor weighting (`meteor_weight` 0.4963 vs full-A 0.5007 at half rows).
- **JuniorMemSys-style inference & curation (pack78, bench close `fdde8c0c0e65883d`):** `topk_exact` (v2 inline bound + 2 `bit_count`s, ~1.90x vs brute sort), greedy skip-oversize `context_pack` (+19.6% records packed), greedy `ham<=20` round-robin `curate_ham_diversity`, and exact near-dupe `delta_etch`.
- **View-space stellation filter (pack80, bench close `ee643d616abfa6f6`):** fixed view-space `stell-02-great-icosa` filter (+0.0283 over base dim32).
- **Measured negative-result guardrails (NOT wired):** no `photon_first` training (0.4078 destroys centroid), no per-row `best_of_10` or `TOP3` fold routing (0.3339 / 0.1925), no serving inference retrieval from deduped training sets (0.3688 vs 0.5209; keep curated set for training diversity only), and no general-store `delta_etch` (near-dupe clusters `ham<=20` only).

## Packs 70–84 Architecture Changelog & Pack 84 Continuation (2026-12-27)

Codified additively in `kernel/bench/horizon_trit_math.py` (`select_filter_policy`, `pack84_status`), `bench/landsea/identity.py` (`identity_v2`, `SEA_KERNEL_FILTER_DOCTRINE`), `kernel/engines/fetch_adapter.py`, and `ports/brain/memsys_palace.py`; exposed read-only via `GET /api/trit/pack84`, `GET /api/mce/land-sea/identity` (`identity_v2`), `trinity_pack84_status` MCP tool, `telemetry_rail --horizon-pack84`, and `compute_env --task horizon_pack84`.

### Bench Closes (Packs 70–84, x86_64, `watts_measured=false`)

| Pack | Scope | Close / Seal | Status |
|------|-------|--------------|--------|
| 70 | Inference & TritPack interconnect + C11 optional parity | `f8d9d1b` / `e209bd5` | live |
| 73 | `kinship16` fold audit | structural diversity prior only | honest negative for routing (0.1745 vs 0.2492) |
| 76 | 2-`bit_count` `route_key_planes` | `a625c5e3b8c3ab3c` | codified |
| 77 | Pure-distance matrix scan (`2*key = 11*eq - D`) | `c4c02b22eb07aaed` | codified |
| 78 | MemSys v2 `topk_exact`, `context_pack`, `curate_ham_diversity`, `delta_etch` | `fdde8c0c0e65883d` | codified |
| 79 | Across-matrix asymmetry, event-horizon abstention, meteor curriculum | `ce40169671daa2d9` | codified |
| 80 | View-space stellation `stell-02-great-icosa` (dim32) | `ee643d616abfa6f6` | refined by Pack 81/83 |
| 81–83 | Refined Filter Rule + dim64 stellation / meteor256 falsification | codified in `REFINED_FILTER_RULE` | dim64 = identity + horizon + soft meteor |
| 82 | Whole-word `i2s_hamming_batch` parity (`fetch_adapter`, `memsys_palace`, `i2s_protocol_opt`) | exact parity (incl. mismatched lengths) | live |
| 84 | `identity_v2()` + Sea-as-Kernel-Filter Doctrine + manifest (`base243` 1.6 bpw, 339 files, `i2s_mode=gaia`, `svd_removed=true`) | `3ec0929443d5f03b` | live |

### Pack 81 + Pack 83 Refined Filter Rule

- **Lossy / compressed input (`dim <= 32`):** symmetric transform `stell-02-great-icosa` only (the dim32 `+0.0283` gain was a pair-avg bottleneck artifact).
- **Native full-resolution input (`dim >= 64`):** `identity` + event-horizon abstention + soft all-row meteor weights.
- **Forbidden (codified as guardrails):** NEVER wire dim64 stellation routing (`stell-02` 0.4342 / `stell-01` 0.4368 < 0.5007 identity bar; horizon view-space gate0 0.6140@0.3674 < base64 0.7052@0.3053); NEVER budget-select by meteor weight (`meteor256` 0.3854 < `stride256` 0.4162); NEVER select or fold per-row by scoring key; NEVER use `kinship16` fold as a routing prior (0.1745 vs 0.2492).

### Pack 84 `identity_v2()` + Sea-as-Kernel-Filter Doctrine

- `slot=None` (`no-slot`), `pin:probe-only`, 25-module `config/pin_registry.toml` unchanged (`sea_registry_slot=false`, no slot 26).
- **Sea = main kernel filter** (`L0` stdlib canonical always + `L1` optional numpy parity-gated); **compute placement != registry governance**.
- Canonical JSON `sha256[:16]` seal with legacy `identity_seal` preserved; per-field drift across 11 fields reported and **never repaired**; 11-trit drift mask packed into 3B `I2_S` hex (**drift-state only**).

### Honest Negatives & Unmeasured Claims

| Claim / Path | Measured Verdict | Rule |
|--------------|------------------|------|
| dim64-native view-space stellation | **Falsified** (0.4342 / 0.4368 < 0.5007) | Identity on native dim64 |
| dim64 horizon view-space gate0 | **Falsified** (0.6140@0.3674 < 0.7052@0.3053) | Native dim64 identity + horizon |
| `meteor256` budget selection | **Falsified** (0.3854 < 0.4162 `stride256`) | Soft all-row meteor weights only |
| `kinship16` routing fold (Pack 73) | **Falsified** (0.1745 vs 0.2492) | Structural diversity prior only |
| 32x-at-4B speedup | **Unproven** | Do not claim as measured |
| FastTouring 1.27x / goldend NEON 87.81x | **Unmeasured on x86_64 host** | Require native ARM64/M4 rerun |

### Open Gates & Next Falsifiable Slices

- **Open gates:** JuniorMemSys clone edit; JuniorOmega e2e; deeper live seal processing; MSB handshake vs canonical `gaia` mode decision.
- **Next falsifiable slices:** (1) soft meteor-weighted native dim64 centroids vs 0.5007 identity bar; (2) C11 pure-distance block-scan parity & speedup; (3) F5 sibling-ham dedupe vs `ham<=20`; (4) const `lambda=0.5` 12-round STE+JEPA; (5) MathForge full-CE + copy-gate.

## Packs 85–90 Full-Stack x Hardware Layer Convergence (2026-12-27)

Codified additively in `kernel/c11/tritpack_pure_dist.{h,c}`, `kernel/bench/tritpack_compute_layer.py`, `kernel/bench/bench_tritpack_codify.py`, and `kernel/ui/juniorhome_tritpack_wrapper.py` (see `docs/HARDWARE_LAYER_DESIGN.md`):
- **Optional C11 L1 Accelerator:** `tp_route_key_batch_planes` (Pack 76 2-popcount 64-trit bitplane words), `tp_pure_dist_argmin_i2s` (Pack 77 query-nonzero-first `gaia_i2s` decode-skip with strict tie-keeps-first & `0b11` rejection), and `tp_pure_dist_horizon_i2s` (Pack 79 exact event-horizon scan), compiled strictly outside the repo tree (`-O2 -ffp-contract=off -std=c11 -Wall -Wextra -Werror`) with clean L0 Python fallback and `c_kernel_owner="goldend"`.
- **Slice #1 & #3 Scaffolds:** `soft_meteor_native_centroids` (native dim64 identity + soft all-row meteor weights, zero stellation routing) and `curate_training_dedupe_f5` (`retrieval_index_forbidden=True`).
- **Control-Plane & Honesty Boundary:** thread-safe mtime-keyed deep-copy cache, 25-module `pin_registry.toml` check (`slot 5 = JuniorMemSys`, 0 sea slots, `slot26 = False`), 11-trit `identity_v2` drift-only seal, and explicit `userspace_only=True`, `bios_kernel_boot=False`, `bios_kernel_v00_ready=False`, `watts_measured=False`.
- **Read-Only Hooks:** `GET /api/tritpack/hardware-layer`, `compute_env --task tritpack_hardware_layer`, `telemetry_rail --tritpack-hardware-layer`, and `trinity_hardware_layer_status` MCP tool.
