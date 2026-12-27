# JuniorHome / JuniorOS roadmap after 2026-09-13 cap

## Automations (current)
ON:
- 01:00 overnight — T-slices (next T13 height)
- 19:00 — second slice if receipt >45 min old
- 16:45 daily audit
- **JuniorCloud chief weekly** Sun/Mon 17:00 MDT (`dd0b1c93`) — only weekly. Writes `docs/WEEKLY_AUDIT.md`.

PAUSED:
- 07:00, 13:00
- Friday weekly `7716afb1` (merged into chief)

Do not recreate paused slots.

## Order (do not skip)
1. **T13+** — juniorctl skill-pin height. Overnight owns this.
2. **GGUF** — operator sets JUNIOR_GGUF. Bots do not download. `web3node/probe_future.py`.
3. **i2sd userspace** — 127.0.0.1:8767. No docker.sock.
4. **Asahi MLX** — probe only from automations.
5. **UE5 launched** — `JUNIOR_UE5=1` and watts>=80. Default FrameForge2D. `os_route.launch` false until then.

## Not this roadmap
0.0.0.0 SaaS, 4B pulls, MP/KAYA, second GitHub bot user.

## Land vs Sea registry alignment (2026-12-27)
Protocol: goldend-osai-omega/1. Rate 0.05. model_pull false.

Measured on this host (`kernel/bench/registry_landsea.py`, close `666105cc49a0ada9`):
- Land 1,418,801 steps/s. Sea 1,226,580 steps/s. Both CPU-bound. Sea ~13% heavier.
- Land-side pins: JuniorOmega, JuniorEngrTools, JuniorClimbs, JuniorDrive.
- No sea-only pin. Sea is a domain engine, not a registry slot.
- Bridge pins (21) serve both. crispy-mouse stays off the equity path.

Envelope: L0 stdlib always, L1 numpy optional, L2 MLX optional, L3 C11/NEON in goldend only. Land and Sea do not own the C kernel.

Next on this track (after the order above, not instead of it):
1. Keep land-side pins on L0/L1. Do not call them C kernels.
2. Sea stays a domain engine. Do not invent a sea registry slot.
3. trit_infer steps to L3 only when goldend's C kernel is present.
4. No M4 numbers on x86 without a rerun. Watts unmeasured.

## Trit score / filter / compile (2026-12-27)

See `docs/ROBOTICS_OPEN_SOURCE_REPORT_20261227.md` and `docs/TRIT_SCORE_ROADMAP.md`.
Module: `kernel/bench/trit_score_filter.py`. Selftest PASS (canonical Winsor-P95 I2_S, 33/40 kept, 7 dropped, chained `obsidian_ledger` closes). Land close `8328162180324b3d`, sea close `a310437101d52562`.
Pin-registry production integration (25 modules, 6 runtimes, `sea_slot_present=false`): wired across `GET /api/trit/status` / `/api/trit-score/status`, `ui/desktop.html` (live + offline `file://` static snapshot), `ports/mcp_os_mce_rail.py` (`trinity_trit_score`), `ports/telemetry_rail.py` (`trit_score_span` + `trit_score_receipt --trit-score`), `ports/workflows/temporal_trit_durable.py` (SQLite WAL + zero-drift replay), `ports/workflows/activepieces_trit_flows.py` (`piece:pin-registry-envelope` + `ap_*` MCP tools + 07:05–09:05 ET quant-window guard), `ports/landsea_bridge.py` (`sea_envelope_summary`), and `kernel/engines/fsd_drive_rail.py` / `drive_adapter.py` / `ports/compute_env.py` (`land_pin_envelope_summary`, slot 17).
Desktop tokens from `ui/desktop.html`: land maroon/gold, sea purple/violet/cyan. No Gemini weight pull.

## Facets x Engine Architecture (2026-12-27)

Protocol goldend-osai-omega/1. Rate 0.05. 127.0.0.1. userspace_only true. model_pull false.
Order above still holds; this maps facets onto the 14 rails in `kernel/engines/__init__.py`:
drive_adapter, fetch_adapter, python_adapter, omni_svd_tda, omega_spatial_rail, fsd_drive_rail,
coach_swarm_rail, backend_manifold_rail, vision_text_engine, sovereign_execution_bus,
universal_asset_atml_rail, sov_pio_rail, federation_touring_sea_rail, calendar_automation_rail.

| Facet | Engine rails | Ports / modules | State |
| :--- | :--- | :--- | :--- |
| 1 Compute stack | backend_manifold_rail, python_adapter, drive_adapter | `ports/compute_env.py` | live |
| 2 Trinity MCP x OS x MCE | coach_swarm_rail, sovereign_execution_bus, sov_pio_rail | `ports/mcp_os_mce_rail.py`, `ports/workflows/*` | live |
| 3 LandvsSea | federation_touring_sea_rail, fsd_drive_rail | `ports/landsea_bridge.py`, `bench/landsea/` | live |
| 4 goldend DAG + local AGI | fetch_adapter, omni_svd_tda, calendar_automation_rail | `ports/goldend_agi_workflow.py`, `src/juniorhome/workflow_engine.py`, `ports/brain/*` | live |
| 5 SceneForge | omega_spatial_rail, vision_text_engine, federation_touring_sea_rail | `ports/sceneforge_agi.py`, `ports/scene/`, `web3node/inference_viewports.py` | P1-P2 runnable |
| 6 Console + telemetry | calendar_automation_rail, universal_asset_atml_rail | `kernel/ui/desktop_server.py`, `ui/desktop.html`, `ui/deck.html`, `ports/telemetry_rail.py` | live |
| 7 Deployment + kernel boundary | sovereign_execution_bus | `scripts/build_linux_packages.py`, `config/image_profiles/` | userspace live; kernel v00 not ready |
| 8 Lean-out + governance | all 14 | `ports/seal_registry.py` (1,342 seals) | live |

1. **Compute stack.** 5 profiles: apple_silicon_mlx, asahi_linux_arm64, linux_arm64_neon, linux_x86_64_simd, portable_python. 45 W envelope. C11/C99/NEON/AVX2 vs Python bit-for-bit (I2_S, landsea_kernel, BitNet b1.58). No CUDA assumption.
2. **Trinity.** 6 `trinity_*` loopback/stdio MCP tools. junioros_control_gate + thermal/power governor. Flagstaff 6-vote AND, Tri-Pack, Temporal SQLite WAL, Activepieces.
3. **LandvsSea.** Touring x SeaCraft x goldend shoreline `coord_handoff`, 1/60 step, 484 vs 561 ticks, KeyA=+1, LiDAR TTC brake, 7.8802 m/s, winner Touring. Federated and standalone parity.
4. **goldend DAG + local AGI.** 5-node DAG: compute_admit -> goldend_retrieve_trit -> local-AGI infer -> verify_math_and_chain -> trinity_seal_ledger. Cycle rejection, 07:05-09:05 ET quant hold, thermal shedding, LIFO compensation. Ladder micro_gate -> stage_100m -> stage_1b -> junior_bitnet_4b (external_compute_required_for_4b true; in-house only). Ledger close = sha256(prev||pack||payload)[:16].
5. **SceneForge local generative AGI.** Scene interpolation surface (`bench/landsea/identity.py`: "scene interpolation is SceneForge, not arena game"); FrameForge arena core untouched. `ports/sceneforge_agi.py`: prompt -> goldend trit-pack -> deterministic scene graph from `ports/scene/kernel.json` (4 stages, platforms, blast zone) -> spatial constraint check -> 5-viewport seal (rotations, state, phase, integrity, match) -> omega terrain-obj dry-run (launch false) -> shoreline split from LandvsSea ticks -> ledger receipt. CLI `--generate | --roadmap | --selftest`.
   - P1 deterministic scene graph + trit-pack conditioning: runnable.
   - P2 local AGI scene DAG + hash-chained ledger receipts: runnable.
   - P3 home-console canvas / 5-viewport preview + FrameForge / JuniorLand / JuniorSea federation: planned.
   - P4 JuniorGOOS edge-native acceleration: planned.
6. **Console + telemetry.** Legacy `ui/desktop.html` and `ui/deck.html` modernized forward, core panels kept, home console / local workflow compute identity. Greyscale base; land maroon+gold, sea purple+violet+cyan. Zero CDN. 4 planes: mcp, image_kernel, goldend_mce, agi. Alert history, guided recovery, ternary quant signal (allow_live_execution false).
7. **Deployment.** JuniorGOOS `goldend-osai-omega-software` userspace packages (`make juniorgoos-package`, `config/image_profiles/juniorgoos.json`, 647 files, 23 modules; bios_kernel_boot false). Private local BIOS/UEFI Home kernel v00 is a long-term milestone: bios_kernel_v00_ready false.
8. **Governance.** Direct commits to main. No secrets, no private paths.

Next:
1. SceneForge P3: read-only `GET /api/sceneforge/scene` + console preview, keeping legacy panels.
2. SceneForge federation parity against FrameForge / JuniorLand / JuniorSea when co-checked-out.
3. SceneForge P4 after the JuniorGOOS package profiles settle.
4. Trit score & pin-registry phase 1-2: complete (read-only desktop payload + offline `file://` snapshot, `trinity_trit_score` MCP, `telemetry_rail --trit-score`, Temporal SQLite WAL durable replay, Activepieces `ap_*` MCP + quant-window guard, and `LandvsSea` / `JuniorDrive` slot 17 parity).
5. Milestone 70 / Pack 70 Inference & TritPack Interconnect: complete (read-only `GET /api/tritpack/status`, optional parity-tested C11 `landsea_kernel` accelerator compiled outside the repo with `max_dev=0.0` vs Python `bench/landsea/sim.py` reference while `goldend` owns the L3 C kernel, desktop Inference & TritPack panel with offline fallback, `ports/telemetry_rail.py` `tritpack_span()` / `tritpack_receipt()` / `--tritpack`, `ports/mcp_os_mce_rail.py` `trinity_tritpack_status` read-only MCP tool, `ports/workflows/temporal_trit_durable.py` `run_tritpack_durable_check()` SQLite WAL zero-drift replay, and `ports/workflows/activepieces_trit_flows.py` `ap_flow_tritpack_parity_status`).
6. Pack 80 Horizon Trit-Pack Scoring, Filtering & Inference Math: complete (pure-stdlib `kernel/bench/horizon_trit_math.py` codifying pack76 2-`bit_count` `route_key_planes`, pack77 pure-distance matrix scan, pack79 across-matrix event-horizon abstention & kinematic meteor curriculum, pack78 MemSys `topk_exact` / `context_pack` / `curate_ham_diversity` / `delta_etch`, and pack80 view-space `stell-02-great-icosa` filter with negative-result guardrails; wired additively to `GET /api/trit/horizon`, `trinity_horizon_pack80_status`, `telemetry_rail --horizon-pack80`, and `compute_env --task horizon_pack80`).
7. Packs 81–84 Refined Filter Rule, Pack 82 `i2s_hamming_batch` Parity & Pack 84 `identity_v2()` Sea-as-Kernel-Filter Doctrine: complete (manifest seal `3ec0929443d5f03b`, `base243` 1.6 bpw layout, `svd_removed=true`; refined filter rule codifying dim32-only `stell-02` vs native dim64 identity + horizon abstention + soft all-row meteor weights and falsified negatives including Pack 73 `kinship16` routing & Pack 83 dim64 stellation/meteor256; whole-word `i2s_hamming_batch` wired into `fetch_adapter.py` and `memsys_palace.py`; `bench/landsea/identity.py` `identity_v2()` with `slot=None`, `pin:probe-only`, 25-module registry unchanged, per-field drift reported never repaired, 11-trit 3B `I2_S` drift-state mask; wired additively to `GET /api/trit/pack84`, `GET /api/mce/land-sea/identity`, `trinity_pack84_status`, `telemetry_rail --horizon-pack84`, and `compute_env --task horizon_pack84`; see `docs/TRIT_SCORE_ROADMAP.md` for full Packs 70–84 changelog, honest negatives/unmeasured claims, open gates, and next falsifiable slices).
8. Full-Stack x Hardware Layer Design (Packs 85–90 Convergence): complete (optional C11 L1 accelerator `kernel/c11/tritpack_pure_dist.{h,c}` compiled strictly outside repo tree with `-O2 -ffp-contract=off -std=c11 -Wall -Wextra -Werror`, layered L0→L1→L3 compute runtime `kernel/bench/tritpack_compute_layer.py` with dual-mode `I2_S` + Slice #1 `soft_meteor_native_centroids` + Slice #3 `curate_training_dedupe_f5`, benchmark/parity codifier `kernel/bench/bench_tritpack_codify.py`, thread-safe control-plane wrapper `kernel/ui/juniorhome_tritpack_wrapper.py` with 25-module `pin_registry.toml` & 11-trit `identity_v2` drift-only seal, explicit `userspace_only=true` / `bios_kernel_boot=false` / `watts_measured=false` honesty boundary, wired additively to `GET /api/tritpack/hardware-layer`, `trinity_hardware_layer_status`, `telemetry_rail --tritpack-hardware-layer`, and `compute_env --task tritpack_hardware_layer`; see `docs/HARDWARE_LAYER_DESIGN.md`).

9. Live Pin-Driven Registry, Rail #15, Unified Rails Harness & Reproducible Iterative Packager (16-File Build-State Audit + Pack 87 Manifest `56a47c33ff43e6de`): complete (stdlib `kernel/registry/pin_state.py` reading `config/pin_registry.toml` authoritatively at 25 modules / slot 5 = `JuniorMemSys` / slot 25 = `JuniorSolana` `ARCHIVED_BLOCKED` / 0 sea slots / `slot26=false` with non-slot `FEDERATION_ACTIVE` `pin:probe-only` peers; Engine Rail #15 `kernel/engines/pin_registry_rail.py` providing dual-canonical `gaia_i2s`/`ms_i2s` lossless parity with `[0,1,-1,0]` -> `"24"`/`"49"`, `0b11` & non-finite rejection, and Pack 81–84 dim32/dim64 filter policy; `kernel/harness/rail_dispatcher.py` runtime-aware thermally-gated dispatcher across all 6 canonical runtimes; `scripts/iterative_package_pipeline.py` bit-reproducible `mtime=0` delta packager with AST import-closure audit, zero-trust hygiene blocking, and `/tmp` round-trip verifier; wired additively to read-only `GET /api/registry/pin-state` with `ui/desktop.html` untouched; Apple M4 CoreML/ANE `1.5714x` / `0.001239x` and NEON/watts figures tracked honestly as unmeasured on x86 host).
10. Pin-Registry Control-Plane Wiring & Pack 87 `base243` Lossless Verification: complete (pure-stdlib `base243` 5-trit/byte codec `pack_base243` / `unpack_base243` plus self-describing 2-byte length frame in `kernel/engines/pin_registry_rail.py`, theoretical `1.6000` bpw vs Pack 87 manifest `1.6002` bpw, exhaustive 243-byte roundtrip exact, strict `0..242` byte range with `243..255` rejected fail-closed, and deterministic `check_pack87_manifest` pin against `PACK87_MANIFEST_REF` close `56a47c33ff43e6de` / 353 files; shared read-only `build_pin_registry_control_status` wired additively to MCP `trinity_pin_registry_status` (existing `trinity_*` tools unchanged, count 12 -> 13), `ports/telemetry_rail.py --pin-registry-rail`, `ports/compute_env.py --dispatch --task pin_registry_rail`, and read-only `GET /api/harness/rails` exposing the 6-runtime `rail_dispatcher` nominal vs `>= 85.0 C` thermal-shedding probe with essential `os` governance rails `rail_01_sovereign_bus` and `rail_15_pin_registry_i2s` kept; `ui/desktop.html` and `config/pin_registry.toml` untouched; Apple M4 / NEON / watts figures remain `unmeasured_on_x86_host`).

11. Gemini P0/P1 Closure, Lightweight Brain Guard, Batched Adaptive L1 & Identity Convergence: complete (stdlib-only `kernel/_brain_guard.py` extracted from `ports/osai/mce.py` `_ensure_top_level_brain` and re-exported there so package initializers no longer import `ports.osai.mce`; `ports/agent/agy_local.py` selftest accepts `--workspace` in args or the top-level `workspace` key; `kernel/trit_mcp/trit_mcp_server.py` semantic search anchors to the checkout when the legacy host workspace is absent, so `docs/` scans return hits; thin read-only `JuniorLLMMemoryBackend` appended to existing `src/juniorllm/memory/memory_backend.py` without replacing the SHEEPMemory backends (`stub_unconnected` / `local_read_only`); `docs/ENVELOPE_PARITY_20261227.md` records JuniorHome vs goldend envelopes as converged-not-merged; `kernel/ui/juniorhome_tritpack_wrapper.py` reads the canonical seal from `kernel/ui/identity_binding.py` (`auto_repair: false`); batched C11 `kernel/c11/tritpack_batch_adaptive.{h,c}` plus content-addressed out-of-tree cache `kernel/c11/l1_cache.py` `compile_l1_cached`; `kernel/bench/bench_adaptive_l1_and_slices.py` checks exact top-k (`k=5`) parity and the dim<=64 vs dim>64 dispatch. Direct commits to `main` only. `config/pin_registry.toml` unchanged at 25 modules, 0 sea slots, no slot 26. `ui/desktop.html` untouched. Synthetic timings only; `watts_measured=false`).
12. 28-Slot Pin Registry Promotion (`JuniorLand`, `JuniorSea`, `goldend`) & Unified Layered Carrier (`L0 -> L1 -> L3`) for MCE Ports & `JuniorLLM`: complete (promoted public repos `JuniorLand` -> slot 26, `JuniorSea` -> slot 27, `goldend` -> slot 28 in `config/pin_registry.toml` keeping slots 1–25 intact including slot 5 `JuniorMemSys` and slot 25 `JuniorSolana` `ARCHIVED_BLOCKED`, while `JuniorLandSea` remains `pin:probe-only` / `no-slot` with 3-surface identity convergence `no_drift` and `auto_repair=false`; added stdlib `kernel/engines/carrier_layer.py` providing `CarrierFrame` `gaia_i2s`/`ms_i2s`/`base243` framing with strict `0b11`/`>=243` rejection, `L0` stdlib reference, `L1` cached C11 adaptive dispatch via `compile_l1_cached` with exact `0.0` parity for `dim<=64` `tp_route_key_matrix_planes` and `dim>64` `tp_pure_dist_topk_batch_i2s`, and read-only `L3` `goldend` probe; wired lazily into `ports/osai/mce.py`, `ports/mcp_os_mce_rail.py` `trinity_carrier_status` (14 tools), `src/juniorllm/memory/memory_backend.py`, and read-only `GET /api/carrier/status` with `ui/desktop.html` untouched and cold `import kernel` preserved at `~0.026 s`).
13. JuniorLLM Repo-Cleanup & `JuniorAssets` Archive-Roadmap Executable Workflow (`src/juniorllm/workflows/repo_cleanup_archive.py`): complete (pure-stdlib executable, runnable as `python3 -m src.juniorllm.workflows.repo_cleanup_archive`, directly as a script, or via `juniorllm-repo-cleanup`; reads the live 28-slot registry through `kernel.registry.pin_state.load_pin_state()` (additive read-only alias of `build_pin_state`; slot 5 `JuniorMemSys`, slot 17 `JuniorDrive`, slot 25 `JuniorSolana` `ARCHIVED_BLOCKED`, slots 26-28 `JuniorLand`/`JuniorSea`/`goldend`, non-slot `pin:probe-only` peers); scans a local checkout or GitHub-connector tree JSON strictly read-only with metadata only (paths, sizes, categories, metadata hashes; file contents never opened, zero deletes, zero network) into `asset`, `private_data`, `binary_or_artifact`, `non_functional_clutter`; cross-checks an optional `cloudcover95/JuniorAssets` snapshot to mark `archived_in_juniorassets` + `needs_owner_approval_to_delete` vs `queued_for_archive` with deterministic targets `JuniorAssets/<repo>/<rel_path>`; encodes each candidate signature `repo|category|rel_path` as a `gaia_i2s` key and `CarrierFrame` chained by `obsidian_ledger` receipts; builds read-only `MemoryRecord`s for `JuniorLLMMemoryBackend` (Pack 78 safe, optional JSONL only to an explicit safe `--memory-jsonl`) with recall via `query_cleanup_memory` -> `query_topk` -> `carrier_hamming_topk`, and probes JuniorMemSys `memsys_palace` read-only with stdlib fallback; surfaced read-only as MCP `trinity_juniorassets_cleanup_status` (15 `trinity_*` tools) and `GET /api/workflows/repo-cleanup` with `ui/desktop.html` and `config/pin_registry.toml` untouched).
14. Muse Pack 93 Manifest Pin, Hysteresis Layout Policy & 6-Domain Gate Routing (`MANIFEST-93-milestone-hold.json`): complete (added `PACK93_MANIFEST_REF` alongside preserved `PACK87_MANIFEST_REF` in `kernel/registry/pin_state.py` recording close `a2a223587713b9f4`, `prev_close = 7aeb874d5a43a758`, `aggregate_i2s_sha = 7a94f0cdc589ae19`, `384` files / `+31` delta vs Pack 87, `26` repos, `0` deletions/warnings, and 28-slot registry adoption; added fail-closed pure-stdlib `select_trit_layout_hysteresis` codifying Pack 93's `crossover_z_exact = 0.4` and `hysteresis_band = [0.375, 0.4]`, deterministic 6-domain `evaluate_domain_route_mask` verifying `gate_key = -320` -> `trit_route_mask = 111111` across `2304` evaluated / `0` pruned checks, and `check_pack93_manifest()` verifying exact `base243` byte-budget math `24576` trits -> `4916` B vs `6144` B I2_S / `1228` B saved / `actual_bpw = 1.6003` in `kernel/engines/pin_registry_rail.py`; surfaced additively across `build_pin_registry_control_status`, MCP `trinity_pin_registry_status` (15 `trinity_*` tools unchanged), `ports/telemetry_rail.py --pin-registry-rail`, `ports/compute_env.py --dispatch --task pin_registry_rail`, and `GET /api/harness/rails` with `ui/desktop.html` and `config/pin_registry.toml` untouched).
