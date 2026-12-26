# JuniorHome Complete Suite — Architecture & Package Specification

- **Protocol:** `goldend-osai-omega/1`
- **Canonical Author:** `cloudcover95 <cloudcover95@users.noreply.github.com>`
- **Primary Targets:** Apple Silicon M1–M4 (`arm64` macOS / Asahi userspace) + JuniorOS Linux `6.18` userspace overlay (`vmlinuz: false`, `iso: false`)
- **Mandate:** Local-first (`127.0.0.1` loopback only), `\$0/mo` execution, zero container sockets, zero remote weight pulls (`model_pull: false`), `rate: 0.05`, `ml_kem: false`, `ue5_launch: false`

---

## 1. Digest of Local JuniorCloud Architecture Corpus

This specification consolidates the nine local JuniorCloud engineering sources (`docs/JuniorHome_notesb_svdmcedevupsv0001.txt`, `docs/osai_goldends_gaiaUPCV001.txt`, `docs/JuniorHome_localmcp.yaml`, `docs/Sub-2-Bit_Matrix_Engine_Infographic.png`, and the six `docs/UPS/JuniorHome_*` upgrade briefs) with `docs/arch_state.toml` and `config/pin_registry.toml` into one shippable home suite package (`juniorhome-suite-complete`).

| Source Spec | Reconciled Suite Implementation | Locked Invariant |
| :--- | :--- | :--- |
| `JuniorHome_notesb_svdmcedevupsv0001.txt` & `notebook_svdauditupv0000.rtf` | Sub-2-Bit Matrix Engine replaces dense `2048x4096` MLX SVD across T0/T1/T2 notes and palace retrieval (`kernel/engines/omni_svd_tda.py`, `brain/gaia_bus.py`). | `JUNIOR_SVD=0` default; sole FP32 exception is `web3node_stellations_only`; drift target `< 0.018`. |
| `Sub-2-Bit_Matrix_Engine_Infographic.png` & `JuniorHome_localmcp.yaml` | C11 + ARM64 NEON `kernel/trit_mcp/bin/junior_trit_mcpd` (15 stdio MCP tools, L2-resident `I2_S` arena, `kqueue` watcher) + `trit_mcp_server.py` T0/T1/T2 Flagstaff bridge. | Winsor-P95 -> `junior_absmean` -> `{-1,0,+1}` -> 2-bit `I2_S` (`00=0, 01=+1, 10=-1`), `16.0x` memory cut vs FP32. |
| `osai_goldends_gaiaUPCV001.txt` | 22-ledger JSONL spine under `~/.juniorhome/gaia_mesh/*.jsonl`, `trit_cache + ham_pq + receipt_cache` (`cap=64`), and `gaia_tick` (`scale * 0.97`, floor `0.35`). | Schemas `junior://osai/gaia.system`, `junior://osai/golden`, `junior://omega/job`; zero Parquet, zero `02_Assets` storage. |
| `JuniorHome_highlvl_archupsv000.rtf` & `arch_integrationsUPSv000.rtf` | 8 locked tracks (`A`–`H`) spanning `junior_bitnet_4b` (`TQ2_0`), `JuniorOS` control/security gates, `calc` 0-vision OOXML fast-path, `memsys_palace` MSIS, and Tri-Pack workflows. | `16 GB` M4 UMA budget (`3.657 GB` at `32K` `q8_0` KV); `45 W` serial single-cursor duty cap (`0.5 Hz`). |
| `JuniorHome_web3node_brain_stellarationsv000.rtf` | 10 Icosahedral Stellations + Triad Gravity Arbitration (`brain/stellation_gravity.py`) + 5-Viewport `web3node` MCE step (`web3node/inference_viewports.py`, `web3node/mce_node.py`). | `mint: false`, `layer_one: false`, `pool: held`, `AntiCon`, `opt-in`; never use `I2_S` hex as a chain key. |
| `JuniorHome_desktopUPV000rtf.rtf` & `Appupsv000.rtf` | Loopback web/desktop control plane (`kernel/ui/desktop_server.py` + `loopback_guard.py` on `127.0.0.1:8765`), native C/GTK4 shell (`native/jhcore`, `native/jhapp`), and R1 `JuniorDeck` CAD (`cad/deck_shell_dfm.scad`). | DNS-rebind `403`, cross-origin POST `403/415`, `CSP connect-src 'self'`, watertight binary STL manifold proof. |

---

## 2. Full-Stack Track Architecture (`A`–`H` + Gates #1, #3, #5, R1)

```
+-----------------------------------------------------------------------------------+
|                    JuniorHome Complete Suite (127.0.0.1 Only)                     |
|  Desktop UI (:8765 + loopback_guard)  |  GTK4 jhapp / libjhcore  |  JuniorDeck R1 |
+---------------------------------------+--------------------------+----------------+
| Track F: Agent & Fast-Paths           | Track H: JuniorMCE & Tri-Pack Orchestrator|
| - ports/agent/agy_local.py (Ollama    | - brain/mce_contract.py (6-vote AND)      |
|   :11434 + zero-weight trit_mcpd)     | - brain/stellation_gravity.py (10 clones) |
| - ports/agent/calc.py (0-vision OOXML)| - ports/workflows/temporal_trit_durable   |
| - ports/agent/envelope.py (45W mutex) | - ports/workflows/activepieces_trit_flows |
|                                       | - brain/subagent_4b_swarm.py (5-role 4B)  |
+---------------------------------------+-------------------------------------------+
| Track A & G: 4B Ternary Brain & Memory Palace                                     |
| - ports/brain/brain_4b.py (TQ2_0 0.844 GB weights, 3.657 GB @ 32K q8_0 KV)        |
| - ports/brain/memsys_palace.py (MSIS consolidation + tamper detection)            |
| - ports/brain/obsidian_ledger.py + kernel/engines/omni_svd_tda.py (JUNIOR_SVD=0)  |
+-----------------------------------------------------------------------------------+
| Sub-2-Bit C11 + ARM64 NEON Engine & JuniorOS 6.18 Userspace Spine (Tracks B-E)    |
| - kernel/trit_mcp/bin/junior_trit_mcpd (Adjacent-Bit-Swap NEON I2_S, 176.83 GOPS) |
| - ports/i2sd_home_hook_acceptance.py (i2sd :8767 <-> Home Hook :8770, Gate #3)    |
| - junioros/{thermal_power_governor,compute_envelope,security_posture}.py          |
| - src/juniorctl_recursive_pin.py (T67+ height re-seeder, Gate #1)                 |
| - Sibling Gate #5: FrameForge2D v0.4.2 (<80W 60Hz HTML5 Canvas, scale_kb=false)   |
+-----------------------------------------------------------------------------------+
```

### Six Active Runtimes & 12 Completed Engine Rails (`23` Buildable Public Pins)
1. **`os`** (`JuniorHome`, `BitNet-mlx`, `AGI_SDK`, `JuniorAGI_SDK`, `JuniorPython-Suite`, `JuniorPiPython`, `JuniorPiThon`): `juniorctl` `T67+` recursive pin height (`16C1R` header-only kinship), `i2sd`/`:8767` + `Home Hook`/`:8770`, `BackendRouter` (`C11_NEON` / UMA / T0 / declarative CUDA training descriptor), `MutableToolRegistry` (`python_adapter.py`), `FeatureDisagreementRouter` (`local_infer.py`), `Sov.PIO` (`sov_pio_rail.py`, `hid_on_equity: false`), `SpikingTernaryLIFInterface` (`neuromorphic_interface.py`), `TriStateExecutionEngine` + `SovereignEdgeOrchestrator`, `45 W` governor, and `security_posture` 6-vote scanner.
2. **`vault`** (`JuniorCoach`, `web3node`, `JuniorSOL`): 22-ledger `~/.juniorhome/gaia_mesh/*.jsonl` chain (`9` Land / `6` Sea / `7` `LandxSea` Bridge), `SovereignExecutionBus` (decoupled RAM `I2_S` compute ring vs batched SQLite WAL + JSONL consensus, `parquet: false`), `DataLakeManager` (JSONL + SQLite WAL), 5-viewport `web3node` MCE quantization, and stdlib `sha256`/`sha3_256`/`blake2b` seals (`ml_kem: false`).
3. **`notes`** (`JuniorMemSys-Suite`, `JuniorFetch`, `JuniorClimbs`, `JuniorPoker`): C11/NEON `junior_trit_mcpd` 16-repo semantic search, MemSys v0.5 MSIS palace (`delta_etch` SHA-256 incremental indexing + `predict_future_patterns` forward Markov/bit-drift predictor), Obsidian close-chained vault notes, and offline session gates.
4. **`media`** (`FrameForge2D`, `FrameForge`, `crispy-mouse`): `VisionTextEngine` (`vision_quant` multi-scale zoom-tag ternary feature quantizer), `GoldendComputeBus` / `GoldendSimKernel` (`FP_SHIFT=6` zero-multiply 60 Hz stepper, `scale_knockback: false`), and `<80 W` HTML5 platform fighter (`Vesper`, `Quill`, `Relay`, `Forge`, `?elev=1` 4-season overlay).
5. **`stock`** (`JuniorStock`, `JuniorQuant`, `stocksnode`): Paper-only (`pool: held`, `mint: false`, `broker: false`) `UniversalAssetNode` (`AdaptiveTensorModulationLoop` ATML + `TernaryLiquidityManifold` + `JUNIOR_SVD=0`-guarded `KoopmanOperatorDMD` + `DeterministicRiskGate`) and `calc` 0-vision spreadsheet evaluation.
6. **`cad`** (`JuniorOmega`, `JuniorEngrTools`, `JuniorDrive`): `TernarySpatialManifold` (`physics_informed` folding), `drive_adapter` kinematic bicycle/LiDAR TTC brake envelope, `junior://omega/job` (`launch: false`) spatial rail, and R1 `JuniorDeck` monolithic v0.3 PETG enclosure (`256x256 mm` split bed, watertight binary STL Euler manifold prover).

*(Excluded from buildable suite packages by policy: `JuniorSolana` [frozen archive] and `JuniorCloud` / `cloudcover95` [profile meta-repos].)*

---

## 3. Observed Apple Silicon M4 Air Benchmark Baseline

All figures below are real monotonic hardware wall-clock measurements produced by `python3 scripts/bench_juniorhome_architecture.py --selftest` (`close: 4d13a04b4e83d606`, `6/6` Flagstaff votes, zero synthetic multipliers):

| Subsystem / Gate | Metric | Observed M4 Air Result | Envelope / Target |
| :--- | :--- | :--- | :--- |
| `kernel/trit_mcp` (`N=1,024`, `256` trits) | ARM64 NEON batch GEMV | `0.0015 ms` (`1.5 us`) | T0 real-time note path |
| `kernel/trit_mcp` (`N=131,072`, `256` trits) | ARM64 NEON batch GEMV | `0.1897 ms` (`176.83` Ternary GOPS) | `16.0x` RAM cut (`8 MB` vs `128 MB` FP32) |
| `junior_trit_mcpd` live `stdio` RPC | Warm `ping` / 16-repo `semantic_search` | `0.0061 ms` / `0.0891 ms` | `23.02x` faster than Python `fetch_adapter` (`2.0514 ms`) |
| Track A `junior_bitnet_4b` (`TQ2_0`) | Weights / `32K` `q8_0` KV residency | `0.844 GB` / `3.657 GB` total | `12.343 GB` free headroom on `16 GB` M4 UMA |
| Track G `memsys_palace` & `omni_svd_tda` | MSIS consolidation / `JUNIOR_SVD=0` Betti TDA | `4.000 ms` / `0.546 ms` | Dense SVD off by default |
| Track F `ports/agent/calc.py` | 20-cell OOXML formula evaluation | `1.307 ms` (`0` vision tokens) | `< 100 ms` fast-path (`76.5x` headroom) |
| Track H `stellation_gravity` & `mce_contract` | 10-stellation triad / 6-vote MCE gate | `4.068 ms` / `1.851 ms` | `< 0.018` variance envelope |
| Track H `temporal_trit_durable` | SQLite WAL + crash replay + 6-step 4B campaign | `29.073 ms` (`0` `ham_pq` drift) | Deterministic zero-reexecution replay |
| Track H `activepieces` & `subagent_4b_swarm` | 6-piece flow / 5-role Olympus 4B swarm | `6.416 ms` / `6.199 ms` | Local in-process loopback execution |
| Gate #3 `i2sd` <-> `Home Hook` | `:8767` pack/unpack + `:8770` route suite | `648.968 ms` (`6/6` votes) | `c0a0c9f1ec3ebf4a` |
| Priority R1 `JuniorDeck` DFM + STL prover | Euler manifold check (`deck_keys` & `shell_top`) | `37.771 ms` (`chi = -126, -168`) | `0` open half-edges (`70b9e98aa2a16b52`) |
| Suite-wide total verification wall time | All 8 tracks + C11/NEON + Gate #3 + R1 + Posture | `2,581.87 ms` (`2.58 s`) | `6/6` Flagstaff AND (`4d13a04b4e83d606`) |

---

## 4. Suite Package Profiles & Reproducible Build Runbook

`scripts/build_linux_packages.py` produces three deterministic profiles under `config/image_profiles/` and an optional reproducible `.tar.gz` distribution archive:

1. **`junioros-6.18-lean` (`--profile lean`):** 6 core pins (`JuniorHome`, `BitNet-mlx`, `FrameForge2D`, `JuniorCoach`, `JuniorMemSys-Suite`, `JuniorFetch`), runtimes `[os, vault, notes]`, `T0/T1`, `JUNIOR_SVD=0`.
2. **`junioros-6.18-full` (`--profile full`):** 23 buildable public pins, all 6 runtimes `[vault, media, notes, stock, cad, os]`, `T0/T1/T2`, GTK4 `.deb` overlay spec (`native/packaging/build-deb.sh`).
3. **`juniorhome-suite-complete` (`--profile suite`):** Complete dual-host M4 macOS + JuniorOS 6.18 home suite bundle covering all 23 buildable pins, all 8 tracks (`A`–`H`), `kernel/trit_mcp` C11/NEON sources, `kernel/ui/loopback_guard.py`, `junioros/security_posture.py`, `cad/` R1 `JuniorDeck` DFM + BOM, `scripts/agy_local.py`, `scripts/bench_juniorhome_architecture.py`, and `JUNIOR_SVD=0` sub-2-bit default.

### Verification, Packaging & Launch Commands (`127.0.0.1` Loopback Only)

```zsh
# 1. Run full-stack gate (all 39 unit/integration/C11-NEON/benchmark gates)
make -C /Users/nico/Documents/JuniorCloud/JuniorHome-live gate

# 2. Emit all 3 deterministic package manifests + reproducible suite tarball
python3 /Users/nico/Documents/JuniorCloud/JuniorHome-live/scripts/build_linux_packages.py \
  --profile all \
  --write-manifests \
  --bundle-tar /Users/nico/Documents/JuniorCloud/JuniorHome-live/dist/juniorhome-suite-complete.tar.gz

# 3. Launch hardened loopback desktop control plane (http://127.0.0.1:8765)
python3 /Users/nico/Documents/JuniorCloud/JuniorHome-live/kernel/ui/desktop_server.py --port 8765

# 4. Run local loopback agent CLI (Ollama 127.0.0.1:11434 + C11/NEON junior_trit_mcpd fallback)
python3 /Users/nico/Documents/JuniorCloud/JuniorHome-live/scripts/agy_local.py "Audit git status" --model qwen3.5:9b
```
