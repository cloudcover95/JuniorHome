# JuniorHome & BitNet-mlx — Full-Stack Audit & Lean vs. Full Image Report

**Protocol:** `goldend-osai-omega/1` · **Date:** `2026-12-24` (`America/Indiana/Indianapolis`, ET)  
**Host Envelope:** Apple M4 MacBook Air (16 GB unified memory, 45 W envelope) & JuniorOS Linux 6.18 userspace overlay (`vmlinuz: false`, `iso: false`, `bind: 127.0.0.1`)

> [!IMPORTANT]
> **Guard Compliance (`LLC_GUARDS.md` §3.3):** Automated `.github/` writes are blocked by `.agents/hooks/jc_guard.py`. Offline Dependabot v2 reference templates are staged at [`config/dependabot.template.yml`](../config/dependabot.template.yml) in both `JuniorHome` and `BitNet-mlx` (`pip` + `SwiftApp`, zero Docker/Actions defaults). Note: live GitHub `origin/main` in `JuniorHome` (`037a6f0`) still receives hourly external `Advance ... 20261224` commits until that remote token/automation is paused.

---

## 1. Modernized Repository Descriptions (GitHub About <=350 chars)

- **`JuniorHome`:** Local-first JuniorCloud OS hub: JuniorOS Linux 6.18 overlay & GTK4 `.deb`, POSIX/Apple Silicon runtimes (`vault,media,notes,stock,cad,os`), `juniorctl` CLI, `127.0.0.1` MCP (`.trit/mcp.toml`), `goldend-osai-omega/1` 6-vote gates, Winsor-P95→trit→`I2_S` math, restored Desktop Audit UI, and pin-driven 25-repo registry.
- **`BitNet-mlx`:** Core 1.58-bit ternary math engine for JuniorCloud LLC. Runs Winsor-P95→trit `{-1,0,1}`→`I2_S` hex via `trit_pack_front` (T0 Python / T1 NumPy bit-plane / T2 C), MLX `DynamicBitLinear`, local GGUF v3 header probe (no pull), CLI (`bitnet-mlx`), and `127.0.0.1` MCP across JuniorOS Linux 6.18 and Apple Silicon (M1–M4).

---

## 2. Live 25 Public Repo Pin Registry & Core-Value Tag System

Authoritative on-disk files: [`config/pin_registry.toml`](../config/pin_registry.toml) · [`catalog/repos.json`](../catalog/repos.json) · companion private overlay: `JuniorLLM` (`JuniorOS` `rails/linux`).

**Mandatory Core-Value Tags (all 25 modules):**
`proto:goldend-osai-omega-1` · `math:winsor-p95-trit-i2s` · `tier:t0-t1-t2` · `net:loopback-127-0-0-1` · `mesh:gaia-jsonl` · `pq:hashlib-now-mlkem-false` · `iface:linux618-cli-mcp` · `git:additive-no-actions`

| Slot | Repo Slug | Runtime | Profile | Pin Status | In-Tree Binding |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 01 | `JuniorHome` | `os` | `lean` | `pin:live` | `kernel/runtimes/orchestrator.py` |
| 02 | `BitNet-mlx` | `os` | `lean` | `pin:live` | `kernel/engines/omni_svd_tda.py` |
| 03 | `FrameForge2D` | `media` | `lean` | `pin:live` | `ports/scene/fight.py` |
| 04 | `JuniorCoach` | `vault` | `lean` | `pin:live` | `kernel/engines/coach_swarm_rail.py` |
| 05 | `JuniorMemSys-Suite` | `notes` | `lean` | `pin:live` | `kernel/engines/omni_svd_tda.py` |
| 06 | `JuniorFetch` | `notes` | `lean` | `pin:live` | `kernel/engines/fetch_adapter.py` |
| 07 | `JuniorOmega` | `cad` | `full` | `pin:live` | `kernel/engines/omega_spatial_rail.py` |
| 08 | `JuniorEngrTools` | `cad` | `full` | `pin:live` | `ports/osai/catalogue.py` |
| 09 | `JuniorClimbs` | `notes` | `full` | `pin:live` | `native/jhcore/climbs.py` |
| 10 | `JuniorStock` | `stock` | `full` | `pin:live` | `kernel/stock/privilege_split.py` |
| 11 | `JuniorQuant` | `stock` | `full` | `pin:live` | `kernel/stock/ingest_trit.py` |
| 12 | `stocksnode` | `stock` | `full` | `pin:live` | `kernel/stock/consume_research.py` |
| 13 | `web3node` | `vault` | `full` | `pin:live` | `web3node/deck_port.py` |
| 14 | `JuniorSOL` | `vault` | `full` | `pin:live` | `kernel/sol/consensus_vault.py` |
| 15 | `AGI_SDK` | `os` | `full` | `pin:live` | `BitNet-Intel/WorkflowEngine.py` |
| 16 | `JuniorAGI_SDK` | `os` | `full` | `pin:live` | `src/junioragi/container_agent_manager.py` |
| 17 | `JuniorDrive` | `cad` | `full` | `pin:live` | `kernel/engines/fsd_drive_rail.py` |
| 18 | `crispy-mouse` | `media` | `full` | `pin:probe-only` | `ports/osai/catalogue.py` |
| 19 | `JuniorPoker` | `notes` | `full` | `pin:live` | `ports/osai/catalogue.py` |
| 20 | `JuniorPython-Suite` | `os` | `full` | `pin:live` | `kernel/engines/python_adapter.py` |
| 21 | `JuniorPiPython` | `os` | `full` | `pin:cooling` | `ports/osai/catalogue.py` |
| 22 | `JuniorPiThon` | `os` | `full` | `pin:cooling` | `ports/osai/catalogue.py` |
| 23 | `FrameForge` | `media` | `full` | `pin:gated` | `ports/ue5_launch_gate.py` |
| 24 | `JuniorCloud` | `os` | `meta` | `pin:profile-do-not-build` | — |
| 25 | `JuniorSolana` | `vault` | `archive` | `pin:archived-do-not-build` | — |

---

## 3. Observed Repository Audit (`scripts/pin_registry_inject.py`)

Measured locally on `2026-12-24` (additive manifest only — zero tracked deletions):

| Repository | Files Audited | Total Bytes | Empty (`0B`) | Stubs (`<=64B`) | Empty Pkg Dirs | Policy Token Hits | Dated Root Sprawl |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `JuniorHome-live` | `3,420` | `9,124,939` | `1` (after `__init__.py` headers) | `14` | `0` | `640` (mostly guard-check strings inside dated `advance_*` probes) | **`289` files (`1,266,731` B)** cataloged in [`archive/dated_scripts_20261224/ARCHIVE_MANIFEST.json`](../archive/dated_scripts_20261224/ARCHIVE_MANIFEST.json) |
| `BitNet-mlx` | `137` | `546,073` | `0` (all 11 `__init__.py` populated) | `2` | `0` | `5` (policy-check scripts under `scripts/`) | `0` |

*Note: All 3 formerly empty `BitNet-mlx` subpackages (`evaluation/`, `swarm/`, `templates/`) are now populated with offline self-tested modules (`bench_pipe.py`, `coach_runner.py`, `swarm_recipe.py`).*

---

## 4. Engines × Pipelines × Rails Completion Matrix

| Layer | Component | State (`2026-12-24`) | Primary Entrypoint / Verification |
| :--- | :--- | :--- | :--- |
| **Engine** | `bitnet_mlx.core.trit_pack_front` | **COMPLETE** (T0/T1/T2 + `junior_absmean` Winsor-P95→`I2_S`) | `src/bitnet_mlx/core/trit_pack_front.py --selftest` |
| **Engine** | `bitnet_mlx.{evaluation,swarm,templates}` | **COMPLETE** (populated from `0B` stubs) | `bench_pipe.py`, `coach_runner.py`, `swarm_recipe.py` |
| **Engine** | `kernel/engines/omni_svd_tda.py` | **COMPLETE** (guarded `JUNIOR_SVD=1`, FieldCore `n=32`, FEP 5-step) | `--selftest` PASS (`b0=1, b1=41`) |
| **Engine** | `kernel/engines/omega_spatial_rail.py` | **COMPLETE** (`junior://omega/job` + dry-run G-code, `launch=false`) | `--selftest` PASS |
| **Engine** | `kernel/engines/fsd_drive_rail.py` | **COMPLETE** (FSD row→`I2_S`, no `.pth`/`.zip` weights, `scale_knockback=false`) | `--selftest` PASS |
| **Engine** | `kernel/engines/coach_swarm_rail.py` | **COMPLETE** (8/8 Core-Value Tags + Flagstaff 6-vote AND) | `--selftest` PASS |
| **Pipeline** | `ports/{tok,fwd,train,pack}/` (`ports-llm`) | **MERGED** (byte BPE + `tok_fast.c`, C ternary fwd, NumPy trainer, GGUF v3) | Merged into `slice/20261224-fullstack-desktop-pin25` |
| **Rail** | Restored April 18 Desktop Audit UI | **COMPLETE** (zero CDN, live `127.0.0.1:8765`, 25 pins, SVD, 45W, Calendar) | `ui/desktop.html` + `kernel/ui/desktop_server.py --selftest` |
| **Rail** | Native Linux GTK4 `.deb` & `jhtheme` | **MERGED** (`native/{jhcore,jhapp,packaging}`, `ports/{osai,scene}`) | `native/tests/test_rules.py` **6/6 PASS** |
| **Rail** | C11/NEON `trit_mcp` + `junioros_control_gate` | **COMPLETE** (`14` MCP tools, `0.187 ms` search, `T67+` recursive `juniorctl`) | `make -C kernel/trit_mcp selftest` PASS |
| **Rail** | Lean & Full Linux Package Manifests | **COMPLETE** (`junioros-6.18-lean` & `junioros-6.18-full`) | `scripts/build_linux_packages.py --profile both --write-manifests` |

---

## 5. Lean vs. Full Linux Package Profiles (`JuniorOS` 6.18 Overlay — Zero Docker)

Generated deterministically by [`scripts/build_linux_packages.py`](../scripts/build_linux_packages.py) into [`config/image_profiles/`](../config/image_profiles/):

| Spec | `junioros-6.18-lean` | `junioros-6.18-full` |
| :--- | :--- | :--- |
| **Base Contract** | `JuniorLLM/rails/linux` overlay (`vmlinuz: false`, `iso: false`) | Same + GTK4 `.deb` spec (`native/packaging/build-deb.sh`) |
| **Included Modules** | `6` core pins (`JuniorHome`, `BitNet-mlx`, `FrameForge2D`, `JuniorCoach`, `JuniorMemSys-Suite`, `JuniorFetch`) | `23` buildable public pins (excludes `JuniorSolana`, `JuniorCloud`) |
| **Runtimes** | `["os", "vault", "notes"]` | All 6: `["vault", "media", "notes", "stock", "cad", "os"]` |
| **Math Tiers / SVD** | `["T0", "T1"]`, `JUNIOR_SVD=0` | `["T0", "T1", "T2"]`, `JUNIOR_SVD=1` |
| **Files / Bytes** | **`39` files · `222,535` B** | **`325` files · `1,837,533` B** |
| **Root Sprawl Excluded** | **`291` files** (289 dated `advance_*` + Dockerfiles) | **`291` files** (289 dated `advance_*` + Dockerfiles) |
| **SHA-256 Digest** | `6a943f35e340530ac26aa52cfedd753a03d46d12201d5eec1afd42af043eb237` | `8e5e23ee67a105e8e84a40b43a44635f0fa09594645bda6df7823e436062cafe` |
| **Close (`ml_kem: false`)** | `a9b1dc673ac6f2f7` | `007d8a106b41df70` |

*Exclusions enforced on every profile: `0.0.0.0` binds, `docker.sock`, `ue5_launch: true`, remote model pulls, `.github/` workflows, and dated root `advance_*` scripts.*
