# JuniorHome Full-Stack x Hardware Layer Design (Packs 85-90 Convergence)

Protocol: `goldend-osai-omega/1` | Rate: `0.05` | Bind: `127.0.0.1` (loopback only)

## 1. Honest Kernel & Hardware Boundary

Every component codified in this layer is **strictly user-space** and makes zero unmeasured hardware claims:
- `userspace_only = true`, `bios_kernel_boot = false`, `bios_kernel_v00_ready = false`
- `watts_measured = false` on x86_64 Linux bench host
- `model_pull = false`, `svd = false`, `parquet = false`, `ml_kem = false`, `hid_on_equity = false`
- Target edge envelope: Apple Silicon primary (MLX/Metal, 45 W envelope) + ARM64 Linux edge; no heavy CUDA assumption.

## 2. Layered Compute & Trit-Pack Architecture

| Layer | Surface | Responsibility | Hard Invariant |
| --- | --- | --- | --- |
| **Wire / Codec (`I2_S`)** | `kernel/bench/tritpack_compute_layer.py` | Dual-mode `I2_S`: internal `gaia_i2s` (`0->00,+1->01,-1->10`, `[0,1,-1,0]->0x24`) vs labelled boundary `ms_i2s` (`-1->00,0->01,+1->10`, `[0,1,-1,0]->0x49`). | Explicit `i2s_map` label; never flip silently; reject `0b11` codes; never use `I2_S` hex as chain address or KEM key. |
| **L0 (Reference)** | Python stdlib (`kernel/bench/tritpack_compute_layer.py`) | Frozen `junior_absmean` (Winsor-P95, `0.5*scale`, `1e-9` zero-gamma floor, non-finite rejected), Pack 76 2-`bit_count` route key (`29a - 11d - 9(eq+er)`), Pack 77 pure distance, Pack 79 event horizon & soft meteor weights, Slice #1 native dim64 centroids, Slice #3 F5 diversity separation. | Exact integer arithmetic; zero third-party deps; `svd=False`; retrieval index never served from deduped training sets. |
| **L1 (Optional Accel)** | C11 (`kernel/c11/tritpack_pure_dist.{h,c}`) | Compiled strictly outside repo tree into `/tmp` (`-O2 -ffp-contract=off -std=c11 -Wall -Wextra -Werror -shared -fPIC`); 2-popcount 64-bit word batch scorer + query-nonzero-first `gaia_i2s` decode-skip pure-distance argmin & horizon scan. | Optional only; falls back cleanly to L0 when `cc` is absent; zero tracked `.so` artifacts; exact 0-diff parity vs L0 asserted. |
| **L3 (Kernel Owner)** | `goldend` | Authoritative L3 C/NEON trit inference owner and Land/Sea envelope placement. | `c_kernel_owner = "goldend"`; `JuniorLandSea` remains `slot=None`, `pin:probe-only`; `config/pin_registry.toml` stays at 25 modules (slot 5 = `JuniorMemSys`, 0 sea slots, `slot26 = false`). |
| **Control Plane & Gate** | `kernel/ui/juniorhome_tritpack_wrapper.py` | Thread-safe mtime-keyed deep-copy cache for `GET /api/tritpack/hardware-layer`, 25-module registry check, 11-trit `identity_v2` drift-only seal (3B `gaia_i2s`), canonical `sha256(prev||pack||note)[:16]` close chain. | Read-only loopback; drift reported per-field, never silently repaired. |

## 3. Read-Only Integration Surfaces

- **Desktop HTTP API:** `GET /api/tritpack/hardware-layer` (supports `?force_l0=1`)
- **Compute Env CLI:** `python3 ports/compute_env.py --dispatch --task tritpack_hardware_layer`
- **Telemetry Rail CLI:** `python3 ports/telemetry_rail.py --tritpack-hardware-layer`
- **MCP Tool:** `trinity_hardware_layer_status` (`ports/mcp_os_mce_rail.py`)
- **Benchmark & Parity Codifier:** `python3 kernel/bench/bench_tritpack_codify.py --selftest`

## 4. Packs 85-90 Falsifiable Roadmap & Unmeasured Claims

| Target | Scope | Exit Bar / Guard |
| --- | --- | --- |
| **Pack 85-86 (Slice 1)** | Soft meteor-weighted native dim64 centroids | Beat `0.5007` native dim64 split-half bar; 0 per-row key folding; 0 dim64 stellation routing; 0 `photon_first`. |
| **Pack 87 (Slice 2)** | C11 pure-distance & 2-bitcount optional L1 accelerator | Exact 0-diff vs L0 on `384x64`, `1024x256`, and density edges; interleaved median-of-7 A/B. |
| **Pack 88 (Slice 3)** | F5 sibling-ham dedupe/diversity vs `ham<=20` | Hold full-index retrieval `same-domain@5 >= 0.5209`; hard separation of curated training set vs retrieval index. |
| **Pack 89 (Slice 4)** | 12-round `STE + JEPA` (`const lambda=0.5`) + `MathForge` scaling | Label `synthetic` + `watts_measured=False`; `FrameForge` arena untouched; `svd=False`. |
| **Pack 90 (Slice 5)** | Control-plane & `identity_v2` wrap | `11/11` drift mutations caught; 25 registry modules (`sea_slot_present=False`, `slot26_present=False`). |

### Explicitly Unmeasured / Future Hardware Claims (Not Proven on x86_64 Host)
- `32x`-at-4B efficiency, ARM64 NEON `87.81x`, and FastTouring `1.27x`
- Apple Silicon M4 end-to-end tok/s and wall-watts (45 W envelope)
- Bare-metal BIOS/UEFI kernel boot (`bios_kernel_boot=false`, `userspace_only=true`)
- `sqlite3.h` for `trit_mcpd` and Blender render/GLB binary verification
- Cloud-approval gated backlog: `JuniorMemSys` clone rename/edit, `JuniorOmega` e2e edit, Land/Sea 50/50 physics balance, and MSB handshake fleet vs canonical `gaia` seal-break.
