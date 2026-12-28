JuniorHome — Tech Sheet
<!-- adroit-equal: MIT where LICENSE present; loopback-only; goldend-osai-omega/1 -->

## Identity & Control Plane

| Field | Value |
| :--- | :--- |
| **Slot / Plane / Role** | `1` / `os` / sovereign OS control plane, registry index & local compute hub |
| **Package / Release Target** | `juniorhome` `v0.90.0` (`pyproject.toml`, `dependencies = []`, stdlib-first L0) |
| **Pin / Image Profile** | `pin:live` / `lean` (default) · `full` (6-plane workstation/edge profile) |
| **Runtime Planes (6)** | `os` · `vault` · `notes` · `stock` · `cad` · `media` |
| **Registry Authority** | `config/pin_registry.toml` (dynamic live pin table) & `catalog/repos.json` (`JuniorSOL` live; `JuniorSolana` archived) |
| **Federation Peers (Non-Slot)** | `goldend` (authoritative L3 C11/NEON kernel owner), `JuniorLand`, `JuniorSea`, `JuniorDeck` (`slot=None`, `pin:probe-only`) |
| **Registry Binding** | `kernel/runtimes/orchestrator.py` · `ui/desktop.html` · `kernel/ui/desktop_server.py` · `ports/osai` |
| **Protocol & Transport** | `goldend-osai-omega/1` · `rate = 0.05` · `bind = 127.0.0.1` loopback / stdio MCP (`2026-07-28`) |
| **Locked Safety Flags** | `mint`, `socket`, `fetch`, `model_pull`, `ue5_launch`, `ml_kem`, `usgs_fetch`, `docker_default`, `parquet`, `svd` (`JUNIOR_SVD=0`) = `false` |
| **Snapshot Counts (Last Scan)** | `2637` Python files / `24` test files · `README.md` `3632` B *(re-verify locally; not re-scanned here)* |
| **License** | `LICENSE` present (MIT) |

---

## Core Architecture & Verified Module Map

| Layer | Canonical Paths | Scope & Enforced Invariants |
| :--- | :--- | :--- |
| **Gaia Mesh & Ledgers** | `brain/gaia_bus.py`, `ports/gaia_proto.py`, `scripts/climbs_gaia_prod.py`, `scripts/gaia_dash_prod.py`, `scripts/advance_deck_controls_gaia_helper_separate_named.py` | Append-only hash-chained JSONL under `~/.juniorhome/gaia_mesh/*.jsonl`; `gaia_tick` damping `max(0.35, round(scale * 0.97, 6))`; `parquet=false` |
| **Ternary Math & STARS** | `kernel/bench/trit_score_filter.py`, `kernel/bench/horizon_trit_math.py`, `goldend/stars/{bitcos_codec,trit_layout_router}.py`, `kernel/c11/tritpack_pure_dist.{h,c}` | Winsor-P95 → `junior_absmean` (frozen symbol) → `{-1, 0, +1}` → `gaia_i2s` / `base243` / `BITCOS` (`[0.375, 0.40]` hysteresis); exact route key `11*dot - 9*ham`; zero-FN energy bound `min(E_q, E_r) < theta_dot` |
| **FieldCore & MemSys** | `ports/brain/memsys_palace.py`, `ports/brain/memsys_context_culler.py`, `kernel/engines/fetch_adapter.py` | Hot `FieldCore` (`n=32, cap=64`, `trit-energy`) + verbatim JSONL Memory Palace; `i2s_hamming_batch` parity; `binary_opaque` veto on `.gguf`/`.int8`/`.blend`/`.glb`/`.stl`/`.parquet` |
| **MCE, MCP & Desktop UI** | `kernel/ui/desktop_server.py`, `ui/desktop.html`, `kernel/ui/identity_binding.py`, `ports/mcp_os_mce_rail.py`, `kernel/trit_mcp/` | Loopback `127.0.0.1` read-only status & zero-CDN single-file UI; `apply=False` default over HTTP (`PUT`/`DELETE` → `405`); `kernel._brain_guard` keeps `ports.osai.mce` unloaded on cold `import kernel` |
| **Orchestration, GEP & Scheduler** | `ports/constellation_orchestrator.py`, `ports/drive_sceneforge_swarm.py`, `ports/agent/envelope.py`, `scripts/jh_workflow_gate.py`, `scripts/variant_pipe_builder.py` | 5-pipe deterministic builds (`SOURCE_DATE_EPOCH=0`); ET cadence (`America/Indiana/Indianapolis`), `07:05–09:05 ET` quant hold, thermal shedding (`>=72°C` CAD / `>=84°C` Track C), LIFO saga rollback |
| **JuniorOS & Hardware** | `junioros/thermal_power_governor.py`, `junioros/envelope_worker.py`, `scripts/kernel_gate_v01.sh` | Linux `6.18.70` target (`v00` SeaBIOS golden `b46e52d5792bbc3e`, `v01` headless serial, `v02` `virtio-vsock`, `v03` UEFI); Landlock/seccomp child isolation; `ports.imager` kept separate from `ports.imager_og` |

---

## Protected & Quarantine Boundaries

* **Protected Immutable Files (Zero Silent Edits):** `config/pin_registry.toml`, `ui/desktop.html`, `kernel/bench/trit_score_filter.py`, `kernel/ui/identity_binding.py`.
* **Hard Quarantine / Zero-Trust Skip Set:** `01_Legal/`, `02_Assets/`, `Financial/`, `juniorcloud-ops/`, `JuniorSolana/` (archived), `.env`, `docker.sock`, compiled shared libraries (`.so`/`.dylib`/`.dll`), and raw weights (`.gguf`/`.parquet`/`.iso`/`.img`).
* **Non-Merge Doctrine:** Keep `JuniorHome/bench/landsea/envelope.py` self-contained and separate from `goldend/src/goldend/compute_envelope.py`; validate convergence strictly via parity audits.

---

## Run & Verification (Verified Paths — Not Executed Here)

* **Primary Entrypoints:** `kernel/runtimes/orchestrator.py`, `kernel/ui/desktop_server.py`, `scripts/osai_gate_prod.py`, `ports/mcp_os_mce_rail.py`, `ports/agent/envelope.py`, `kernel/bench/trit_score_filter.py`, `kernel/ui/identity_binding.py`, `scripts/jh_workflow_gate.py`, `scripts/variant_pipe_builder.py`.
* **Legacy Probe Artifacts (Passive — Not Primary Entrypoints):** Root-level dated `advance_asahi_mlx_*_named_202612*.py` scripts are historical probe/seal snapshots retained for audit lineage only.
* **Verified Test Suites:**
  * Core & Kernel: `catalog/test_catalog.py`, `junioros/tests/test_thermal_power_governor.py`, `kernel/tests/test_linux_kernel_infra.py`, `kernel/trit_mcp/tests/test_mcp_stdio.py`, `native/tests/test_depth_core.py`, `native/tests/test_jhcore.py`
  * Surface & Subsystem: `kernel/ui/test_desktop_server.py`, `kernel/ui/test_package_v00.py`, `ports/test_constellation_orchestrator.py`, `ports/test_drive_sceneforge_swarm.py`, `bench/test_stars_packing.py`
* **Recommended Verification Commands (Dual `PYTHONPATH` + Cold-Import + Flagstaff Gate):**

```zsh
# 1. Run stdlib unittest across BOTH PYTHONPATH orders (catches ports/brain shadowing)
for pp in "." "ports:."; do
  PYTHONPATH="$pp" python3 -P -m unittest -v \
    catalog/test_catalog.py \
    junioros/tests/test_thermal_power_governor.py \
    kernel/tests/test_linux_kernel_infra.py \
    kernel/trit_mcp/tests/test_mcp_stdio.py \
    kernel/ui/test_desktop_server.py
done

# 2. Or pytest if installed, else Flagstaff 6-vote AND gate + core selftests
python3 -P -m pytest -q || python3 -P scripts/osai_gate_prod.py
python3 -P kernel/bench/trit_score_filter.py
python3 -P ports/agent/envelope.py --selftest
python3 -P ports/mcp_os_mce_rail.py --selftest

# 3. Verify cold import budget & lazy brain guard (ports.osai.mce must stay unloaded)
python3 -P -c 'import sys, time; t0=time.perf_counter(); import kernel; print(round(time.perf_counter()-t0, 5), "mce_loaded:", "ports.osai.mce" in sys.modules)'
Serve Policy: Loopback 127.0.0.1 only (never 0.0.0.0); use transient self-checks (127.0.0.1:0 in tests) and terminate cleanly after verification.

Honest Labels & Delivery Invariants
Measurement Integrity: watts_measured = false and m4_claimed = false unless physically wall-metered on a named host; report real wall-clock bench_pipe_ms_per_note (no synthetic multipliers or extrapolated FAISS/speedup claims).

Dual I2_S Wire Contract: Internal gaia_i2s (0→00, +1→01, -1→10, LSB-first; [0, 1, -1, 0] → 24) for kernel/MCE/MCP/receipts/UI; explicit labelled ms_i2s (-1→00, 0→01, +1→10; same vector → 49) strictly at bitnetd/GGUF/cache boundaries. Never flip silently; ternary_as_key = false (never use I2_S hex as a chain address or KEM key).

Cryptographic Seals: Authoritative 64-hex close_256 (sha256 / sha3_256 / blake2b); 16-hex close is a legacy display alias only. ml_kem = false in core goldens.

# JuniorHome — Tech Sheet
<!-- adroit-equal: MIT where LICENSE present; loopback-only; goldend-osai-omega/1 -->
| Field | Value |
|---|---|
| Slot / plane / role | 1 / os / index |
| Pin / image | pin:live / lean |
| Registry binding | `kernel/runtimes/orchestrator.py ui/desktop.html ports/osai` |
| Protocol | `goldend-osai-omega/1` rate `0.05` bind `127.0.0.1` |
| Flags | mint/socket/fetch/model_pull/ue5_launch/ml_kem = false |
| Python files / test files | 2637 / 24 |
| README bytes | 3632 |
| LICENSE file | present |
| Gaia modules | `brain/gaia_bus.py`, `ports/gaia_proto.py`, `scripts/advance_deck_controls_gaia_helper_separate_named.py`, `scripts/climbs_gaia_prod.py`, `scripts/gaia_dash_prod.py` |

## Run / test (verified paths, not executed here)
- Entry candidates: `README.md`, `SECURITY.md`, `advance_asahi_mlx_named_20261215.py`, `advance_asahi_mlx_probe_only_local_arch_named_20261218.py`, `advance_asahi_mlx_probe_only_local_arch_seal_named_20261221.py`, `advance_asahi_mlx_probe_only_local_cpu_count_seal_named_20261223.py`, `advance_asahi_mlx_probe_only_local_machine_processor_seal_named_20261224.py`, `advance_asahi_mlx_probe_only_local_machine_seal_named_20261220.py`, `advance_asahi_mlx_probe_only_local_machine_seal_named_20261223.py`, `advance_asahi_mlx_probe_only_local_os_release_seal_named_20261220.py`, `advance_asahi_mlx_probe_only_local_platform_node_seal_named_20261224.py`, `advance_asahi_mlx_probe_only_local_platform_score_named_20261219.py`
- Tests: `catalog/test_catalog.py`, `junioros/tests/test_thermal_power_governor.py`, `kernel/tests/test_linux_kernel_infra.py`, `kernel/trit_mcp/tests/test_mcp_stdio.py`, `native/tests/test_depth_core.py`, `native/tests/test_jhcore.py`
- Test cmd: `python3 -m pytest -q` if pytest installed, else sandbox swarm plane vote.
- Serve: loopback only; never 0.0.0.0. Transient self-check, kill after.

## Honest labels
- Watts measured=false unless wall-measured on named host.
- I2_S internal gaia mapping (-1→10,0→00,+1→01 LSB-first); MS mapping only at GGUF/bitnetd export.
- No commits from automation; milestone pack/email deployment.
