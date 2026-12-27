# Envelope Parity Note — JuniorHome vs goldend (2026-12-27)

- **Protocol:** goldend-osai-omega/1 · **Rate:** 0.05 · **Bind:** 127.0.0.1
- **Flags:** mint=false, socket=false, fetch=false, model_pull=false, ue5_launch=false, ml_kem=false, svd=false, parquet=false, watts_measured=false
- **Verdict:** **Converged, not identical — do not merge.**

| Surface | Path | Input Surface | Placement Doctrine | Ownership / Registry |
| :--- | :--- | :--- | :--- | :--- |
| **JuniorHome LandSea Envelope** | `JuniorHome/bench/landsea/envelope.py` | Local physics rollouts (land flat/terrain, sea hydro drag/current), `trit_score_filter` 33/40 | land: L0 required, L1 optional · sea: L0 required, L1 optional · trit_inference: L0 default, L3 optional | JuniorLandSea `slot=None`, `pin:probe-only`; `config/pin_registry.toml` locked at 25 modules (0 sea slots, no slot 26) |
| **goldend Compute Envelope** | `goldend/src/goldend/compute_envelope.py` | Placed-compute swarm descriptors, I2_S / base243 trit kernels, L3 inference dispatch | Same L0 / L1 / L3 tiering (`no_svd=true`, `scaling_bounds="derived-or-unmeasured"`) | `c_kernel_owner = "goldend"` (authoritative L3 C/NEON owner; JuniorHome C11 remains optional L1 accelerator only) |

## Why converged, not merged

Both surfaces agree on the tier names and on who owns the C kernel, but they do not share an input surface. JuniorHome's envelope scores local Land/Sea physics rollouts and the trit score filter. goldend's envelope describes placed-compute swarm jobs and L3 inference dispatch. Copying one file over the other would either pull goldend into JuniorHome selftests or drop the Land/Sea rollout inputs. The shared contract is the tiering (`L0` required/default, `L1` optional accelerator, `L3` owned by goldend) and the honesty flags, not a single implementation.

## Non-Merge Rules

1. Keep `JuniorHome/bench/landsea/envelope.py` self-contained so JuniorHome selftests pass with zero goldend clone/install.
2. Verify convergence via read-only parity audits (`GET /api/tritpack/status`, `GET /api/tritpack/hardware-layer`, `GET /api/identity/status`) rather than cross-repo file copies or silent merges.
3. Any registry expansion for JuniorLand, JuniorSea, or goldend requires: probe-only identity seal -> parity bench vs local surface -> explicit Cloud approval -> pin slot assignment.
4. `config/pin_registry.toml` stays locked at 25 modules, 0 sea slots, and no slot 26. JuniorLandSea remains `slot=None`, `pin:probe-only`.

## Additive Update: 28-Slot Pin Promotion & Layered MCE <-> JuniorLLM Carrier

- `config/pin_registry.toml` promoted from 25 to **28 public repo slots** while keeping slots 1–25 completely intact (slot 5 `JuniorMemSys`, slot 17 `JuniorDrive`, slot 25 `JuniorSolana` `pin:archived-do-not-build`):
  - **Slot 26:** `JuniorLand` (`cloudcover95/JuniorLand`, `os`, `L0/L1` land physics & `Touring` carrier peer)
  - **Slot 27:** `JuniorSea` (`cloudcover95/JuniorSea`, `os`, `L0/L1` sea main kernel filter & `SeaCraft` peer)
  - **Slot 28:** `goldend` (`cloudcover95/goldend`, `os`, authoritative `L3` C11/NEON kernel owner)
- Combined `JuniorLandSea` remains `slot=None` / `no-slot` / `pin:probe-only` across all three identity surfaces (`no_drift`, `auto_repair: false`).
- `kernel/engines/carrier_layer.py` unifies the `L0 -> L1 -> L3` carrier optimization across `ports/osai/mce.py` and `src/juniorllm/memory/memory_backend.py` without merging `JuniorHome` and `goldend` envelopes or tracking any `.so` artifacts in Git.
