# Layer audit 2026-12-27

Protocol: goldend-osai-omega/1. Rate 0.05. model_pull false.

Three diffs audited, tested, and landed. Aligned to JuniorHome.

| Diff | Repo | Commit | Tests |
|------|------|--------|-------|
| envelope-opt | goldend | `81ac742` | 9/9 unittest PASS |
| land-pin-envelope | JuniorDrive | `64083f3` | 10/10 unittest PASS |
| muse-split-check | JuniorHome | `2a77e51` | compile PASS |

## What each does

- `goldend.swarm_envelope`: each land/sea swarm peer runs on the layer `compute_envelope.place` picks. Land and Sea use L1 when numpy is present, with parity vs L0. trit_infer uses L3 only when the C library loads. Fallback to L0 on missing layer, forced L0, or parity fail. C kernel stays in goldend.
- `goldend.trit_native`: L3 probe adapter. Without it, `compute_envelope.probe` always reported L3 absent.
- `JuniorDrive.core.land_pin_envelope`: land-side pin reports L0 default, L1 optional, c_kernel false. L1 kept only on exact parity with the repo's own `trit_kinematic`.
- `JuniorHome.scripts.muse_split_check`: read-only check of the 4-repo split. Home is not a Linux kernel tree. Land and Sea are not C kernels. No HID on equity. No M4 benches on x86 without a rerun.

## Alignment

- Home is the session and the checker. It does not own the C kernel.
- Land pins: JuniorOmega, JuniorEngrTools, JuniorClimbs, JuniorDrive. Drive is the first to report its envelope.
- No sea-only pin.
- Watts unmeasured. Host timings only.
