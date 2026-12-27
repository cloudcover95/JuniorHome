# Compute envelope

Protocol: goldend-osai-omega/1

Architecture is layered. Placement is what was missing.

| Layer | Impl | Bound | Always |
|-------|------|-------|--------|
| L0 | stdlib I2_S | CPU | yes |
| L1 | numpy | CPU | optional |
| L2 | MLX | Apple Silicon | optional |
| L3 | C11/NEON goldend_trit | CPU | optional, goldend only |

| Domain | Default | Optional | C kernel |
|--------|---------|----------|----------|
| land | L0 | L1 | no |
| sea | L0 | L1 | no |
| trit_infer | L0 | L3 | only when L3 is present |
| home | L0 | — | no |

Land is CPU-bound. Sea is CPU-bound. Sea is heavier, not off-CPU.
No bench is claimed here. M4 numbers do not apply to x86 without a rerun.
