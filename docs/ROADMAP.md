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
