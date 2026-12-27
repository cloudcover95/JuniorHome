# Layer audit 2026-12-27

Protocol: goldend-osai-omega/1. Rate 0.05. model_pull false. Bind 127.0.0.1.

## Landed

| Repo | Commit | What |
|------|--------|------|
| goldend | `81ac742` | swarm peers on placed layer. 9/9 |
| JuniorDrive | `64083f3` | land-pin envelope. 10/10 |
| JuniorOmega | `bf1a634` | land-pin envelope. hampel L0/L1 exact. 11/11 |
| JuniorClimbs | `204d6c9` | land-pin envelope. trit pack L0/L1 exact |
| JuniorEngrTools | `816ff2c` | land-pin envelope. tip deflection L0/L1 exact. beam_deflection is not the L1 path |
| JuniorSea | `65c87eb` | domain envelope. not a registry slot |
| JuniorHome | `2a77e51` | muse split check |

## Split

- C kernel is goldend only.
- Land pins: JuniorOmega, JuniorEngrTools, JuniorClimbs, JuniorDrive. All report L0 default, L1 optional, c_kernel false.
- Sea has no registry slot. `juniorsea.domain_envelope` reports domain=sea, registry_slot=false.
- Home is the session, not a Linux kernel tree.
- No HID on equity. Watts unmeasured. No M4 numbers on x86 without a rerun.
