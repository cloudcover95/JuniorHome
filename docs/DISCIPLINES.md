# Discipline map — production and bootable OS

Updated 2026-12-15. Additive. Does not override ROADMAP.md.

## Goals
- Production AAAA-grade suite: fail-closed checks, self-tests, no stubs.
- Bootable JuniorOS Linux: juniorctl on PATH, bitnetd 127.0.0.1:8765, i2sd 127.0.0.1:8767, no docker.sock, overlay base (Debian systemd / Alpine OpenRC).

## Disciplines and next work

| Discipline | Owner | Next real item | Not allowed |
|---|---|---|---|
| OS overlay | Handshake & Ports | juniorctl skill-pin height + hardened bitnetd.service receipt | status stubs, 0.0.0.0 |
| Trit / I2_S | Trit Pack & I2_S | JTR1 pack that self-tests against a fixed vector | GGUF download |
| Rate lock | Side-Commit & Rate Lock | side-commit sha256(prev\|\|pack\|\|text)[:16] beside the pack | wrapper on path/chain_record |
| Quant error | Winsor & Quant Error | Winsor gamma with measured error bound | night drift without a number |
| Audit | Quant Chief | tip age + rate drift only | any commit |
| Verify | Quant Verifier | last-24h --selftest | any commit |
| Automations | commit-build-check, juniorhome-build-slice | one real check per run, skip if today's tip already has one | naming a ROADMAP line as the whole file |

## Roadmaps in play
- JuniorHome docs/ROADMAP.md — T13+, GGUF, i2sd, Asahi, UE5
- BitNet-mlx ROADMAP.md — local trit / I2_S
- JuniorLLM BETA_TO_OS (when present) — live beta handshakes

## Status
Bots last turned mid-October 2026. Automations produced 413 JuniorHome commits since Dec 1, mostly named stubs. Direction is now one real check per run.
