# JuniorHome

> Local-first JuniorCloud OS hub: JuniorOS Linux 6.18 overlay & GTK4 `.deb`, POSIX & Apple Silicon runtimes (`vault`, `media`, `notes`, `stock`, `cad`, `os`), `juniorctl` CLI, loopback `127.0.0.1` MCP (`.trit/mcp.toml` + C11/NEON `trit_mcpd`), `goldend-osai-omega/1` Flagstaff 6-vote gates, Winsor-P95 -> trit -> `I2_S` hex math, restored Desktop Audit UI, and pin-driven 25-public-repo module registry.

**JuniorHome** is the local-first OS control plane and compute hub for JuniorCloud LLC. It coordinates the **JuniorOS Linux 6.18 userspace overlay** (`cloudcover95/JuniorLLM` `rails/linux`: `os-release.junior`, `bitnetd.service`, `seccomp-bitnetd.json`, `vmlinuz: false`, `iso: false`) and native GTK4 `.deb` packaging (`native/packaging/build-deb.sh`) alongside POSIX and Apple Silicon runtimes (`vault`, `media`, `notes`, `stock`, `cad`, `os`). All daemons (`bitnetd` on `127.0.0.1:8765`, `i2sd` on `127.0.0.1:8767`, and the `.trit/mcp.toml` / `kernel/trit_mcp/` MCP harness) bind strictly to loopback, reject `docker.sock`, keep `ue5_launch: false`, and persist receipts to `~/.juniorhome/gaia_mesh/*.jsonl`.

## Architecture Surfaces (Unified `2026-12-24`)

| Layer | Path | Role |
| :--- | :--- | :--- |
| Desktop OS Audit UI | `ui/desktop.html` · `kernel/ui/desktop_server.py` | Restored April 18 dark IDE/Audit UI (`127.0.0.1:8765`, zero CDN, live pins/calendar (SVD legacy-guarded, off by default)) |
| Pin-Driven 25-Repo Registry | `config/pin_registry.toml` · `catalog/repos.json` · `scripts/pin_registry_inject.py` | All 25 live public `cloudcover95` repos + 8 Core-Value Tags + additive sprawl manifest |
| Compressed Engine Rails | `kernel/engines/{omni_svd_tda,omega_spatial_rail,fsd_drive_rail,coach_swarm_rail}.py` | TDA+FEP trit path (SVD legacy-quarantined: opt-in `JUNIOR_SVD=1` only, hard default `JUNIOR_SVD=0`), Omega G-code dry-run, FSD trit telemetry, Coach swarm |
| In-House LLM Stack (`ports-llm`) | `ports/{tok,fwd,train,pack}/` | Byte-level BPE + `tok_fast.c`, C ternary forward pass, NumPy trainer (legacy-quarantined; live training lanes are stdlib), local GGUF v3 packer |
| Native Linux Desktop & `.deb` | `native/{jhcore,jhapp,packaging}/` · `ports/{osai,scene}/` | GTK4 desktop app (`jhtheme`), `build-deb.sh`, `osai` guardrails, `FrameForge` CPU scene engine |
| C11/NEON `trit_mcp` & Gates | `kernel/trit_mcp/` · `ports/junioros_control_gate.py` · `src/juniorctl_recursive_pin.py` | Sub-ms `I2_S` semantic index, `T67+` recursive `juniorctl`, 6-vote Flagstaff AND gate |
| Linux Package Profiles | `scripts/build_linux_packages.py` · `config/image_profiles/` | Deterministic `junioros-6.18-lean` (6 pins) & `junioros-6.18-full` (23 buildable pins) manifests |

## Quick Launch & Verification

```bash
# Run full local-first control plane & engine gate
make gate

# Launch restored JuniorHome OS Desktop UI (strictly 127.0.0.1:8765, zero external CDNs)
python3 kernel/ui/desktop_server.py --port 8765

# Dry-run 25-repo pin audit & build Lean/Full Linux package manifests
python3 scripts/pin_registry_inject.py --workspace .. --home-repo JuniorHome-live --catalog-root-sprawl
python3 scripts/build_linux_packages.py --profile both --write-manifests
```

## Core-Value Tags (`goldend-osai-omega/1`)

`proto:goldend-osai-omega-1` · `math:winsor-p95-trit-i2s` · `tier:t0-t1-t2` · `net:loopback-127-0-0-1` · `mesh:gaia-jsonl` · `pq:hashlib-now-mlkem-false` · `iface:linux618-cli-mcp` · `git:additive-no-actions`

See [docs/LEAN_FULL_IMAGE_REPORT.md](docs/LEAN_FULL_IMAGE_REPORT.md) for the full 25-public-repo registry, empty/stub audit, Engines x Pipelines x Rails matrix, and Lean vs. Full profile breakdown.

SPDX-License-Identifier: MIT · MIT License · Copyright (c) 2026 JuniorCloud LLC (`cloudcover95`) · Local-first, `$0/mo`, loopback `127.0.0.1` only.
