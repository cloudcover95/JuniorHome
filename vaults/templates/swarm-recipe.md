---
type: swarm-recipe
protocol: goldend-osai-omega/1
module: juniorcoach
runtime: vault
agents: [planner, executor, critic]
llm: bitnet-mlx-ternary
math: winsor-p95-trit-i2s
pack_tiers: [T0, T1, T2]
fieldcore: { n: 32, cap: 64, backend: trit-energy, storage: jsonl }
bind_host: "127.0.0.1"
rate: 0.05
flags: { mint: false, socket: false, fetch: false, ue5_launch: false, ml_kem: false }
gate: "python3 scripts/osai_gate_prod.py"
tags:
  - proto:goldend-osai-omega-1
  - math:winsor-p95-trit-i2s
  - tier:t0-t1-t2
  - net:loopback-127-0-0-1
  - mesh:gaia-jsonl
  - pq:hashlib-now-mlkem-false
  - iface:linux618-cli-mcp
  - git:additive-no-actions
  - module:juniorcoach
---
# {{title}}

## Objective
Define the local-first sovereign swarm intent (no network pulls, loopback-only MCP).

## Deterministic Flagstaff 6-Vote Gate & Receipt
- Protocol: `goldend-osai-omega/1`
- Pack Stage: `trit_pack_front.pack_before_layer` (`T0`/`T1`/`T2`)
- Receipt Mesh: `~/.juniorhome/gaia_mesh/juniorcoach_receipts.jsonl`
- Digest (`sha256` / `sha3_256` / `blake2b`, `ml_kem: false`): `{{receipt_hash}}`
- Metric (`bench_pipe` ms/note): `{{ms_per_note}}`

## Architecture Canvas
[[Canvas/{{title}}-Architecture]]
