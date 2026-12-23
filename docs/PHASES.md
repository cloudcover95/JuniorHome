# Phased Plan (locked)

Protocol: `goldend-osai-omega/1`  
Bind: `127.0.0.1` only. No JavaScript. Additive only. Never touch main.

## Phase 1 — Systems-Native CPU Fork for FrameForge
- Extract deterministic game/physics tick + ternary input into standalone native CPU process (C/Python) on 127.0.0.1.
- Fixed contract: state and actions over goldend-osai-omega/1.
- Same CPU loop becomes the harness for later in-house compute benchmarks.
- HUD (maroon/amber) deferred as read-only client until CPU fork + jhfix pass clean-copy tests.

## Phase 2 — ports-llm coexistence with Ollama / local stack
- Unified loopback router: ports-llm and Ollama (or llama-server) behind same 127.0.0.1 dispatch.
- Ollama handles heavy daily prompting/research now; ports-llm matures tokenizer → GGUF header → I2_S / trit forward pass.
- Shared gate: both go through osai_gate_prod.py.
- Real metrics only: bench_pipe latency (ms/note, tok/s, RSS delta).

## Phase 3 — JuniorCloud & Linux kernel infrastructure
- POSIX-first core (standard C/C++/Python, loopback TCP or Unix domain sockets).
- Same binaries deploy to Linux nodes without rewrite.
- User-space compute (ports-llm, goldends, Ollama) separated from lower-level Linux kernel/hardware work via explicit IPC and config files.

## Current branches (private JuniorHome)
- ports-osai — ports/osai core
- jhfix — Climbs + safety fixes
- ports-llm — tokenizer, forward pass, trainer, GGUF save
- jhtheme — goldend
- native-scene-jhcore — scene + jhcore + native app
- scene-cpu (in flight) — CPU fork

Verification before any merge:
- git diff main..<branch> --stat → zero model files, zero JS, zero secrets for jhfix; only additive scaffolding for ports-llm.
- Every new listener binds strictly to 127.0.0.1.
