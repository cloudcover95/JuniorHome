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
- slice/20261224-fullstack-desktop-pin25 — unified stack + `ports/agent` + `ports/brain`

## Phase 4 — Agentic Observe-Act, Calc Fast-Path & `agy_local` (`ports/agent/`)
- Narrow serial window: `0.5–3.0 s` per observe-act cycle (`0.3–1.0 Hz` sustainable inside `~45 W` envelope; agent peak `10–20 W`).
- LibreOffice Calc fast-path (`UNO/Python`, `openpyxl`, or built-in stdlib OOXML/ODF/CSV safe-AST formula evaluator): `< 100 ms`, `0` vision tokens.
- Serial single-cursor fallback (`fcntl.flock` + `threading.Lock`) strictly reserved for UI surfaces lacking API exposure.
- Local Antigravity SDK wrapper (`scripts/agy_local.py` -> `LocalOpenAIAgentConfig.lightweight()` + `juniorhome_trit_mcp` stdio): rejects nonexistent `qwen:12b`; validated 16 GB M4 tags `qwen3.5:9b`, `gemma4:12b`, `bonsai-2:27b`, `qwen3:14b`, `junior-bitnet-4b-tq2` strictly on `127.0.0.1` (`OLLAMA_KV_CACHE_TYPE=q8_0`).

## Phase 5 — Unified Fetch, MemSys MSIS Palace, Obsidian Close-Ledgers & 4B Brain (`ports/brain/`)
- `kernel/engines/fetch_adapter.py`: offline `JuniorFetchIndexer` (`I2_S` Hamming search, air-gap safe).
- `ports/brain/memsys_palace.py`: `wing/hall/room` memory palace, `msis_commit` (`Q=8380417`), short->long->episodic consolidation, JSONL KG.
- `ports/brain/obsidian_ledger.py`: `goldend-osai-omega/1` Markdown notes + `sha256(prev || pack || text)[:16]` close chain matching `ports.osai.vault.verify_close_chain()`.
- `ports/brain/brain_4b.py`: exact `junior_bitnet_4b` 16 GB M4 budget (`3.322B` params, `3.657 GB` @ 32K ctx) + live BPE -> STE -> GGUFv3 `TQ2_0` -> C99/NEON `fwd.c` harness.

## Phase 6 — JuniorMCE × Temporal (MIT) × Activepieces (MIT) Tri-Pack & 4B Swarms
- `brain/` (`gaia_bus`, `stellation_gravity`, `compute_head_registry`, `architecture_graph`, `replay_verifier`, `mce_contract`, `subagent_4b_swarm`, `olympus_swarm_runner`): 22-ledger Gaia spine, canonical `I2_S` (`0->0, +1->1, -1->2`), zero-SVD (`web3node_stellations_only` FP32 exception).
- `web3node/` (`inference_viewports`, `mce_node`): 5-viewport math (`rotations`, `state`, `phase`, `integrity`, `match`) + `Web3NodeMCEClone`.
- `ports/workflows/` (`temporal_trit_durable`, `activepieces_trit_flows`, `tri_pack_orchestrator`): SQLite WAL durable event replay + LIFO saga compensations, 6 local Activepieces pieces + `07:05–09:05 ET` quant-window guard + MCP Toolkit auto-export.
- `scripts/automate_4b_campaign.py`, `ports/osai/mce.py`, `native/jhapp/mce_screen.py`, Desktop `POST /api/mcp` (`Origin` 403 guard).
- `BitNet-mlx` (`443987e`): `engine_metrics.py`, `trit_pack_4b.py`, `recipe_engine.py`, `i2sd_loopback.py` (`:8767`), `bitnetd_loopback.py` (`:8765`).

Verification before any merge:
- git diff main..<branch> --stat → zero model files, zero JS, zero secrets for jhfix; only additive scaffolding for ports-llm.
- Every new listener binds strictly to 127.0.0.1.
