# JuniorStock Modernization Plan

Protocol: goldend-osai-omega/1  
Date: 2026-12-20

## Context

JuniorStock is more developed than the April 2026 JuniorStock_SDK stubs, but the audit shows scaffolding, stubs, simulated data, and an unwired privilege-split gate. This plan modernizes it into the current JuniorCloud SDK without removing capabilities.

## Constraints (from operator)

- **crispy-mouse**: optional, end-user only. Not on the equity path. HID/UI macros stay prohibited for equity trades.
- **UI**: move dashboard / terraforming UI into a JuniorHome module (thin 127.0.0.1 viewport). JuniorStock keeps the research/signal core.
- **Robinhood execution**: add as an execution adapter for Grok bot / local OSai+ agent workflows. Must pass the privilege-split gate. Paper default.
- **Paper-mode risk gate**: runtime lives in a test/training directory and ledger, not on the live path.

## Phase 0 — Stabilize (no behavior change)

1. **Import hygiene**
   - Resolve `juniorstock/` root shadowing `src/juniorstock/`.
   - Fix `bitnet_bridge.py` `HAS_MLX_LM` global-before-use.
   - Add missing typing imports (`Any`, `Dict`) in second_brain modules.
   - Remove or stub the nonexistent `parquet_schema_evolution` import.
2. **Placeholder cleanup**
   - Replace literal placeholder text in `__init__.py`, `orchestrator.py`, `examples/portfolio_run.py`, `ROADMAP.md`, `SETUP_GITHUB.md` with minimal valid stubs or real pointers.
   - Quarantine `agents/safety_sovereign_long_horizon_agent.py` until it parses.
3. **Config**
   - Align `config/loader.py` with existing `system_params.toml` (or add `config/default.yaml`).
   - Declare real deps in `pyproject.toml` (`yfinance`, `requests`, `mlx`, `pyserial` as optional).

## Phase 1 — Privilege split and paper gate

1. **Wire `kernel/stock/privilege_split.py`**
   - JuniorStock signal path emits `TradeIntent` only.
   - Gate enforces: paper default, side normalization (`buy`/`sell`), wash-trade check against recorded paper orders, aggregate cap, input validation (price > 0, qty > 0, side in {buy, sell}).
   - `set_live()` requires an explicit operator env/hardware toggle. No silent live.
2. **Paper-mode runtime → training ledger**
   - New: `JuniorHome/kernel/train/paper_gate_runtime.py` (or `rd/terraform_pack/training/paper_gate/`).
   - Runs the gate against recorded intents.
   - Appends every decision to `~/.juniorhome/notes/quant_brain/paper_gate.jsonl` and emits a Gaia receipt.
   - Used by phase-0/1 tests and by bot/agent dry-runs.
3. **Rate throttle**
   - Implement the documented rate limit inside the gate (token bucket or simple interval). Default compatible with rate 0.05 marker.

## Phase 2 — Execution adapters

1. **Layer 3 adapter interface**
   - `execute(intent) -> receipt` only after gate pass.
   - Adapters: `paper`, `robinhood` (optional), future broker.
2. **Robinhood adapter**
   - For Grok bot / local OSai+ agent workflows.
   - Own-capital only. Credentials from operator env, never committed.
   - Paper endpoint preferred; live requires the same explicit toggle as `set_live()`.
   - Every call writes a Gaia receipt (intent hash, gate result, broker order id or refusal).
3. **crispy-mouse**
   - Remains an optional HMI under Home `os` / `media`.
   - Explicitly excluded from equity execution path. Document in `STOCK_PRIVILEGE_SPLIT.md`.

## Phase 3 — UI into Home module

1. **Move UI**
   - Current FastAPI/WebSocket dashboard and terraforming agent become `JuniorHome/kernel/ui/stock_viewport/` (or `ports/stock_ui/`).
   - Bind 127.0.0.1 only.
   - JuniorStock exposes a local status/receipt feed; Home renders it.
2. **No model pull in UI agent**
   - Replace `mlx_lm` Llama load in `QuantTerraformingAgent` with the local inference harness (`kernel/harness/local_infer.py`) or a static template path.
   - `model_pull` stays false.

## Phase 4 — Data and math

1. **Feeds**
   - Keep yfinance (or operator-supplied CSV) for research.
   - Fix 1D indexing crash in `run_juniorstock.py`.
   - Simulated/random loops stay available but labeled `sim` and excluded from paper-gate ledger unless explicitly requested.
2. **Ternary path**
   - ATML / TernaryLinear can stay for MLX users.
   - Add a stdlib/I2_S pack path (Winsor-P95 → trit) so the same signals can land in tritvec without MLX.
   - UniversalAssetNode output can be packed and inserted into tritvec for indexing.
3. **SVD**
   - Existing SVD manifold code can remain for research.
   - New default path for Drive-style and signal packing is the trit kinematic / I2_S path already used in JuniorDrive.

## Phase 5 — Stubs and swarm

1. **ExecutionGate**
   - If human-in-the-loop is enabled, return False until explicit confirm. Do not return True by default.
2. **CrispyMouseExecute**
   - Remove from equity swarm or gate behind an explicit non-equity flag.
3. **entropy_loop, drm_verifier, zero_trust_kernel, omni_math betti, topo_lsh**
   - Either implement the minimal real path or mark `status: stub` in a manifest so the gate and tests can skip them.
4. **Swarm daemon**
   - Fix import breakage first. Then point consensus at the privilege-split gate instead of hardcoded `EXECUTE_LONG`.

## Tooling pipeline

| Step | Tool | Output |
|------|------|--------|
| 1 | `make gate` / existing umbrella | Import and syntax clean |
| 2 | Paper-gate runtime | `paper_gate.jsonl` + Gaia receipts |
| 3 | Trit pack of signals | tritvec entries |
| 4 | Home stock viewport | 127.0.0.1 UI reading receipts |
| 5 | Robinhood adapter (opt-in) | Gate-passed orders, receipted |

## Compliance

- Own-capital research by default.
- Paper default. Live requires explicit operator toggle.
- No third-party execution, no personalized advice, no performance claims.
- On-chain / wallet paths stay decoupled from equity routing.
- HID macros not used for equity orders.

## Order of work

1. Phase 0 (imports, placeholders, config)
2. Phase 1 (wire gate, paper runtime + ledger)
3. Phase 3 (UI to Home) in parallel with Phase 2 (Robinhood adapter skeleton)
4. Phase 4 (feeds, trit pack)
5. Phase 5 (swarm and stubs)

No capabilities removed. Additive. Protocol locks held.
