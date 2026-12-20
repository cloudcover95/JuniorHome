# Three-Layer Privilege Split — Own-Capital Quant

Protocol: goldend-osai-omega/1  
Status: additive patch. No capabilities removed.

## Regulatory lines (late 2026)

- Own-capital local quant/agent via regulated broker API: legal.
- Unfiltered / naked exchange access: prohibited (SEC Rule 15c3-5).
- Manipulative patterns (wash, spoof, layer, quote stuff): illegal.
- Third-party execution or personalized advice: registration required.
- Performance claims: actively policed.

## Layers landed in `kernel/stock/privilege_split.py`

1. **Signal / Research (read-only)** — emits `TradeIntent` (ticker, side, qty, limit, rationale). Holds zero broker write keys.
2. **Deterministic Risk Gate (hard code, no LLM)** — per-order notional cap, wash/self-trade guard, paper default, kill switch, immutable JSONL to `~/.juniorhome/gaia_mesh/stock_gate.jsonl`.
3. **Execution Adapter (least privilege)** — trade-only key, paper-first. Explicit toggle required for live.

## Audit notes (no removals)

- Equity execution must use official broker API, not HID/UI-macro.
- web3node (on-chain) stays fully decoupled from U.S. equity routing.
- Gate cannot be bypassed by agents or ternary loops.
- Public repos remain research/analytics SDKs — no hosted multi-user auto-execution, no personalized advice, no live-return claims.

All existing signal, research, and simulation capabilities stay intact.
