# Quant Brain Obsidian Vault & Ledger

Protocol: goldend-osai-omega/1

## Location

`~/.juniorhome/notes/quant_brain/`

- `notes/` — Markdown files (Obsidian-compatible)
- `ledger.jsonl` — append-only structured log

## Bridge

`kernel/notes/quant_brain_obsidian.py`

- `write_signal_note(ticker, signal, rationale, meta)`
- `append_ledger(entry)`
- `record_intent_decision(intent, decision)` — called after the privilege-split gate

## Wiring

- JuniorQuant / JuniorStock signals emit TradeIntent
- Deterministic gate evaluates
- Decision is written into the vault as both Markdown and JSONL
- Harness ticks already emit Gaia receipts; quant decisions can be cross-referenced by close hash

Local only. No cloud sync required. Air-gap friendly.
