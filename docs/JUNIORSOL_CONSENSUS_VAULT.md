# JuniorSOL Consensus Vault (Own-Capital Research)

Protocol: goldend-osai-omega/1

## Scope

Local recording of JuniorSOL research signals into:

- Gaia mesh receipts
- Pin / vault ledger (`sol_vault.jsonl`)
- Obsidian group `sol/`

## Compliance constraints (late 2026)

- Own-capital research only.
- Non-custodial. No third-party funds, no pooling, no credit-union charter claims.
- Paper default. Explicit operator toggle required for any live path.
- No personalized advice. No performance guarantees.
- On-chain paths stay decoupled from U.S. equity routing (see web3node note).
- Does not constitute a regulated credit union, broker-dealer, or investment adviser.

## Module

`kernel/sol/consensus_vault.py` — `record_signal(ticker, side, rationale, paper=True)`

Uses existing consensus close and Gaia emitter. No new runtime. No model pull.
