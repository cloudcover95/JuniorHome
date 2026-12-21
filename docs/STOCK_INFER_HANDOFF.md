# Stock Infer Handoff

Protocol: goldend-osai-omega/1

- `consume_research` now ticks FieldCore on every payload
- `kernel/harness/from_stock.py` routes a payload to `infer_local`
- No model pull. Envelope id is optional and local.
