# Stock Viewport (Home module)

Protocol: goldend-osai-omega/1

Thin 127.0.0.1 viewport over JuniorStock research receipts.

- Reads `~/.juniorhome/gaia_mesh/stock_gate.jsonl` and `paper_gate.jsonl`
- Does not place orders
- Does not load remote models
- Bind: 127.0.0.1 only

Legacy FastAPI dashboard and terraforming agent stay archived. This module replaces that surface.
