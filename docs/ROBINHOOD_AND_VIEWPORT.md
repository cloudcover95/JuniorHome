# Robinhood Adapter + Stock Viewport

Protocol: goldend-osai-omega/1

## Adapter

`kernel/stock/robinhood_adapter.py`

- `execute(ticker, side, qty, limit_price, rationale, live=False)`
- Always runs the privilege-split gate first
- Paper by default
- Live only if `live=True` and `RH_LIVE=1`
- Skeleton does not call the broker until an operator wires credentials
- Writes `~/.juniorhome/gaia_mesh/robinhood_adapter.jsonl`

## Viewport

`kernel/ui/stock_viewport/`

- `status.py` — reads gate, paper, and adapter ledgers
- 127.0.0.1 only
- No order placement
- No model pull

Own-capital research. No third-party execution. No HID for equity.
