# Robinhood Grok Hook

Protocol: goldend-osai-omega/1

JuniorStock `hooks/robinhood_grok.py` is a research hook only.

- Paper
- Local gate
- Does not call the 2026-12-17 Trading MCP plugin

Any live path stays in `kernel/stock/robinhood_adapter.py` behind the privilege-split gate and `RH_LIVE=1`. Not enabled by default.
