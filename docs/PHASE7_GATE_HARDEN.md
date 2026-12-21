# Phase 7 — Gate Hardening

Protocol: goldend-osai-omega/1

`kernel/stock/privilege_split.py` now enforces:

- Side normalization
- qty > 0 and price > 0
- Per-order notional cap
- Aggregate cap across open orders
- Rate throttle (`min_interval_s`, default 0.05)
- Wash guard
- Paper records open orders (so wash checks work in paper)

Viewport: `kernel/ui/stock_viewport/index.html` — static 127.0.0.1 page. No order placement.
