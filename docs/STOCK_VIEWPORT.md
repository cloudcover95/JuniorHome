# Stock Viewport

Protocol: goldend-osai-omega/1

```bash
python -m kernel.ui.stock_viewport.serve
```

- Binds **127.0.0.1:8765** only
- `GET /` static page
- `GET /status` recent gate, paper, and adapter ledgers
- Does not place orders
- Does not load models

JuniorStock research receipts are visible here. Execution stays behind the privilege-split gate.
