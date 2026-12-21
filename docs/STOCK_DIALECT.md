# Stock Dialect

Protocol: goldend-osai-omega/1

`kernel/stock/dialect.py`

- dialect: `goldend`
- op: `stock.research`
- sig: 16-hex over asset + action

Check:

```bash
python -m kernel.checks.stock_phase_check
```

Covers side normalization, paper pass, invalid side, zero qty, and dialect identity. No broker.
