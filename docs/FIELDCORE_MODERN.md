# FieldCore (Modernized)

Protocol: goldend-osai-omega/1

## Constants

- `n = 32`
- `cap = 64`
- `backend = trit-energy`

## Module

`kernel/fieldcore/core.py`

- `tick(values, runtime, pin)` — packs up to cap values via Winsor-P95 → I2_S, emits Gaia receipt, writes vault note
- `status()` — returns constants
- Uses `secure_entry()` so model_pull/mint/socket stay false

## Alignment

- Trit pack path matches the current kernel
- Receipt standard applied
- Pin defaults applied
- Can be called from any of the six runtimes
- Fits the tiny/mini layer envelope

No model pull. Loopback only.
