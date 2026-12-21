# Paper-Gate Runtime

Protocol: goldend-osai-omega/1

## Location

`kernel/train/paper_gate_runtime.py`

## Behavior

- Normalizes side (`BUY`/`buy`/`long` → `buy`)
- Rejects qty ≤ 0 or price ≤ 0
- Runs `DeterministicRiskGate` in paper mode
- Records pass/fail to `~/.juniorhome/notes/quant_brain/paper_gate.jsonl`
- Records open orders in-process for wash checks even in paper mode

## Not the live path

Live still requires `set_live(True)` on the gate plus an operator toggle. This runtime does not call a broker.
