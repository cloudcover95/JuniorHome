# Layer Stack: tiny / mini / short / long

Protocol: goldend-osai-omega/1

| Layer | Role | Horizon | Phase |
|-------|------|---------|-------|
| tiny | Single-envelope pack and score | one shot | 0 |
| mini | Small trained net + constraint-checked envelope | few steps | 1 |
| short | Multi-step plan across 2–4 repos with receipt chain | session | 1 |
| long | Cross-repo coordination with dialect identity and compliance gates | multi-session | operator |

## Constraint check

`kernel/stack/layers.py` — `check_constraints(entry)` enforces:

- protocol = goldend-osai-omega/1
- model_pull = false
- mint = false
- socket = false
- rate = 0.05
- binding defaults false

## Modules

- `kernel/train/mini_trainer.py` — mini layer trainer
- `kernel/stack/short_plan.py` — short-horizon planner
- `kernel/stack/long_coord.py` — long-horizon coordination skeleton

All local. No model pull. Larger work stays operator-gated.
