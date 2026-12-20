# Example Pin-Driven Workflow

```python
from kernel.pin.pin_driven import pin_skill, pin_fixture, pin_agreement_seed
from kernel.pin.envelope_builder import build_model_envelope, build_automation, build_bot

# 1. Stable pins
skill = pin_skill("local note: ternary fieldcore tick")
fix = pin_fixture()
seed = pin_agreement_seed(["agent_a", "agent_b"], "phase0_consensus")

# 2. Edge-native envelopes from those pins
model = build_model_envelope(skill["pin"], "tiny_trit", layers=2, hidden=32)
auto = build_automation(fix["pin"], "nightly_ablation", schedule="manual")
bot = build_bot(seed["seed"], "local_monitor", "watch gaia mesh closes")
```

All artifacts land under `~/.juniorhome/notes/quant_brain/` and are visible in Obsidian. No model pull. Loopback only.
