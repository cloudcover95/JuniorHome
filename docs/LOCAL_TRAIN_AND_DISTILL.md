# Local Tiny Trainer + On-Disk Distillation

Protocol: goldend-osai-omega/1

## Trainer

`kernel/train/tiny_trainer.py`

- `train_tiny(name, data, hidden, steps, lr)` — phase-0 / small phase-1
- Takes local `(input, target)` pairs from the end user
- Runs a small SGD loop, then ternarizes weights
- Writes a trained envelope under `~/.juniorhome/notes/quant_brain/trained/`
- No model pull

## Distillation / conversion

`kernel/train/distill_local.py`

- `distill_checkpoint(path, name)` — reads a checkpoint **already on disk**
- Accepts JSON list of floats or `{"weights": [...]}`
- Packs to I2_S and inserts into the tritvec vault
- No download. Operator places the file; the function only reads it.

## Gates

- Phase 0 / small phase 1: local, on-device
- Larger training or external industry models (Llama API, etc.): operator approval required; harness still refuses unsolicited pulls
- Trit-grok CLI or similar can be pointed at a local envelope after it exists; it does not pull weights

## Flow

1. End user supplies data → `train_tiny` → trained envelope
2. Or end user drops a small checkpoint on disk → `distill_checkpoint` → tritvec entry
3. Both can be referenced by the local inference harness
