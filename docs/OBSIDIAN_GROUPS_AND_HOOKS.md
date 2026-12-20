# Obsidian Groupings + JuniorHome Utility Hooks

Protocol: goldend-osai-omega/1

## Groupings

`kernel/notes/obsidian_groups.py` creates folders under `~/.juniorhome/notes/quant_brain/`:

- `signals/` — JuniorStock / JuniorQuant
- `gates/` — privilege-split decisions
- `gaia/` — mesh receipts and consensus
- `icosa/` — golden-rectangle trit-pack cycles
- `training/` — phase gates
- `runtime/` — six-runtime ticks

Each group gets an `_index.md`.

## Hooks / Feedback

`kernel/hooks/utility_feedback.py`

- `hook(source, status, detail, runtime=None)`
- Writes a Gaia receipt
- Appends to `utility_feedback.jsonl`
- Drops a Markdown note into the matching Obsidian group

## Integration

- Icosa trit bench can call `hook("icosa_trit", "cycle_complete", ...)`
- Privilege-split gate can call `hook("gate", "pass"|"reject", ...)`
- Training phase gate can call `hook("train", "phase_0", ...)`
- Runtime ticks already emit Gaia receipts; they can also call the hook for vault grouping

All local. Rate 0.05, mint/socket/model_pull false.
