# Pin-Driven JuniorLLM + Obsidian Orchestration

Protocol: goldend-osai-omega/1

## Pins

`kernel/pin/pin_driven.py`

- `pin_skill(note)` — short cyclic key for skill-pin or local notes (not on hot path)
- `pin_fixture()` — stable phase-0 regression fixture (same three packs every time)
- `pin_agreement_seed(agents, context)` — bit-exact multi-agent / multi-process seed

All write to `~/.juniorhome/notes/quant_brain/pin_ledger.jsonl` and drop Markdown into Obsidian groups (`pins/`, `fixtures/`, `seeds/`).

## Envelopes

`kernel/pin/envelope_builder.py`

From a stable pin you can emit:

- `build_model_envelope(pin, name, layers, hidden)` — local I2_S ternary envelope (no model pull)
- `build_automation(pin, name, schedule)` — local automation spec
- `build_bot(pin, name, purpose)` — bot definition (spec only; does not create a remote agent)

Artifacts land in `~/.juniorhome/notes/quant_brain/envelopes/` and are appended to the same ledger.

## End-user flow

1. Generate or reuse a pin (skill, fixture, or agreement seed).
2. Use the pin to parameterize a model envelope, automation, or bot spec.
3. Obsidian vault shows the history; Gaia mesh can cross-reference closes.
4. Edge-native compute stays inside the 45 W / loopback envelope.

Future development cycles append to the same ledger. No capabilities removed. Rate 0.05, mint/socket/model_pull false.
