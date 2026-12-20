# Prototype Test Bench

Protocol: goldend-osai-omega/1

## Location

`kernel/bench/prototype_test_bench.py`

## What it unifies

1. **Gaia mesh consensus** — calls the local majority close over recent receipts.
2. **web3node math stub** — skip-zero ternary projection (stand-in for dynamical / three-body style inference).
3. **JuniorStock signal stub** — minimal CRT-style range signal (research only, own-capital).
4. **Training pipeline phase gate** — marks phase 0 / small phase 1 as local; larger phases require external compute approval.

## Output

- Appends to `~/.juniorhome/gaia_mesh/prototype_bench.jsonl`
- Emits a Gaia receipt via the existing emitter
- All invariants held: rate 0.05, mint/socket/model_pull false, loopback only

## Next

Replace stubs with real calls into web3node and JuniorStock once those repos expose stable local entry points. Training phases beyond 1 stay operator-gated.
