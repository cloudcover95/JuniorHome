# Local Inference Harness (Modernized)

Protocol: goldend-osai-omega/1

## What changed

Any prior Llama API / model-pull harness path is replaced by:

`kernel/harness/local_infer.py`

- `infer_local(prompt, envelope_id, pin, runtime)` — routes to a local formulated envelope or returns a structured refusal
- `refuse_pull(source)` — explicit refusal for pull attempts
- Uses `secure_entry()` so `model_pull`, `mint`, and `socket` stay hard-locked false
- Emits Gaia receipts
- Logs to `~/.juniorhome/notes/quant_brain/local_infer.jsonl`

## Operator GGUF

If a local GGUF is required, the operator sets `JUNIOR_GGUF` on the box. Bots and this harness do not download.

## Alignment

- Trit kernel / formulated envelopes are the preferred local path
- Pin security defaults apply
- Gaia receipt standard applies
- No new runtime
