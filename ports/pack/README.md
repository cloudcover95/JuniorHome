# ports/pack

Protocol: `goldend-osai-omega/1`

GGUF v3 packer/reader for `junior_bitnet` ternary models and held-out perplexity evaluation.

## What works
- Writes standard 32-byte-aligned GGUF v3 files with `general.architecture = "junior_bitnet"`, `general.file_type = 37 (TQ2_0)`, exact `general.parameter_count`, packed 2-bit I2_S ternary tensors + fp32 scales, and embedded `junior_bpe` tokenizer.
- Header parses cleanly with `ports/osai/slot.py:read_header`.
- Loads directly into `ports/fwd/fwd.c:fwd_load_gguf`.
- Computes Laplace-smoothed unigram baseline and C-forward-pass validation perplexity.

## What does not work yet
- Does not emit llama.cpp-compatible GGUF layouts (uses JuniorHome's own `junior_bitnet` architecture and I2_S `TQ2_0` packing).
- JuniorLLM's `junior_aie/evalh.py` is a trajectory/recommendation-label grader rather than a language-model quality eval; perplexity evaluation is implemented here instead.
