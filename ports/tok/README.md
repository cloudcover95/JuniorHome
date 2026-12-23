# ports/tok

Protocol: `goldend-osai-omega/1`

In-house byte-level BPE tokenizer (Python trainer/encoder/decoder + portable C99 fast-path encoder).

## What works
- Lossless byte-level round-trip for any byte sequence, including non-UTF-8 and binary data.
- Deterministic byte-level pre-splitter (no regex dependency) shared between Python and C.
- C99 fast-path encoder (`tok_fast.c` -> `libtok_fast.so`) producing bit-identical token IDs to Python.
- JSON save/load and GGUF token string export.
- Local read-only corpus collector (`corpus.py`) with secret/binary exclusions.

## What does not work yet
- C fast path covers encoding only; training and decoding run in Python.
- No streaming/mmap chunked training for multi-gigabyte corpora yet.
