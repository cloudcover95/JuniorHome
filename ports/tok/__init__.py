"""ports.tok: in-house byte-level BPE tokenizer (Python + C fast path).

Protocol: goldend-osai-omega/1
"""
from .bpe import (
    PROTOCOL,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    FIRST_MERGE_ID,
    Tokenizer,
    split_chunks,
    build_c_lib,
)

__all__ = [
    "PROTOCOL",
    "BOS_ID",
    "EOS_ID",
    "PAD_ID",
    "UNK_ID",
    "FIRST_MERGE_ID",
    "Tokenizer",
    "split_chunks",
    "build_c_lib",
]
