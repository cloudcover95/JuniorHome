"""Tests for ports.tok (isolated-copy safe)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ports.tok import Tokenizer, BOS_ID, EOS_ID, PAD_ID, UNK_ID, split_chunks


SAMPLE = (
    b"Protocol: goldend-osai-omega/1\n"
    b"JuniorHome ternary BitLinear forward pass with I2_S 2-bit weights.\n"
    b"def bitlinear(x, w):\n    return x @ w.T\n"
) * 20


def test_split_chunks_exact_reconstruction():
    cases = [
        b"",
        b"hello world\n\nfoo   bar\t baz",
        bytes(range(256)),
        b"a" * 300 + b"\n" + b" " * 200,
    ]
    for data in cases:
        chunks = split_chunks(data)
        assert b"".join(chunks) == data
        for c in chunks:
            assert 1 <= len(c) <= 128


def test_train_and_byte_roundtrip():
    tok = Tokenizer.train(SAMPLE, vocab_size=320)
    assert tok.vocab_size <= 320
    assert tok.vocab_size > 260

    # ASCII + UTF-8 + non-UTF-8 arbitrary bytes
    cases = [
        b"",
        b"Protocol: goldend-osai-omega/1\n",
        "JuniorOSai ternary — αβγ 🚀".encode("utf-8"),
        bytes(range(256)),
        b"\xff\xfe\x00\x80\x81invalid utf8\xf0\x28\x8c\x28",
        os.urandom(512),
    ]
    for data in cases:
        ids_py = tok.encode_bytes_py(data)
        ids_c = tok.encode_bytes_c(data)
        assert ids_py == ids_c, "C fast path must match Python bit-for-bit"
        assert tok.decode_bytes(ids_py) == data
        assert tok.decode_bytes(ids_c) == data


def test_save_load_and_special_tokens():
    tok = Tokenizer.train(SAMPLE, vocab_size=300)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tok.json"
        tok.save(p)
        tok2 = Tokenizer.load(p)
        assert tok2.merges == tok.merges
        assert tok2.vocab_size == tok.vocab_size
        text = "JuniorHome BitLinear forward pass"
        ids = tok2.encode(text)
        assert tok2.decode([BOS_ID] + ids + [EOS_ID, PAD_ID, UNK_ID]) == text
