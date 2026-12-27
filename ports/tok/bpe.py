"""bpe: byte-level BPE tokenizer with Python reference and C99 fast path.

Protocol: goldend-osai-omega/1

Base tokens: 0..255 (exact raw bytes, lossless round-trip for any byte sequence).
Special tokens: 256=<|bos|>, 257=<|eos|>, 258=<|pad|>, 259=<|unk|>.
Merge tokens: 260..vocab_size-1.
"""
from __future__ import annotations

import ctypes
import heapq
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

PROTOCOL = "goldend-osai-omega/1"

BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
UNK_ID = 259
FIRST_MERGE_ID = 260
SPECIAL_TOKENS = {
    BOS_ID: "<|bos|>",
    EOS_ID: "<|eos|>",
    PAD_ID: "<|pad|>",
    UNK_ID: "<|unk|>",
}
MAX_CHUNK = 128

_MOD_DIR = Path(__file__).resolve().parent
_DEFAULT_SO = _MOD_DIR / "libtok_fast.so"
_C_SRC = _MOD_DIR / "tok_fast.c"


def build_c_lib(out_path: Path | None = None, cc: str = "cc") -> Path:
    """Compile tok_fast.c into a shared library."""
    target = Path(out_path) if out_path else _DEFAULT_SO
    cmd = [cc, "-O3", "-std=c99", "-fPIC", "-shared", "-Wall", "-Wextra", str(_C_SRC), "-o", str(target)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"failed to build {target}: {p.stderr}")
    return target


def _load_c_lib(so_path: Path | None = None) -> ctypes.CDLL | None:
    p = Path(so_path) if so_path else _DEFAULT_SO
    if not p.is_file():
        try:
            build_c_lib(p)
        except Exception:
            return None
    try:
        lib = ctypes.CDLL(str(p))
        lib.tok_create.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
        lib.tok_create.restype = ctypes.c_void_p
        lib.tok_free.argtypes = [ctypes.c_void_p]
        lib.tok_free.restype = None
        lib.tok_encode_bytes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.tok_encode_bytes.restype = ctypes.c_size_t
        return lib
    except Exception:
        return None


def split_chunks(data: bytes) -> list[bytes]:
    """Deterministic byte-level pre-splitter matching tok_fast.c bit-for-bit."""
    n = len(data)
    out: list[bytes] = []
    i = 0
    while i < n:
        start = i
        limit = min(start + MAX_CHUNK, n)
        b = data[i]
        if b == 10 or b == 13:
            while i < limit and (data[i] == 10 or data[i] == 13):
                i += 1
        elif b == 32 or b == 9:
            if i + 1 < limit and data[i + 1] not in (9, 10, 13, 32):
                i += 1
                while i < limit and data[i] not in (9, 10, 13, 32):
                    i += 1
            else:
                while i < limit and (data[i] == 32 or data[i] == 9):
                    i += 1
        else:
            while i < limit and data[i] not in (9, 10, 13, 32):
                i += 1
        out.append(data[start:i])
    return out


class Tokenizer:
    """In-house byte-level BPE tokenizer with C fast-path encoder."""

    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self._ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._id_to_bytes: list[bytes] = self._build_vocab_bytes()
        self._c_lib: ctypes.CDLL | None = None
        self._c_handle: int | None = None

    def _build_vocab_bytes(self) -> list[bytes]:
        table: list[bytes] = [bytes([i]) for i in range(256)]
        table.extend([b"", b"", b"", b""])  # 256..259 special tokens
        for left, right in self.merges:
            table.append(table[left] + table[right])
        return table

    @property
    def vocab_size(self) -> int:
        return FIRST_MERGE_ID + len(self.merges)

    def _ensure_c(self) -> bool:
        if self._c_handle is not None:
            return True
        lib = _load_c_lib()
        if lib is None:
            return False
        n = len(self.merges)
        arr = (ctypes.c_uint32 * (2 * n))()
        for r, (a, b) in enumerate(self.merges):
            arr[2 * r] = a
            arr[2 * r + 1] = b
        h = lib.tok_create(arr, n)
        if not h:
            return False
        self._c_lib = lib
        self._c_handle = h
        return True

    def __del__(self):
        if getattr(self, "_c_lib", None) and getattr(self, "_c_handle", None):
            try:
                self._c_lib.tok_free(self._c_handle)
            except Exception:
                pass
            self._c_handle = None

    @classmethod
    def train(
        cls,
        data: bytes | Iterable[bytes],
        vocab_size: int = 4096,
        min_freq: int = 2,
    ) -> "Tokenizer":
        """Train byte-level BPE merges on raw bytes using incremental pair counting."""
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must be >= {FIRST_MERGE_ID}")
        target_merges = vocab_size - FIRST_MERGE_ID

        chunk_counts: Counter[bytes] = Counter()
        if isinstance(data, (bytes, bytearray, memoryview)):
            for c in split_chunks(bytes(data)):
                chunk_counts[c] += 1
        else:
            for item in data:
                for c in split_chunks(bytes(item)):
                    chunk_counts[c] += 1

        words: list[list[int]] = []
        freqs: list[int] = []
        for c, f in chunk_counts.items():
            words.append(list(c))
            freqs.append(f)

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for j in range(len(w) - 1):
                p = (w[j], w[j + 1])
                pair_counts[p] += f
                pair_words[p].add(wi)

        # Max-heap via negative count; tie-break lexicographically by pair for determinism.
        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_freq
        ]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        while len(merges) < target_merges and heap:
            neg_cnt, best_pair = heapq.heappop(heap)
            cur_cnt = pair_counts.get(best_pair, 0)
            if cur_cnt != -neg_cnt or cur_cnt < min_freq:
                continue
            new_id = FIRST_MERGE_ID + len(merges)
            merges.append(best_pair)
            a, b = best_pair
            affected = list(pair_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            touched: set[tuple[int, int]] = set()

            for wi in affected:
                w = words[wi]
                if len(w) < 2:
                    continue
                f = freqs[wi]
                # Decrement old pairs for this word
                for j in range(len(w) - 1):
                    p = (w[j], w[j + 1])
                    if p != best_pair:
                        pair_counts[p] -= f
                        touched.add(p)
                # Merge non-overlapping left-to-right
                nw: list[int] = []
                j = 0
                ln = len(w)
                while j < ln:
                    if j + 1 < ln and w[j] == a and w[j + 1] == b:
                        nw.append(new_id)
                        j += 2
                    else:
                        nw.append(w[j])
                        j += 1
                words[wi] = nw
                # Increment new pairs for this word
                for j in range(len(nw) - 1):
                    p = (nw[j], nw[j + 1])
                    pair_counts[p] += f
                    pair_words[p].add(wi)
                    touched.add(p)

            for p in touched:
                c = pair_counts.get(p, 0)
                if c >= min_freq:
                    heapq.heappush(heap, (-c, p))

        return cls(merges=merges)

    def _encode_chunk_py(self, chunk: bytes) -> list[int]:
        ids = list(chunk)
        ranks = self._ranks
        while len(ids) >= 2:
            best_rank = None
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
            if best_rank is None:
                break
            new_id = FIRST_MERGE_ID + best_rank
            out: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ranks.get((ids[i], ids[i + 1])) == best_rank:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode_bytes_py(self, data: bytes) -> list[int]:
        if not data:
            return []
        out: list[int] = []
        for c in split_chunks(data):
            out.extend(self._encode_chunk_py(c))
        return out

    def encode_bytes_c(self, data: bytes) -> list[int]:
        if not data:
            return []
        if not self._ensure_c():
            raise RuntimeError("C fast-path library libtok_fast.so unavailable")
        n = len(data)
        in_buf = (ctypes.c_uint8 * n).from_buffer_copy(data)
        out_buf = (ctypes.c_uint32 * n)()
        m = self._c_lib.tok_encode_bytes(self._c_handle, in_buf, n, out_buf, n)
        return [int(out_buf[i]) for i in range(m)]

    def encode_bytes(self, data: bytes, fast: bool = True) -> list[int]:
        if fast and self._ensure_c():
            return self.encode_bytes_c(data)
        return self.encode_bytes_py(data)

    def encode(self, text: str, fast: bool = True) -> list[int]:
        return self.encode_bytes(text.encode("utf-8"), fast=fast)

    def decode_bytes(self, ids: Iterable[int], skip_special: bool = True) -> bytes:
        parts: list[bytes] = []
        table = self._id_to_bytes
        for tid in ids:
            if tid in SPECIAL_TOKENS:
                if not skip_special:
                    parts.append(SPECIAL_TOKENS[tid].encode("ascii"))
                continue
            if 0 <= tid < len(table):
                parts.append(table[tid])
        return b"".join(parts)

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        return self.decode_bytes(ids, skip_special=skip_special).decode("utf-8", errors="replace")

    def token_strings(self) -> list[str]:
        """Printable string per token ID (for GGUF tokenizer.ggml.tokens metadata)."""
        out: list[str] = []
        for i in range(self.vocab_size):
            if i in SPECIAL_TOKENS:
                out.append(SPECIAL_TOKENS[i])
            else:
                raw = self._id_to_bytes[i]
                try:
                    s = raw.decode("utf-8")
                    out.append(s)
                except UnicodeDecodeError:
                    out.append("<0x" + raw.hex() + ">")
        return out

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "protocol": PROTOCOL,
            "kind": "junior_bpe_v1",
            "vocab_size": self.vocab_size,
            "special_tokens": {str(k): v for k, v in SPECIAL_TOKENS.items()},
            "merges": [[a, b] for a, b in self.merges],
        }
        p.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        return cls(merges=merges)


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    _signal = "ports.tok.bpe byte-level BPE tokenizer protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.tok.bpe gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    return {
        "protocol": _PROTOCOL,
        "module": "ports.tok.bpe",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": {k: FLAGS[k] for k in
                  ("mint", "socket", "fetch", "model_pull", "ue5_launch")},
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }
