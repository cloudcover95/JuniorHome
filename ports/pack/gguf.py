"""gguf: GGUF v3 writer and tokenizer reader for in-house junior_bitnet models.

Protocol: goldend-osai-omega/1

Produces GGUF v3 files readable by both ports/osai/slot.py (header metadata & param
count) and ports/fwd/fwd.c (C99 ternary transformer forward pass).
"""
from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

from ports.fwd.ref import ModelConfig, pack_i2s, quantize_weights_ternary
from ports.tok import Tokenizer, BOS_ID, EOS_ID, PAD_ID, UNK_ID

PROTOCOL = "goldend-osai-omega/1"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGNMENT = 32

# GGUF metadata value types
_T_UINT32 = 4
_T_FLOAT32 = 6
_T_BOOL = 7
_T_STRING = 8
_T_ARRAY = 9
_T_UINT64 = 10

# Tensor types (matching ports/osai/slot.py FILE_TYPES)
GTYPE_F32 = 0
GTYPE_TQ2_0 = 37


def _w_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _w_kv_str(buf: bytearray, k: str, v: str) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<I", _T_STRING))
    _w_str(buf, v)


def _w_kv_u32(buf: bytearray, k: str, v: int) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<II", _T_UINT32, int(v)))


def _w_kv_u64(buf: bytearray, k: str, v: int) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<IQ", _T_UINT64, int(v)))


def _w_kv_f32(buf: bytearray, k: str, v: float) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<If", _T_FLOAT32, float(v)))


def _w_kv_bool(buf: bytearray, k: str, v: bool) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<I?", _T_BOOL, bool(v)))


def _w_kv_str_array(buf: bytearray, k: str, items: list[str]) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<IIQ", _T_ARRAY, _T_STRING, len(items)))
    for s in items:
        _w_str(buf, s)


def _w_kv_u32_array(buf: bytearray, k: str, items: list[int]) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<IIQ", _T_ARRAY, _T_UINT32, len(items)))
    if items:
        buf.extend(struct.pack(f"<{len(items)}I", *[int(x) for x in items]))


def _align(n: int, a: int = ALIGNMENT) -> int:
    return (n + a - 1) & ~(a - 1)


def _as_ternary(val) -> tuple[np.ndarray, float]:
    if isinstance(val, tuple) and len(val) == 2:
        trits, scale = val
        return np.asarray(trits, dtype=np.int8), float(scale)
    return quantize_weights_ternary(np.asarray(val, dtype=np.float32))


def write_gguf(
    path: str | Path,
    cfg: ModelConfig,
    weights: dict,
    tokenizer: Tokenizer | None = None,
    name: str = "junior-bitnet",
    size_label: str | None = None,
    license_str: str = "MIT",
) -> dict:
    """Write a junior_bitnet model (and optional tokenizer) to a GGUF v3 file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    param_count = cfg.param_count()
    if size_label is None:
        if param_count >= 1_000_000:
            size_label = f"{param_count / 1_000_000:.1f}M"
        else:
            size_label = f"{param_count / 1_000:.0f}K"

    # Collect tensors: (name, dims_gguf_order, gtype, raw_bytes)
    tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_f32(tname: str, arr: np.ndarray, dims: list[int]):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((tname, dims, GTYPE_F32, a.tobytes()))

    def add_tq2(tname: str, sname: str, val):
        trits, scale = _as_ternary(val)
        rows, cols = trits.shape
        packed = pack_i2s(trits)
        tensors.append((tname, [cols, rows], GTYPE_TQ2_0, packed.tobytes()))
        tensors.append((sname, [1], GTYPE_F32, struct.pack("<f", float(scale))))

    add_f32("token_embd.weight", weights["tok_emb"], [cfg.dim, cfg.vocab_size])
    add_f32("output_norm.weight", weights["final_norm"], [cfg.dim])
    if not cfg.tie_embeddings:
        add_f32("output.weight", weights["lm_head"], [cfg.dim, cfg.vocab_size])

    for l in range(cfg.n_layers):
        ly = weights["layers"][l]
        add_f32(f"blk.{l}.attn_norm.weight", ly["attn_norm"], [cfg.dim])
        add_f32(f"blk.{l}.ffn_norm.weight", ly["ffn_norm"], [cfg.dim])
        for sub, key in (
            ("attn_q", "wq"),
            ("attn_k", "wk"),
            ("attn_v", "wv"),
            ("attn_output", "wo"),
            ("ffn_gate", "w_gate"),
            ("ffn_up", "w_up"),
            ("ffn_down", "w_down"),
        ):
            add_tq2(f"blk.{l}.{sub}.weight", f"blk.{l}.{sub}.scale", ly[key])

    # Build KV metadata
    kv = bytearray()
    n_kv = 0

    def kv_str(k, v):
        nonlocal n_kv; _w_kv_str(kv, k, v); n_kv += 1
    def kv_u32(k, v):
        nonlocal n_kv; _w_kv_u32(kv, k, v); n_kv += 1
    def kv_u64(k, v):
        nonlocal n_kv; _w_kv_u64(kv, k, v); n_kv += 1
    def kv_f32(k, v):
        nonlocal n_kv; _w_kv_f32(kv, k, v); n_kv += 1
    def kv_bool(k, v):
        nonlocal n_kv; _w_kv_bool(kv, k, v); n_kv += 1

    kv_str("general.architecture", "junior_bitnet")
    kv_str("general.name", name)
    kv_u32("general.file_type", GTYPE_TQ2_0)
    kv_u64("general.parameter_count", param_count)
    kv_str("general.size_label", size_label)
    kv_str("general.license", license_str)
    kv_str("general.protocol", PROTOCOL)
    kv_u32("general.alignment", ALIGNMENT)

    kv_u32("junior_bitnet.vocab_size", cfg.vocab_size)
    kv_u32("junior_bitnet.context_length", cfg.max_seq_len)
    kv_u32("junior_bitnet.embedding_length", cfg.dim)
    kv_u32("junior_bitnet.block_count", cfg.n_layers)
    kv_u32("junior_bitnet.attention.head_count", cfg.n_heads)
    kv_u32("junior_bitnet.attention.head_count_kv", cfg.n_kv_heads)
    kv_u32("junior_bitnet.feed_forward_length", cfg.ffn_dim)
    kv_f32("junior_bitnet.rope.freq_base", cfg.rope_theta)
    kv_f32("junior_bitnet.attention.layer_norm_rms_epsilon", cfg.rms_eps)
    kv_bool("junior_bitnet.tie_embeddings", cfg.tie_embeddings)

    if tokenizer is not None:
        kv_str("tokenizer.ggml.model", "junior_bpe")
        _w_kv_str_array(kv, "tokenizer.ggml.tokens", tokenizer.token_strings()); n_kv += 1
        flat_merges: list[int] = []
        for a, b in tokenizer.merges:
            flat_merges.append(a)
            flat_merges.append(b)
        _w_kv_u32_array(kv, "tokenizer.junior.merges_u32", flat_merges); n_kv += 1
        kv_u32("tokenizer.ggml.bos_token_id", BOS_ID)
        kv_u32("tokenizer.ggml.eos_token_id", EOS_ID)
        kv_u32("tokenizer.ggml.padding_token_id", PAD_ID)
        kv_u32("tokenizer.ggml.unknown_token_id", UNK_ID)

    # Tensor table + offsets
    t_table = bytearray()
    offset = 0
    for tname, dims, gtype, raw in tensors:
        offset = _align(offset, ALIGNMENT)
        _w_str(t_table, tname)
        t_table.extend(struct.pack("<I", len(dims)))
        for d in dims:
            t_table.extend(struct.pack("<Q", int(d)))
        t_table.extend(struct.pack("<IQ", gtype, offset))
        offset += len(raw)

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), n_kv))
    header.extend(kv)
    header.extend(t_table)
    pad_len = _align(len(header), ALIGNMENT) - len(header)
    header.extend(b"\x00" * pad_len)

    with p.open("wb") as fh:
        fh.write(header)
        cur = 0
        for _, _, _, raw in tensors:
            aligned = _align(cur, ALIGNMENT)
            if aligned > cur:
                fh.write(b"\x00" * (aligned - cur))
                cur = aligned
            fh.write(raw)
            cur += len(raw)

    return {
        "protocol": PROTOCOL,
        "path": str(p),
        "bytes": p.stat().st_size,
        "tensor_count": len(tensors),
        "metadata_count": n_kv,
        "parameter_count": param_count,
    }


def read_gguf_tokenizer(path: str | Path) -> Tokenizer | None:
    """Extract embedded junior_bpe Tokenizer from a GGUF v3 file."""
    p = Path(path)
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with p.open("rb") as fh:
        if fh.read(4) != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        ver, _nt, n_kv = struct.unpack("<IQQ", fh.read(20))
        if ver not in (2, 3):
            raise ValueError(f"unsupported GGUF version {ver}")
        for _ in range(n_kv):
            klen = struct.unpack("<Q", fh.read(8))[0]
            key = fh.read(klen).decode("utf-8", "replace")
            vtype = struct.unpack("<I", fh.read(4))[0]
            if key == "tokenizer.junior.merges_u32" and vtype == _T_ARRAY:
                et, cnt = struct.unpack("<IQ", fh.read(12))
                assert et == _T_UINT32
                flat = struct.unpack(f"<{cnt}I", fh.read(4 * cnt)) if cnt else ()
                merges = [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]
                return Tokenizer(merges=merges)
            if vtype in fixed:
                fh.seek(fixed[vtype], 1)
            elif vtype == _T_STRING:
                slen = struct.unpack("<Q", fh.read(8))[0]
                fh.seek(slen, 1)
            elif vtype == _T_ARRAY:
                et, cnt = struct.unpack("<IQ", fh.read(12))
                if et in fixed:
                    fh.seek(fixed[et] * cnt, 1)
                elif et == _T_STRING:
                    for _ in range(cnt):
                        slen = struct.unpack("<Q", fh.read(8))[0]
                        fh.seek(slen, 1)
                else:
                    raise ValueError(f"unsupported array element type {et}")
            else:
                raise ValueError(f"unsupported kv type {vtype}")
    return None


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
    _signal = "ports.pack.gguf GGUF v3 packer and reader protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.pack.gguf gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    return {
        "protocol": _PROTOCOL,
        "module": "ports.pack.gguf",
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
